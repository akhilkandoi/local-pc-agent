# =============================================================================
# indexer/pipeline.py
# -----------------------------------------------------------------------------
# The overnight worker. For every file waiting in the database it runs:
#
#   extract text -> cut into chunks -> embed into Chroma -> write summary
#                                                        -> save summary card
#
# Status moves forward as each stage finishes (and is saved right away):
#   pending -> extracted -> embedded -> summarized
#   (no readable text -> metadata_only, error -> failed)
#
# Safe to stop (Ctrl-C, shutdown, crash) and run again: it picks up the files
# that are not finished. Newest-modified files are done first.
#
# Edited files are cheap: each chunk has an id containing its hash, so only
# chunks whose text changed are re-embedded, and unchanged chunks reuse their
# old summaries. Chunks that no longer exist are removed from Chroma.
#
# NEW: each file's summary is also embedded as one "summary card" in the
# second Chroma collection (file_summaries). A new summary replaces the old
# card (same id). Cards are removed when a file becomes unreadable or vanishes.
#
# Also on every start: removes Chroma entries left behind by deleted files
# (both chunks and summary cards).
#
# Logging: every file gets a START and a DONE line (DEBUG, so only in
# logs/agent.log). If a run freezes, the last START without a DONE is the
# file responsible. DONE lines also show how long each file took.
#
# Usage (from the project root):
#   python -m indexer.pipeline                 # process everything waiting
#   python -m indexer.pipeline --limit 10      # process only 10 files (test)
#   python -m indexer.pipeline --retry-failed  # put failed files back in line
# =============================================================================

import argparse
import time

import ollama

import config
from core import db
from core.logger import get_logger
from indexer import embedder
from indexer.chunker import make_chunks
from indexer.extractors import extract
from indexer.summarizer import summarize_file

log = get_logger(__name__)

# Files at these stages still have work to do
WORK_STATUSES = ("pending", "extracted", "embedded")

FETCH_BATCH = 50         # files fetched from the database at a time
PROGRESS_EVERY = 10      # print a progress line every N files
MAX_BAD_STREAK = 5       # stop if this many files in a row fail


# -----------------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------------
def check_ollama():
    """Stop early with a clear message if Ollama is not running."""
    try:
        ollama.Client(host=config.OLLAMA_URL).list()
    except Exception as e:
        raise SystemExit(f"Cannot reach Ollama at {config.OLLAMA_URL} ({e}). "
                         "Start Ollama and run this again.")


def fetch_work(conn, limit: int):
    """Get the next files to process, newest-modified first."""
    marks = ",".join("?" * len(WORK_STATUSES))
    return conn.execute(
        f"SELECT * FROM files WHERE status IN ({marks}) "
        "ORDER BY modified_at DESC LIMIT ?",
        (*WORK_STATUSES, limit),
    ).fetchall()


def remove_chunks(conn, file_id: int, chroma_ids):
    """Delete chunks from Chroma and from the chunks table."""
    if not chroma_ids:
        return
    embedder.delete_file_chunks(list(chroma_ids))
    conn.executemany(
        "DELETE FROM chunks WHERE file_id = ? AND chroma_id = ?",
        [(file_id, cid) for cid in chroma_ids],
    )


def cleanup_orphans(conn):
    """Remove Chroma entries that no database row points to.

    These appear when the crawler deletes a vanished file (its rows go with
    it, but Chroma knows nothing), or after a crash mid-file.
    """
    # --- chunks: keep only ids that a chunk row still points to
    valid = {r["chroma_id"] for r in conn.execute("SELECT chroma_id FROM chunks")}
    collection = embedder.get_collection()
    orphans = [i for i in collection.get(include=[])["ids"] if i not in valid]
    for start in range(0, len(orphans), 500):
        collection.delete(ids=orphans[start:start + 500])
    if orphans:
        log.info("Removed %d leftover entries from Chroma", len(orphans))

    # --- NEW: summary cards: keep only files that still exist AND have a summary
    valid_cards = {
        str(r["id"]) for r in conn.execute(
            "SELECT id FROM files WHERE summary IS NOT NULL AND summary != ''"
        )
    }
    cards = embedder.get_summary_collection()
    stale = [i for i in cards.get(include=[])["ids"] if i not in valid_cards]
    for start in range(0, len(stale), 500):
        cards.delete(ids=stale[start:start + 500])
    if stale:
        log.info("Removed %d leftover summary cards from Chroma", len(stale))


# -----------------------------------------------------------------------------
# One file, start to finish
# -----------------------------------------------------------------------------
def process_file(conn, row):
    """Run all stages for one file. Raises on unexpected errors."""
    file_id, ext = row["id"], row["ext"]

    # Images need OCR, which we have not built yet. Mark them for now;
    # when ocr.py exists, one UPDATE puts them back to 'pending'.
    if ext in config.IMAGE_EXTENSIONS:
        db.set_status(conn, file_id, "metadata_only")
        return

    # What we stored last time (empty for a new file)
    old = conn.execute(
        "SELECT chroma_id, chunk_hash, summary FROM chunks WHERE file_id = ?",
        (file_id,),
    ).fetchall()
    old_ids = {r["chroma_id"] for r in old}
    known = {r["chunk_hash"]: r["summary"] for r in old if r["summary"]}

    # ---- Stage 1: extract text (a broken file is marked failed, not fatal)
    try:
        text = extract(row["path"], ext)
    except Exception as e:
        log.warning("cannot read %s: %s", row["path"], e)
        db.set_status(conn, file_id, "failed", str(e)[:300])
        return

    if not text:                       # nothing readable in it
        remove_chunks(conn, file_id, old_ids)
        embedder.delete_summaries([file_id])     # NEW: its card goes too
        conn.execute("UPDATE files SET summary = NULL WHERE id = ?", (file_id,))
        db.set_status(conn, file_id, "metadata_only")
        return

    chunks = make_chunks(text, ext)
    new_by_id = {embedder.make_chroma_id(file_id, c): c for c in chunks}
    db.set_status(conn, file_id, "extracted")
    conn.commit()

    # ---- Stage 2: embed only what changed
    remove_chunks(conn, file_id, old_ids - set(new_by_id))   # gone or edited
    to_add = [c for cid, c in new_by_id.items() if cid not in old_ids]
    embedder.store_chunks(row, to_add)
    conn.executemany(
        "INSERT INTO chunks (file_id, chunk_index, chunk_hash, chroma_id, text) "
        "VALUES (?, ?, ?, ?, ?)",
        [(file_id, c.index, c.hash, embedder.make_chroma_id(file_id, c), c.text)
         for c in to_add],
    )
    db.set_status(conn, file_id, "embedded")
    conn.commit()

    # ---- Stage 3: summaries (unchanged chunks reuse `known`)
    file_summary, chunk_summaries = summarize_file(row["name"], ext, chunks, known)
    conn.executemany(
        "UPDATE chunks SET summary = ? WHERE file_id = ? AND chunk_hash = ?",
        [(s, file_id, h) for h, s in chunk_summaries.items()],
    )
    conn.execute("UPDATE files SET summary = ? WHERE id = ?",
                 (file_summary or None, file_id))

    # NEW: save the summary card. Same id as before, so an edited file's old
    # card is replaced. If there is no summary, make sure no old card stays.
    if file_summary:
        embedder.store_summaries([(row, file_summary)])
    else:
        embedder.delete_summaries([file_id])

    db.set_status(conn, file_id, "summarized")
    conn.commit()


# -----------------------------------------------------------------------------
# The main loop
# -----------------------------------------------------------------------------
def _progress(conn, done: int, started: float):
    """Log how many are done and a rough time remaining."""
    counts = db.status_counts(conn)
    left = sum(counts.get(s, 0) for s in WORK_STATUSES)
    rate = done / max(time.time() - started, 1)          # files per second
    minutes = left / rate / 60 if rate else 0
    log.info("%d done this run | %d waiting | about %.0f min left",
             done, left, minutes)


def run(limit: int | None = None, keep_going=None):
    """Process waiting files until none are left (or `limit` files are done).

    keep_going: optional function checked between files. If it returns False
    (for example, the charger was unplugged), the run pauses cleanly.
    """
    db.init_db()
    check_ollama()

    started = time.time()
    done = 0
    bad_streak = 0

    with db.connect() as conn:
        cleanup_orphans(conn)
        try:
            while limit is None or done < limit:
                want = FETCH_BATCH if limit is None else min(FETCH_BATCH, limit - done)
                rows = fetch_work(conn, want)
                if not rows:
                    break

                for row in rows:
                    if keep_going and not keep_going():
                        log.info("Paused. Waiting files keep their place.")
                        return
                    file_started = time.time()
                    # File only. If the run freezes, the last START line
                    # without a matching DONE is the file to look at.
                    log.debug("START %s", row["path"])
                    try:
                        process_file(conn, row)
                        bad_streak = 0
                        final = conn.execute(
                            "SELECT status FROM files WHERE id = ?", (row["id"],)
                        ).fetchone()["status"]
                        log.debug("DONE  %s -> %s (%.1fs)", row["path"], final,
                                  time.time() - file_started)
                    except Exception as e:
                        # Unexpected error (Ollama hiccup, Chroma problem...)
                        conn.rollback()
                        log.error("failed on %s: %s", row["path"], e)
                        log.debug("details", exc_info=True)
                        db.set_status(conn, row["id"], "failed", str(e)[:300])
                        conn.commit()
                        bad_streak += 1
                        if bad_streak >= MAX_BAD_STREAK:
                            log.error("%d failures in a row: stopping. Check that "
                                      "Ollama is running, then use --retry-failed.",
                                      MAX_BAD_STREAK)
                            return

                    done += 1
                    if done % PROGRESS_EVERY == 0:
                        _progress(conn, done, started)
        except KeyboardInterrupt:
            conn.commit()
            log.info("Stopped. Run the same command again to continue.")

        log.info("Finished %d files in %.1f min", done, (time.time() - started) / 60)
        log.info("Status counts: %s", db.status_counts(conn))


def retry_failed():
    """Put failed files back in line (after fixing whatever broke them)."""
    with db.connect() as conn:
        n = conn.execute(
            "UPDATE files SET status = 'pending', error = NULL "
            "WHERE status = 'failed'"
        ).rowcount
    log.info("Requeued %d failed files", n)


# -----------------------------------------------------------------------------
# Run directly
# -----------------------------------------------------------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Index waiting files")
    parser.add_argument("--limit", type=int, help="process only this many files")
    parser.add_argument("--retry-failed", action="store_true",
                        help="requeue files that failed earlier")
    args = parser.parse_args()

    if args.retry_failed:
        retry_failed()
    run(args.limit)
    print("Chunks in Chroma:", embedder.get_collection().count())
    print("Summary cards in Chroma:", embedder.get_summary_collection().count())   # NEW
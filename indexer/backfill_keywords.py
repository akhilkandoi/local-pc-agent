# =============================================================================
# indexer/backfill_keywords.py
# -----------------------------------------------------------------------------
# One-time job: copies the text of chunks that are already in Chroma into the
# `text` column in SQLite, so the keyword index covers files indexed before
# keyword search existed. No models needed, so it is fast.
# Also rebuilds the file-name index. Safe to re-run.
#
# Run (close the web app and watcher first): python -m indexer.backfill_keywords
# =============================================================================

from core import db
from core.logger import get_logger
from indexer import embedder

log = get_logger(__name__)
BATCH = 500


def main():
    db.init_db()
    collection = embedder.get_collection()

    with db.connect() as conn:
        todo = conn.execute(
            "SELECT id, chroma_id FROM chunks WHERE text IS NULL").fetchall()
        log.info("Copying text for %d chunks...", len(todo))

        for start in range(0, len(todo), BATCH):
            batch = todo[start:start + BATCH]
            got = collection.get(ids=[r["chroma_id"] for r in batch],
                                 include=["documents"])
            text_by_id = dict(zip(got["ids"], got["documents"]))
            conn.executemany(
                "UPDATE chunks SET text = ? WHERE id = ?",
                [(text_by_id[r["chroma_id"]], r["id"])
                 for r in batch if r["chroma_id"] in text_by_id],
            )
            conn.commit()
            log.info("  ...%d / %d", min(start + BATCH, len(todo)), len(todo))

        # Build both indexes from the real tables (names were never indexed)
        conn.execute("INSERT INTO name_fts(name_fts) VALUES ('rebuild')")
        conn.execute("INSERT INTO chunk_fts(chunk_fts) VALUES ('rebuild')")

        chunks = conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
        missing = conn.execute(
            "SELECT COUNT(*) FROM chunks WHERE text IS NULL").fetchone()[0]
    print(f"Chunks: {chunks}, still without text: {missing}")


if __name__ == "__main__":
    main()
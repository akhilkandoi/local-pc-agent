# =============================================================================
# indexer/backfill_summaries.py
# -----------------------------------------------------------------------------
# One-time script. Takes the summaries already saved in SQLite (files.summary)
# and saves them into the Chroma "file_summaries" collection, so files that
# were finished BEFORE this feature existed can be found by topic too.
#
# It does NOT write any summaries. It only embeds the existing ones.
#
# Safe to stop (Ctrl-C) and run again: files already in Chroma are skipped.
# Use --redo to save every summary again (e.g. after changing make_card_text).
#
# Usage (from the project root):
#   python -m indexer.backfill_summaries
#   python -m indexer.backfill_summaries --redo
# =============================================================================

import argparse
import time

import ollama

import config
from core import db
from core.logger import get_logger
from indexer import embedder

log = get_logger(__name__)

BATCH = 50    # summaries embedded and saved per round


def main(redo: bool = False):
    db.init_db()

    # Stop early with a clear message if Ollama is not running
    try:
        ollama.Client(host=config.OLLAMA_URL).list()
    except Exception as e:
        raise SystemExit(f"Cannot reach Ollama at {config.OLLAMA_URL} ({e}).")

    cards = embedder.get_summary_collection()
    # ids already saved (file ids as text), so we can skip them
    already = set() if redo else set(cards.get(include=[])["ids"])

    with db.connect() as conn:
        rows = conn.execute(
            "SELECT * FROM files WHERE summary IS NOT NULL AND summary != ''"
        ).fetchall()

    todo = [r for r in rows if str(r["id"]) not in already]
    log.info("%d files have a summary | %d already saved | %d to do",
             len(rows), len(rows) - len(todo), len(todo))

    started = time.time()
    saved = 0
    try:
        for i in range(0, len(todo), BATCH):
            batch = todo[i:i + BATCH]
            saved += embedder.store_summaries([(r, r["summary"]) for r in batch])
            rate = saved / max(time.time() - started, 1)    # per second
            left = (len(todo) - saved) / rate / 60 if rate else 0
            log.info("%d / %d saved | about %.1f min left", saved, len(todo), left)
    except KeyboardInterrupt:
        log.info("Stopped. Run the same command again to continue.")

    log.info("Done. Summaries in Chroma: %d", cards.count())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Save existing summaries to Chroma")
    parser.add_argument("--redo", action="store_true",
                        help="save all summaries again, even ones already saved")
    main(parser.parse_args().redo)
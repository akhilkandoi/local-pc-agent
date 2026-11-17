# =============================================================================
# indexer/crawler.py
# -----------------------------------------------------------------------------
# Walks your drives and fills the `files` table in SQLite.
# It only looks at file INFO (name, size, dates), never at file contents.
#
# Each file gets a starting status:
#   pending        -> has readable text (code, docs, images for OCR)
#   metadata_only  -> everything else (video, zip, ...): only the row is kept
#
# Re-running is safe and fast:
#   - new files are added
#   - changed files (size or modified time differs) go back to their start status
#   - unchanged files are left alone
#   - files that no longer exist are removed from the database
#
# Usage (from the project root):
#   python -m indexer.crawler                 # full scan of the auto-detected folders
#   python -m indexer.crawler D:\code         # scan ONE folder (good for testing)
# =============================================================================

import os
import sys
import time
from pathlib import Path

import config
from core import db
from core.logger import get_logger
from indexer import filters

log = get_logger(__name__)

BATCH_SIZE = 50          # rows written to the database at a time
PROGRESS_EVERY = 100    # print a progress line every N files

# Extensions whose text we will try to read later
_READABLE = config.TEXT_EXTENSIONS | config.DOC_EXTENSIONS | config.IMAGE_EXTENSIONS


def _start_status(ext: str) -> str:
    """Pick the starting status for a file based on its type."""
    return "pending" if ext in _READABLE else "metadata_only"


def _is_link(entry: os.DirEntry) -> bool:
    """True for symlinks and Windows junctions.

    We don't follow these: they can point back up the folder tree
    and make the crawler loop forever.
    """
    if entry.is_symlink():
        return True
    is_junction = getattr(entry, "is_junction", None)   # exists in Python 3.12+
    return bool(is_junction and is_junction())


def _walk(root: Path, scan_started: float, stats: dict):
    """Yield one dict per file found under `root` (one dict = one database row).

    Uses os.scandir, which on Windows returns size and dates together with the
    name, so we don't have to ask the disk again for every file.
    """
    stack = [str(root)]           # folders still to visit
    while stack:
        current = stack.pop()
        try:
            entries = list(os.scandir(current))
        except OSError as e:
            # Folder locked or no permission: note it and move on
            stats["unreadable_dirs"] += 1
            log.debug("cannot open folder %s: %s", current, e)
            if current == str(root):
                stats["root_failed"] = True
            continue

        for entry in entries:
            try:
                if _is_link(entry):
                    continue

                # ---- folders: queue them, unless filtered out ----
                if entry.is_dir(follow_symlinks=False):
                    if filters.skip_dir(entry.path):
                        stats["skipped_dirs"] += 1
                    else:
                        stack.append(entry.path)
                    continue

                if not entry.is_file(follow_symlinks=False):
                    continue                      # sockets, devices, etc.

                # ---- files: check filters, then build the row ----
                info = entry.stat(follow_symlinks=False)
                reason = filters.skip_file(entry.name, info.st_size)
                if reason:
                    stats["skipped_files"] += 1
                    log.debug("skip %s (%s)", entry.path, reason)
                    continue

                ext = os.path.splitext(entry.name)[1].lower()
                yield {
                    "path": entry.path,
                    "name": entry.name,
                    "ext": ext,
                    "folder": current,
                    "drive": os.path.splitdrive(entry.path)[0].upper(),
                    "size_bytes": info.st_size,
                    "modified_at": info.st_mtime,
                    "created_at": info.st_ctime,   # creation time on Windows
                    "status": _start_status(ext),
                    "last_seen": scan_started,
                }
            except OSError as e:
                stats["errors"] += 1
                log.debug("cannot read %s: %s", entry.path, e)


def crawl(roots: list[Path] | None = None) -> dict:
    """Scan folders and update the database. Returns a dict of statistics.

    roots=None  -> full scan of the auto-detected folders (also removes
                   database rows for files that have disappeared)
    roots=[...] -> scan only those folders (no removal, since files outside
                   them were simply not looked at)
    """
    full_scan = roots is None
    if full_scan:
        roots = config.get_index_roots()

    db.init_db()
    scan_started = time.time()
    stats = {
        "files_seen": 0, "skipped_files": 0, "skipped_dirs": 0,
        "unreadable_dirs": 0, "errors": 0, "removed": 0, "root_failed": False,
    }

    log.info("Scanning %d folder(s)...", len(roots))
    with db.connect() as conn:
        for root in roots:
            log.info("Scanning %s", root)
            batch = []
            for row in _walk(root, scan_started, stats):
                batch.append(row)
                stats["files_seen"] += 1

                if len(batch) >= BATCH_SIZE:
                    db.upsert_files(conn, batch)
                    conn.commit()              # save so a crash loses little
                    batch = []

                if stats["files_seen"] % PROGRESS_EVERY == 0:
                    log.info("  ...%d files so far", stats["files_seen"])

            if batch:                          # write the final partial batch
                db.upsert_files(conn, batch)
                conn.commit()

        # Remove files that disappeared, but only after a COMPLETE scan.
        # If a drive failed to open, we'd wrongly delete everything on it.
        if full_scan and not stats["root_failed"]:
            stats["removed"] = db.remove_missing_files(conn, scan_started)
        elif full_scan:
            log.warning("A root folder could not be opened: skipping cleanup "
                        "of deleted files to be safe")

        counts = db.status_counts(conn)

    seconds = time.time() - scan_started
    log.info("Done in %.1f s: %d files seen, %d skipped, %d removed",
             seconds, stats["files_seen"], stats["skipped_files"], stats["removed"])
    log.info("Status counts: %s", counts)
    return stats


# -----------------------------------------------------------------------------
# Run directly: `python -m indexer.crawler [folder ...]`
# -----------------------------------------------------------------------------
if __name__ == "__main__":
    folders = [Path(p) for p in sys.argv[1:]] or None
    crawl(folders)
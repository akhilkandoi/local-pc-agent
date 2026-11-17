# =============================================================================
# indexer/watcher.py
# -----------------------------------------------------------------------------
# Keeps the index fresh while it runs. Leave it open in a terminal.
#
# On start:   a quick crawl + pipeline run, to catch changes made while the
#             watcher was off (it cannot see those on its own).
# Then:       listens for file changes on the same folders the crawler scans.
#             Changes are collected, and once things have been quiet for
#             QUIET_SECONDS, they are applied to SQLite and the pipeline runs.
#
# Why wait? Saving one file fires several events, and copying a folder fires
# thousands. Waiting turns that into one batch of work.
#
#   new / changed file  -> row added or reset to pending -> pipeline reads it
#   deleted file/folder -> rows removed (Chroma cleaned by the pipeline's
#                          startup cleanup)
#   new / moved folder  -> crawled
#
# Ignored: anything inside excluded folders (node_modules, .git, our own
# data/ and logs/ ...), using the same rules as the crawler.
#
# Usage:  python -m indexer.watcher        (Ctrl-C to stop)
# =============================================================================

import os
import threading
import time
from pathlib import Path

from watchdog.events import FileSystemEventHandler
from watchdog.observers import Observer

import config
from core import db, power
from core.logger import get_logger
from core.notify import notify
from indexer import crawler, filters, pipeline

log = get_logger(__name__)

QUIET_SECONDS = 10    # wait this long after the last event before working


# -----------------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------------
def _in_excluded_dir(path: str) -> bool:
    """True if any folder above `path` is excluded (node_modules, data/ ...)."""
    parent = os.path.dirname(path)
    while parent and parent != os.path.dirname(parent):
        if filters.skip_dir(parent):
            return True
        parent = os.path.dirname(parent)
    return False


def _build_row(path: str):
    """Make a database row for one file, or None if it should not be indexed."""
    try:
        if not os.path.isfile(path):
            return None
        info = os.stat(path)
    except OSError:
        return None                       # vanished or locked: ignore

    name = os.path.basename(path)
    if filters.skip_file(name, info.st_size):
        return None

    ext = os.path.splitext(name)[1].lower()
    return {
        "path": path,
        "name": name,
        "ext": ext,
        "folder": os.path.dirname(path),
        "drive": os.path.splitdrive(path)[0].upper(),
        "size_bytes": info.st_size,
        "modified_at": info.st_mtime,
        "created_at": info.st_ctime,
        "status": crawler._start_status(ext),
        "last_seen": time.time(),
    }


def _delete_path(conn, path: str):
    """Remove a file's row, or every row inside a deleted folder."""
    prefix = path.rstrip("\\/") + os.sep
    conn.execute(
        "DELETE FROM files WHERE path = ? OR substr(path, 1, ?) = ?",
        (path, len(prefix), prefix),
    )


# -----------------------------------------------------------------------------
# Collecting events (runs on watchdog's own threads)
# -----------------------------------------------------------------------------
class _Collector(FileSystemEventHandler):
    def __init__(self):
        self.lock = threading.Lock()
        self.files = set()       # file paths that changed
        self.folders = set()     # folder paths that appeared/moved/vanished
        self.last_event = 0.0

    def on_any_event(self, event):
        if event.event_type not in ("created", "modified", "deleted", "moved"):
            return
        if event.is_directory and event.event_type == "modified":
            return                # folders "modify" constantly: ignore

        paths = [os.fsdecode(event.src_path)]
        if event.event_type == "moved":
            paths.append(os.fsdecode(event.dest_path))

        with self.lock:
            for p in paths:
                if _in_excluded_dir(p):
                    continue
                if event.is_directory:
                    if not filters.skip_dir(p):
                        self.folders.add(p)
                else:
                    self.files.add(p)
                self.last_event = time.time()

    def take_if_quiet(self):
        """Return (files, folders) once events have settled, else None."""
        with self.lock:
            waiting = self.files or self.folders
            if not waiting or time.time() - self.last_event < QUIET_SECONDS:
                return None
            batch = (self.files, self.folders)
            self.files, self.folders = set(), set()
            return batch


# -----------------------------------------------------------------------------
# Applying changes
# -----------------------------------------------------------------------------
def _apply_changes(files: set, folders: set):
    """Update SQLite only. Cheap, so it runs even on battery."""
    log.info("Changes: %d file(s), %d folder(s)", len(files), len(folders))
    new_folders = []

    with db.connect() as conn:
        for folder in folders:
            if os.path.isdir(folder):
                new_folders.append(folder)        # crawl it below
            else:
                _delete_path(conn, folder)        # folder is gone

        rows = []
        for path in files:
            if os.path.exists(path):
                row = _build_row(path)
                if row:
                    rows.append(row)
            else:
                _delete_path(conn, path)          # file is gone
        if rows:
            db.upsert_files(conn, rows)

    if new_folders:
        crawler.crawl([Path(f) for f in new_folders])


def _waiting_count() -> int:
    """How many files still need the heavy work (extract/embed/summarize)."""
    with db.connect(read_only=True) as conn:
        counts = db.status_counts(conn)
    return sum(counts.get(s, 0) for s in pipeline.WORK_STATUSES)


def _run_pipeline():
    """Run the pipeline, pausing if power is lost; survive Ollama being down."""
    try:
        pipeline.run(keep_going=power.heavy_work_allowed)
    except SystemExit as e:
        log.error("pipeline not run: %s", e)


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------
CHECK_EVERY = 15      # seconds between "is there work, and may we do it?" checks
RETRY_AFTER = 60      # seconds to wait after a pipeline attempt


def watch():
    if config.SCAN_MODE == "manual":
        print("SCAN_MODE is 'manual': the watcher is off. Run scan.bat to scan.")
        return

    db.init_db()
    log.info("Catching up on changes made while the watcher was off...")
    crawler.crawl()

    handler = _Collector()
    observer = Observer()
    for root in config.get_index_roots():
        if os.path.isdir(root):
            observer.schedule(handler, str(root), recursive=True)
            log.info("Watching %s", root)
    observer.start()
    log.info("Watcher running (mode: %s). Press Ctrl-C to stop.", config.SCAN_MODE)

    last_check = 0.0
    next_try = 0.0
    paused_notified = False

    try:
        while True:
            time.sleep(1)

            batch = handler.take_if_quiet()
            if batch:
                _apply_changes(*batch)
                last_check = 0.0                  # look for work right away

            now = time.time()
            if now - last_check < CHECK_EVERY or now < next_try:
                continue
            last_check = now

            waiting = _waiting_count()
            if waiting == 0:
                paused_notified = False
                continue

            if power.heavy_work_allowed():
                notify("PC Agent", f"Indexing {waiting} file(s)...")
                paused_notified = False
                _run_pipeline()
                next_try = time.time() + RETRY_AFTER
            elif not paused_notified:
                notify("PC Agent paused",
                       f"{waiting} file(s) waiting. Plug in the charger to continue.")
                paused_notified = True
    except KeyboardInterrupt:
        log.info("Stopping watcher...")
    finally:
        observer.stop()
        observer.join()


if __name__ == "__main__":
    watch()
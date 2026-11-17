# =============================================================================
# core/db.py
# -----------------------------------------------------------------------------
# The SQLite database: our "table of contents" for your whole PC.
#
# Two tables:
#   files  - one row per file: path, size, dates, pipeline status, summary
#   chunks - one row per text piece of a file, with a fingerprint (hash) so
#            we can tell which pieces changed when a file is edited
#
# Status of a file (so a scan can stop and resume without starting over):
#   pending        found, text not read yet
#   extracted      text read and cut into chunks
#   embedded       chunks stored in Chroma (searchable by meaning)
#   summarized     summary written (final state for text files)
#   metadata_only  no readable text (video, zip...): only the row is kept
#   failed         something went wrong (see the `error` column)
#
# Other files use it like this:
#     from core import db
#     db.init_db()
#     with db.connect() as conn:
#         conn.execute("SELECT ...")
#
# Run `python -m core.db` to create the database and print a quick report.
# =============================================================================

import sqlite3
import time
from contextlib import contextmanager

import config
from core.logger import get_logger

log = get_logger(__name__)

# -----------------------------------------------------------------------------
# Table definitions
# -----------------------------------------------------------------------------
SCHEMA = """
CREATE TABLE IF NOT EXISTS files (
    id           INTEGER PRIMARY KEY,        -- unique number for each file
    path         TEXT NOT NULL UNIQUE,       -- full path, e.g. D:\\work\\tax.pdf
    name         TEXT NOT NULL,              -- file name only, e.g. tax.pdf
    ext          TEXT NOT NULL,              -- lowercase extension, e.g. .pdf
    folder       TEXT NOT NULL,              -- the folder it sits in
    drive        TEXT NOT NULL,              -- drive letter, e.g. D:
    size_bytes   INTEGER NOT NULL,           -- size on disk
    modified_at  REAL NOT NULL,              -- last-modified time (unix seconds)
    created_at   REAL,                       -- creation time (unix seconds)
    status       TEXT NOT NULL DEFAULT 'pending',  -- see list at the top
    error        TEXT,                       -- why it failed, if it did
    summary      TEXT,                       -- 1-2 sentence "what is this file"
    last_seen    REAL NOT NULL,              -- scan time that last saw this file
    indexed_at   REAL                        -- when we last finished processing it
);

CREATE TABLE IF NOT EXISTS chunks (
    id           INTEGER PRIMARY KEY,
    file_id      INTEGER NOT NULL,
    chunk_index  INTEGER NOT NULL,
    chunk_hash   TEXT NOT NULL,
    chroma_id    TEXT NOT NULL,
    summary      TEXT,
    text         TEXT,                       -- chunk content, for keyword search
    UNIQUE (file_id, chunk_index),
    FOREIGN KEY (file_id) REFERENCES files(id) ON DELETE CASCADE
);

-- Indexes make searches fast (like the index at the back of a book)
CREATE INDEX IF NOT EXISTS idx_files_status   ON files(status);
CREATE INDEX IF NOT EXISTS idx_files_ext      ON files(ext);
CREATE INDEX IF NOT EXISTS idx_files_modified ON files(modified_at);
CREATE INDEX IF NOT EXISTS idx_files_folder   ON files(folder);
CREATE INDEX IF NOT EXISTS idx_files_name     ON files(name);
CREATE INDEX IF NOT EXISTS idx_chunks_file    ON chunks(file_id);
"""

# -----------------------------------------------------------------------------
# Keyword search (FTS5). "External content" tables: the index points at the
# real tables and holds no second copy of the text. The triggers keep it in
# sync whenever rows are added, changed, or deleted, so no other code has to.
#   chunk_fts  searches chunk text           (rowid = chunks.id)
#   name_fts   searches file names           (rowid = files.id)
# File names are split at _ - . so "Attention_is_all_you_need.pdf" becomes
# the words: attention is all you need pdf.
# The WHERE old.text IS NOT NULL guards protect chunks saved before this
# column existed (their text is filled in by backfill_keywords.py).
# -----------------------------------------------------------------------------
FTS_SCHEMA = """
CREATE VIRTUAL TABLE IF NOT EXISTS chunk_fts USING fts5(
    text, content='chunks', content_rowid='id');
CREATE VIRTUAL TABLE IF NOT EXISTS name_fts USING fts5(
    name, content='files', content_rowid='id');

CREATE TRIGGER IF NOT EXISTS chunks_ai AFTER INSERT ON chunks BEGIN
    INSERT INTO chunk_fts(rowid, text) VALUES (new.id, new.text);
END;
CREATE TRIGGER IF NOT EXISTS chunks_ad AFTER DELETE ON chunks BEGIN
    INSERT INTO chunk_fts(chunk_fts, rowid, text)
        SELECT 'delete', old.id, old.text WHERE old.text IS NOT NULL;
END;
CREATE TRIGGER IF NOT EXISTS chunks_au AFTER UPDATE OF text ON chunks BEGIN
    INSERT INTO chunk_fts(chunk_fts, rowid, text)
        SELECT 'delete', old.id, old.text WHERE old.text IS NOT NULL;
    INSERT INTO chunk_fts(rowid, text) VALUES (new.id, new.text);
END;

CREATE TRIGGER IF NOT EXISTS files_ai AFTER INSERT ON files BEGIN
    INSERT INTO name_fts(rowid, name) VALUES (new.id, new.name);
END;
CREATE TRIGGER IF NOT EXISTS files_ad AFTER DELETE ON files BEGIN
    INSERT INTO name_fts(name_fts, rowid, name) VALUES ('delete', old.id, old.name);
END;
CREATE TRIGGER IF NOT EXISTS files_au AFTER UPDATE OF name ON files BEGIN
    INSERT INTO name_fts(name_fts, rowid, name) VALUES ('delete', old.id, old.name);
    INSERT INTO name_fts(rowid, name) VALUES (new.id, new.name);
END;
"""

# -----------------------------------------------------------------------------
# Opening the database
# -----------------------------------------------------------------------------
@contextmanager
def connect(read_only: bool = False):
    """Open the database, hand it to the caller, then save and close it.

    read_only=True is for the agent's SQL tool: even a bad query cannot
    change anything, because SQLite itself refuses to write.

    Use it with `with`, so the connection always closes properly:
        with db.connect() as conn:
            conn.execute(...)
    """
    if read_only:
        # "ro" mode: the file is opened for reading only
        uri = f"file:{config.DB_PATH.as_posix()}?mode=ro"
        conn = sqlite3.connect(uri, uri=True, timeout=30)
    else:
        conn = sqlite3.connect(config.DB_PATH, timeout=30)
        # WAL mode lets the agent read while the indexer is writing
        conn.execute("PRAGMA journal_mode=WAL")
        # Make SQLite enforce the "delete chunks with their file" rule
        conn.execute("PRAGMA foreign_keys=ON")

    # Rows can be read by column name: row["path"] instead of row[0]
    conn.row_factory = sqlite3.Row

    try:
        yield conn
        if not read_only:
            conn.commit()      # save changes if nothing went wrong
    except Exception:
        if not read_only:
            conn.rollback()    # undo half-finished changes on error
        raise
    finally:
        conn.close()


def init_db():
    """Create the tables if they don't exist yet. Safe to call every run."""
    with connect() as conn:
        conn.executescript(SCHEMA)
        # Databases made before keyword search have no `text` column yet
        columns = {r["name"] for r in conn.execute("PRAGMA table_info(chunks)")}
        if "text" not in columns:
            conn.execute("ALTER TABLE chunks ADD COLUMN text TEXT")
        conn.executescript(FTS_SCHEMA)
    log.info("Database ready at %s", config.DB_PATH)


# -----------------------------------------------------------------------------
# Writing file rows (used by the crawler)
# -----------------------------------------------------------------------------
def upsert_files(conn, rows: list[dict]):
    """Insert new files, or update ones we already know. Works in batches.

    Each dict in `rows` needs: path, name, ext, folder, drive, size_bytes,
    modified_at, created_at, status (the status to use if the file is new
    or has changed), last_seen.

    The key rule: if a known file has the SAME size and modified time as
    before, we leave its status alone (nothing to redo). If either changed,
    the status goes back to its starting value so the pipeline reprocesses it.
    """
    conn.executemany(
        """
        INSERT INTO files
            (path, name, ext, folder, drive, size_bytes,
             modified_at, created_at, status, last_seen)
        VALUES
            (:path, :name, :ext, :folder, :drive, :size_bytes,
             :modified_at, :created_at, :status, :last_seen)
        ON CONFLICT(path) DO UPDATE SET
            name        = excluded.name,
            ext         = excluded.ext,
            folder      = excluded.folder,
            drive       = excluded.drive,
            created_at  = excluded.created_at,
            last_seen   = excluded.last_seen,
            -- changed file -> restart its pipeline, clear the old error
            status = CASE
                WHEN files.size_bytes != excluded.size_bytes
                  OR files.modified_at != excluded.modified_at
                THEN excluded.status ELSE files.status END,
            error = CASE
                WHEN files.size_bytes != excluded.size_bytes
                  OR files.modified_at != excluded.modified_at
                THEN NULL ELSE files.error END,
            size_bytes  = excluded.size_bytes,
            modified_at = excluded.modified_at
        """,
        rows,
    )


def remove_missing_files(conn, scan_started: float) -> int:
    """Delete rows for files that no longer exist on disk.

    Every file the crawler sees gets `last_seen` set to this scan's start
    time. Any file still carrying an older time was not seen, so it has been
    deleted or moved. Its chunk rows go too (automatic cascade).

    Returns how many files were removed. The caller also needs to remove
    their chunks from Chroma (the pipeline will handle that).
    """
    cur = conn.execute("DELETE FROM files WHERE last_seen < ?", (scan_started,))
    return cur.rowcount


# -----------------------------------------------------------------------------
# Pipeline helpers (used by the later steps)
# -----------------------------------------------------------------------------
def set_status(conn, file_id: int, status: str, error: str | None = None):
    """Move a file to a new stage. Records the time when it reaches the end."""
    done = status in ("summarized", "metadata_only", "failed")
    conn.execute(
        "UPDATE files SET status = ?, error = ?, indexed_at = ? WHERE id = ?",
        (status, error, time.time() if done else None, file_id),
    )


def get_files_by_status(conn, status: str, limit: int = 100):
    """Fetch the next batch of files waiting at a given stage.

    Newest-modified files come first, so the things you touched recently
    become searchable before old archives.
    """
    return conn.execute(
        "SELECT * FROM files WHERE status = ? ORDER BY modified_at DESC LIMIT ?",
        (status, limit),
    ).fetchall()


def status_counts(conn) -> dict:
    """Return {status: how many files}. Used for the progress display."""
    rows = conn.execute(
        "SELECT status, COUNT(*) AS n FROM files GROUP BY status"
    ).fetchall()
    return {r["status"]: r["n"] for r in rows}


# -----------------------------------------------------------------------------
# Self-test: `python -m core.db` creates the database and prints a report
# -----------------------------------------------------------------------------
if __name__ == "__main__":
    init_db()
    with connect() as conn:
        tables = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name"
        ).fetchall()
        print("Tables:", [t["name"] for t in tables])
        print("File counts by status:", status_counts(conn))
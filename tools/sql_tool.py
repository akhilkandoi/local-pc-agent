# =============================================================================
# tools/sql_tool.py
# -----------------------------------------------------------------------------
# Lets the agent ask exact questions about your files: sizes, dates, types,
# folders, names, summaries.
#
#   run_sql(query) -> dict
#       {"ok": True,  "columns": [...], "rows": [[...], ...], "truncated": bool}
#       {"ok": False, "error": "message the model can learn from"}
#
# Safety, in layers (a small model WILL write odd queries):
#   1. The database is opened read-only, so SQLite itself refuses any write.
#   2. Only a single SELECT (or WITH ... SELECT) statement is accepted.
#   3. A timeout cancels slow queries.
#   4. At most SQL_MAX_ROWS rows come back, and long text is shortened, so
#      the answer fits the small context window.
#
# SCHEMA_HELP is shown to the model in the tool description (registry.py),
# so it knows the table and column names. Keep it short and accurate.
#
# Test: python -m tools.sql_tool
# =============================================================================

import re
import sqlite3
import time

import config
from core import db
from core.logger import get_logger

log = get_logger(__name__)

# Shown to the model. Dates are stored as unix seconds, so we tell it how
# to turn them into readable dates and how to filter by time.
SCHEMA_HELP = """\
Table files (one row per file on this PC):
  path TEXT, name TEXT, ext TEXT (lowercase, like '.pdf'), folder TEXT,
  drive TEXT (like 'D:'), size_bytes INTEGER,
  modified_at REAL and created_at REAL (unix seconds),
  status TEXT, summary TEXT (short description of the file, may be NULL).
Dates: show with datetime(modified_at, 'unixepoch', 'localtime').
Last 7 days: modified_at > strftime('%s','now','-7 days').
Text search: name LIKE '%invoice%'. Sizes: 1 MB = 1048576 bytes.
Only SELECT is allowed. Always add LIMIT."""

# Words that must not appear in a query, even inside a SELECT
_FORBIDDEN = re.compile(
    r"\b(insert|update|delete|drop|alter|create|replace|attach|detach|"
    r"pragma|vacuum|reindex)\b",
    re.IGNORECASE,
)

MAX_CELL_CHARS = 300      # long summaries are cut to this many characters


def _check_query(query: str) -> str | None:
    """Return an error message if the query is not allowed, else None."""
    q = query.strip().rstrip(";").strip()
    if not q:
        return "Empty query."
    if ";" in q:
        return "Only one statement is allowed (remove the ';')."
    if not re.match(r"(?i)^(select|with)\b", q):
        return "Only SELECT queries are allowed."
    if _FORBIDDEN.search(q):
        return "That query contains a forbidden keyword. Only reading is allowed."
    return None


def run_sql(query: str) -> dict:
    """Run one read-only query and return rows the model can read."""
    problem = _check_query(query)
    if problem:
        log.info("sql_tool rejected: %s", problem)
        return {"ok": False, "error": problem}

    q = query.strip().rstrip(";").strip()
    started = time.time()

    try:
        with db.connect(read_only=True) as conn:
            # Cancel the query if it runs too long
            conn.set_progress_handler(
                lambda: 1 if time.time() - started > config.SQL_TIMEOUT_SEC else 0,
                10_000,
            )
            cursor = conn.execute(q)
            columns = [d[0] for d in cursor.description]
            fetched = cursor.fetchmany(config.SQL_MAX_ROWS + 1)
    except sqlite3.Error as e:
        # Give the model the real message so it can fix its query and retry
        log.info("sql_tool error: %s", e)
        return {"ok": False, "error": f"SQL error: {e}"}

    truncated = len(fetched) > config.SQL_MAX_ROWS
    rows = []
    for r in fetched[:config.SQL_MAX_ROWS]:
        row = []
        for value in r:
            if isinstance(value, str) and len(value) > MAX_CELL_CHARS:
                value = value[:MAX_CELL_CHARS] + "..."
            row.append(value)
        rows.append(row)

    # Log the query and the row count, but not the contents (unless asked)
    log.info("sql_tool | %s | %d rows", q.replace("\n", " ")[:200], len(rows))
    if config.LOG_TOOL_RESULTS:
        log.debug("sql_tool result: %s", rows)

    return {"ok": True, "columns": columns, "rows": rows, "truncated": truncated}


# -----------------------------------------------------------------------------
# Self-test: `python -m tools.sql_tool`
# -----------------------------------------------------------------------------
if __name__ == "__main__":
    tests = [
        "SELECT name, size_bytes FROM files ORDER BY size_bytes DESC LIMIT 3",
        "SELECT ext, COUNT(*) AS n FROM files GROUP BY ext ORDER BY n DESC LIMIT 5",
        "SELECT name, datetime(modified_at,'unixepoch','localtime') AS changed "
        "FROM files WHERE modified_at > strftime('%s','now','-7 days') LIMIT 5",
        "DELETE FROM files",                       # must be rejected
        "SELECT * FROM files; DROP TABLE files",   # must be rejected
        "SELECT nope FROM files",                  # error the model can read
    ]
    for t in tests:
        print("\n>", t)
        print(run_sql(t))
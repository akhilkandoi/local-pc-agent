# =============================================================================
# tools/read_file_tool.py
# -----------------------------------------------------------------------------
# Lets the agent read a file's text, a piece at a time.
#
#   read_file(path, start=0) -> dict
#       {"ok": True, "path", "text", "start", "end", "total_chars", "has_more"}
#       {"ok": False, "error": "..."}
#
# The agent asks for `start=0` first. If "has_more" is true, it can call again
# with start=<previous end> to continue. Each call returns at most
# config.READ_FILE_MAX_CHARS characters, to protect the small context window.
#
# Only files the index knows about can be read (they must be in the database),
# so the agent cannot be tricked into reading arbitrary paths like system
# files. Text comes from the same extractors the indexer uses (PDF, Word,
# Excel, code, text), so it works on every file type we index.
#
# Logs the path and sizes, never the text.
#
# Test: python -m tools.read_file_tool "D:\path\to\file"
# =============================================================================

import os

import config
from core import db
from core.logger import get_logger
from indexer.extractors import extract

log = get_logger(__name__)


def _known_file(path: str):
    """Return the database row for this path, or None if it is not indexed."""
    with db.connect(read_only=True) as conn:
        return conn.execute(
            "SELECT path, ext FROM files WHERE path = ? COLLATE NOCASE", (path,)
        ).fetchone()


def read_file(path: str, start: int = 0) -> dict:
    """Return one slice of a file's text."""
    row = _known_file((path or "").strip())
    if row is None:
        return {"ok": False, "error": "That path is not in the index. "
                "Use the SQL tool to find the exact path first."}

    try:
        start = max(0, int(start))
    except (TypeError, ValueError):
        start = 0

    try:
        text = extract(row["path"], row["ext"])
    except Exception as e:
        log.warning("read_file failed: %s", e)
        return {"ok": False, "error": f"Could not read the file: {e}"}

    if not text:
        return {"ok": False, "error": "This file has no readable text "
                "(it may be a video, image, or archive)."}

    end = min(start + config.READ_FILE_MAX_CHARS, len(text))
    log.info("read_file | %s | chars %d-%d of %d",
             os.path.basename(row["path"]), start, end, len(text))

    return {
        "ok": True,
        "path": row["path"],
        "text": text[start:end],
        "start": start,
        "end": end,
        "total_chars": len(text),
        "has_more": end < len(text),
    }


# -----------------------------------------------------------------------------
# Self-test: `python -m tools.read_file_tool "path"`
# -----------------------------------------------------------------------------
if __name__ == "__main__":
    import sys

    target = sys.argv[1] if len(sys.argv) > 1 else str(config.BASE_DIR / "config.py")
    first = read_file(target)
    if not first["ok"]:
        print(first)
    else:
        print(f"chars {first['start']}-{first['end']} of {first['total_chars']}, "
              f"has_more={first['has_more']}")
        print(first["text"][:300])
        if first["has_more"]:
            second = read_file(target, start=first["end"])
            print(f"\nsecond call: chars {second['start']}-{second['end']}")
        print("\nnot indexed ->", read_file(r"C:\Windows\System32\drivers\etc\hosts"))
# =============================================================================
# tools/chroma_tool.py
# -----------------------------------------------------------------------------
# Lets the agent search file CONTENT and NAMES. Hybrid search: four ranked
# lists are merged into one.
#
#   search_content(query, ext=None, folder=None, top_k=None) -> dict
#       {"ok": True,  "results": [{"path", "name", "snippet", "file_summary",
#                                  "matched_by", "distance"}, ...]}
#       {"ok": False, "error": "..."}
#
# The four searches:
#   meaning  Chroma "chunks", pieces of text closest in meaning
#   keyword  SQLite FTS5 over chunk text (exact words, ranked by BM25)
#   name     SQLite FTS5 over file names (ranked by BM25)
#   summary  NEW: Chroma "file_summaries", files whose overall summary is
#            closest in meaning (finds files by TOPIC, even if no single
#            chunk mentions it)
#
# Merging (reciprocal rank fusion): each list is reduced to one entry per
# file, and a file scores 1 / (RRF_K + rank) from every list it appears in.
# Files that rank well in several lists come out on top.
#
# `matched_by` tells the model WHY a file was returned, so a file matched only
# by one stray word can be judged weak.
#
# Filters (all optional): ext (like ".pdf"), folder (a name or part of a path).
# Logs the query and result count only, never file text.
#
# Test: python -m tools.chroma_tool
# =============================================================================

import re
import sqlite3

import config
from core import db
from core.logger import get_logger
from indexer import embedder

log = get_logger(__name__)

MAX_DISTANCE = 0.45          # chunk meaning matches farther than this are dropped
SUMMARY_MAX_DISTANCE = 0.55  # NEW: same idea for summaries (looser: a summary
                             # is short and general, so distances run higher)
OVERFETCH = 8                # each search fetches top_k * this many candidates
RRF_K = 60                   # standard constant for reciprocal rank fusion


# -----------------------------------------------------------------------------
# The four searches. Each returns a best-first list of dicts with a "path".
# -----------------------------------------------------------------------------
def _fts_query(query: str) -> str:
    """Turn plain words into a safe FTS5 query: "a" OR "b" OR "c".

    OR keeps a long question from needing every word. BM25 ranking gives
    files with more (and rarer) matching words a better position.
    """
    words = dict.fromkeys(w for w in re.findall(r"[a-z0-9]+", query.lower()) if len(w) > 1)
    return " OR ".join(f'"{w}"' for w in words)


def _run_fts(sql: str, params: list) -> list[dict]:
    try:
        with db.connect(read_only=True) as conn:
            return [dict(r) for r in conn.execute(sql, params).fetchall()]
    except sqlite3.OperationalError as e:
        # Keyword index missing: run indexer.backfill_keywords
        log.warning("keyword search unavailable: %s", e)
        return []


def _meaning(query, ext, limit):
    where = {"ext": ext} if ext else None
    hits = embedder.search(query, top_k=limit, where=where)
    return [h for h in hits if h["distance"] <= MAX_DISTANCE]


def _summary(query, ext, limit):
    """NEW: files whose summary is close in meaning to the query."""
    where = {"ext": ext} if ext else None
    hits = embedder.search_summaries(query, top_k=limit, where=where)
    return [h for h in hits if h["distance"] <= SUMMARY_MAX_DISTANCE]


def _keyword(fts, ext, limit):
    sql = ("SELECT f.path, f.name, c.text FROM chunk_fts "
           "JOIN chunks c ON c.id = chunk_fts.rowid "
           "JOIN files f ON f.id = c.file_id WHERE chunk_fts MATCH ?")
    params = [fts]
    if ext:
        sql += " AND f.ext = ?"
        params.append(ext)
    return _run_fts(sql + " ORDER BY bm25(chunk_fts) LIMIT ?", params + [limit])


def _names(fts, ext, limit):
    sql = ("SELECT f.path, f.name FROM name_fts "
           "JOIN files f ON f.id = name_fts.rowid WHERE name_fts MATCH ?")
    params = [fts]
    if ext:
        sql += " AND f.ext = ?"
        params.append(ext)
    return _run_fts(sql + " ORDER BY bm25(name_fts) LIMIT ?", params + [limit])


# -----------------------------------------------------------------------------
# Merging
# -----------------------------------------------------------------------------
def _fuse(lists, in_folder):
    """Merge ranked lists [(source, items)] into one list of files, best first."""
    scores, info = {}, {}
    for source, items in lists:
        rank, seen = 0, set()
        for it in items:
            path = it["path"]
            if path in seen or not in_folder(path):
                continue
            seen.add(path)
            rank += 1
            scores[path] = scores.get(path, 0.0) + 1.0 / (RRF_K + rank)
            entry = info.setdefault(path, {"name": it["name"], "snippet": "",
                                           "matched_by": [], "distance": None})
            entry["matched_by"].append(source)
            # NEW: a summary hit has no chunk text to show (the file summary
            # is returned separately), so it never fills the snippet.
            if source != "summary" and not entry["snippet"] and it.get("text"):
                entry["snippet"] = it["text"][:config.CHUNK_PREVIEW_CHARS]
            if source == "meaning":
                entry["distance"] = it["distance"]
    ordered = sorted(scores, key=scores.get, reverse=True)
    return [(p, info[p]) for p in ordered]


def _summaries(paths: list[str]) -> dict:
    if not paths:
        return {}
    marks = ",".join("?" * len(paths))
    with db.connect(read_only=True) as conn:
        rows = conn.execute(
            f"SELECT path, summary FROM files WHERE path IN ({marks})", paths).fetchall()
    return {r["path"]: r["summary"] for r in rows}


# -----------------------------------------------------------------------------
# The one function the registry calls
# -----------------------------------------------------------------------------
def search_content(query: str, ext: str | None = None,
                   folder: str | None = None, top_k: int | None = None) -> dict:
    query = (query or "").strip()
    if not query:
        return {"ok": False, "error": "Empty query."}

    top_k = min(top_k or config.CHROMA_TOP_K, 10)
    pool = top_k * OVERFETCH
    if ext:
        ext = ext.lower()
        ext = ext if ext.startswith(".") else "." + ext

    folder_norm = folder.lower().replace("/", "\\").strip("\\") if folder else None
    in_folder = lambda path: not folder_norm or folder_norm in path.lower()

    try:
        meaning = _meaning(query, ext, pool)
        summary = _summary(query, ext, pool)      # NEW
    except Exception as e:
        log.warning("chroma_tool failed: %s", e)         # usually Ollama is down
        return {"ok": False, "error": f"Search failed: {e}"}

    fts = _fts_query(query)
    keyword = _keyword(fts, ext, pool) if fts else []
    names = _names(fts, ext, pool) if fts else []

    fused = _fuse([("meaning", meaning), ("keyword", keyword),
                   ("name", names), ("summary", summary)],      # NEW: 4th list
                  in_folder)[:top_k]

    summaries = _summaries([p for p, _ in fused])
    results = [{"path": p, "name": e["name"], "snippet": e["snippet"],
                "file_summary": summaries.get(p), "matched_by": e["matched_by"],
                "distance": e["distance"]} for p, e in fused]

    log.info("chroma_tool | %r ext=%s folder=%s | %d results",
             query[:100], ext, folder, len(results))
    if config.LOG_TOOL_RESULTS:
        log.debug("chroma_tool result: %s", results)
    return {"ok": True, "results": results}


# -----------------------------------------------------------------------------
# Self-test: `python -m tools.chroma_tool`
# -----------------------------------------------------------------------------
if __name__ == "__main__":
    for q, kw in [
        ("Attention is all you need paper", {}),
        ("paper that introduces the Transformer with self-attention", {}),
        ("code that splits text into chunks", {"ext": ".py"}),
        ("how the file watcher waits before processing", {"folder": "pc-agent"}),
        ("book about finance", {}),                 # NEW: the topic-only case
        ("quantum cheese farming", {}),             # should still find nothing
    ]:
        print("\n>", q, kw)
        res = search_content(q, **kw)
        for r in res.get("results", []):
            print(f"  {r['matched_by']!s:32} {r['path']}")
        if not res.get("results"):
            print("  (no results)")
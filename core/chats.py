# =============================================================================
# core/chats.py
# -----------------------------------------------------------------------------
# Saves conversations in their own SQLite file (data/chats.db), separate from
# files.db so the agent's SQL tool can never query your chats.
#
# We store only what you see: your questions and the agent's final answers
# (not tool results). That is also all the agent's memory needs to continue
# a chat after a restart.
#
#   create_chat(title) -> id        exists(id)          list_chats()
#   get_messages(id)               add_message(id, role, content)
#   delete_chat(id)
#
# Test: python -m core.chats
# =============================================================================

import sqlite3
import time
import uuid
from contextlib import contextmanager

import config

SCHEMA = """
CREATE TABLE IF NOT EXISTS chats (
    id       TEXT PRIMARY KEY,
    title    TEXT NOT NULL,
    created  REAL NOT NULL,
    updated  REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS messages (
    id       INTEGER PRIMARY KEY,
    chat_id  TEXT NOT NULL,
    role     TEXT NOT NULL,          -- 'user' or 'assistant'
    content  TEXT NOT NULL,
    created  REAL NOT NULL,
    FOREIGN KEY (chat_id) REFERENCES chats(id) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS idx_messages_chat ON messages(chat_id);
"""


@contextmanager
def _connect():
    conn = sqlite3.connect(config.CHAT_DB_PATH, timeout=30)
    conn.execute("PRAGMA foreign_keys=ON")     # delete messages with their chat
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init():
    with _connect() as conn:
        conn.executescript(SCHEMA)


def create_chat(title: str) -> str:
    chat_id = uuid.uuid4().hex
    now = time.time()
    with _connect() as conn:
        conn.execute("INSERT INTO chats VALUES (?, ?, ?, ?)",
                     (chat_id, title.strip()[:60] or "New chat", now, now))
    return chat_id


def exists(chat_id: str | None) -> bool:
    if not chat_id:
        return False
    with _connect() as conn:
        return conn.execute("SELECT 1 FROM chats WHERE id = ?", (chat_id,)).fetchone() is not None


def list_chats() -> list[dict]:
    """Newest activity first."""
    with _connect() as conn:
        rows = conn.execute(
            "SELECT id, title FROM chats ORDER BY updated DESC").fetchall()
    return [dict(r) for r in rows]


def get_messages(chat_id: str) -> list[dict]:
    with _connect() as conn:
        rows = conn.execute(
            "SELECT role, content FROM messages WHERE chat_id = ? ORDER BY id",
            (chat_id,)).fetchall()
    return [dict(r) for r in rows]


def add_message(chat_id: str, role: str, content: str):
    now = time.time()
    with _connect() as conn:
        conn.execute(
            "INSERT INTO messages (chat_id, role, content, created) VALUES (?, ?, ?, ?)",
            (chat_id, role, content, now))
        conn.execute("UPDATE chats SET updated = ? WHERE id = ?", (now, chat_id))


def delete_chat(chat_id: str):
    with _connect() as conn:
        conn.execute("DELETE FROM chats WHERE id = ?", (chat_id,))


if __name__ == "__main__":
    init()
    cid = create_chat("test chat")
    add_message(cid, "user", "hello")
    add_message(cid, "assistant", "hi there")
    print(list_chats(), get_messages(cid))
    delete_chat(cid)
    print("after delete:", exists(cid))
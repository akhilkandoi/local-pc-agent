# =============================================================================
# web/server.py
# -----------------------------------------------------------------------------
# The web UI's backend (FastAPI). Start it with:  python -m web.server
#
# Routes:
#   GET    /login              login page (public)
#   POST   /api/login          {"password": "..."} -> sets the session cookie
#   POST   /api/logout
#   GET    /                   chat page (needs login)
#   GET    /api/chats          list saved chats
#   GET    /api/chats/{id}     messages of one chat
#   DELETE /api/chats/{id}     delete a chat
#   POST   /api/chat           {"message": "...", "chat_id": optional}
#                              -> streams events, one JSON per line.
#                              The first event is {"type":"chat","id":...}
#   POST   /api/scan           start "Scan now" in the background
#   GET    /api/status         index progress + whether a scan is running
#
# Chats are saved in data/chats.db. The agent's memory for a chat is rebuilt
# from the saved messages the first time that chat is used after a restart.
#
# Security (every request passes through these):
#   - Host check: only localhost / 127.0.0.1 (blocks DNS rebinding)
#   - Origin check on POST/DELETE: requests from other websites are refused
#   - Session cookie: HttpOnly, SameSite=Strict, expires after SESSION_HOURS
#   - Login guess limiting per client (see web/auth.py)
#   - Bound to 127.0.0.1 only (config.HOST); API docs pages are off
#
# One question runs at a time (the GPU is small); a second one gets "busy".
# =============================================================================

import json
import threading
from urllib.parse import urlparse

from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse, StreamingResponse

import config
from agent.loop import run_turn
from agent.memory import Memory
from core import chats, db
from core.logger import get_logger
from web import auth

log = get_logger(__name__)

STATIC = config.BASE_DIR / "web" / "static"

app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)

_memories: dict[str, Memory] = {}       # chat id -> agent memory
_chat_lock = threading.Lock()           # one question at a time
_scan_lock = threading.Lock()           # one scan at a time


# -----------------------------------------------------------------------------
# Security middleware
# -----------------------------------------------------------------------------
@app.middleware("http")
async def guard(request: Request, call_next):
    if not auth.host_allowed(request.headers.get("host")):
        return JSONResponse({"error": "bad host"}, status_code=400)

    # Requests that change things must come from our own page
    if request.method in ("POST", "DELETE"):
        origin = request.headers.get("origin")
        if origin and (urlparse(origin).hostname or "") not in {"localhost", "127.0.0.1", "::1"}:
            return JSONResponse({"error": "bad origin"}, status_code=403)

    response = await call_next(request)
    response.headers["Cache-Control"] = "no-store"
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    return response


def _token(request: Request):
    return request.cookies.get(config.COOKIE_NAME)


def _logged_in(request: Request) -> bool:
    return auth.session_valid(_token(request))


def _client(request: Request) -> str:
    return request.client.host if request.client else "unknown"


def _unauthorized():
    return JSONResponse({"error": "login required"}, status_code=401)


def _memory_for(chat_id: str) -> Memory:
    """The agent's memory for a chat, rebuilt from saved messages if needed."""
    memory = _memories.get(chat_id)
    if memory is None:
        memory = Memory()
        for m in chats.get_messages(chat_id):
            if m["role"] == "user":
                memory.add_user(m["content"])
            else:
                memory.add_assistant({"role": "assistant", "content": m["content"]})
        _memories[chat_id] = memory
    return memory


# -----------------------------------------------------------------------------
# Pages
# -----------------------------------------------------------------------------
@app.get("/login")
def login_page():
    return FileResponse(STATIC / "login.html")


@app.get("/")
def index(request: Request):
    if not _logged_in(request):
        return RedirectResponse("/login")
    return FileResponse(STATIC / "index.html")


@app.get("/md.js")
def markdown_script(request: Request):
    if not _logged_in(request):
        return _unauthorized()
    return FileResponse(STATIC / "md.js", media_type="text/javascript")


# -----------------------------------------------------------------------------
# Login / logout
# -----------------------------------------------------------------------------
@app.post("/api/login")
async def login(request: Request):
    client = _client(request)

    wait = auth.locked_for(client)
    if wait:
        return JSONResponse({"error": f"Too many tries. Wait {wait} seconds."},
                            status_code=429)

    try:
        body = await request.json()
        password = str(body.get("password", ""))
    except Exception:
        return JSONResponse({"error": "bad request"}, status_code=400)

    if not auth.verify_password(password):
        auth.record_failure(client)
        return JSONResponse({"error": "Wrong password."}, status_code=401)

    auth.record_success(client)
    token = auth.create_session()
    log.info("Web login from %s", client)

    response = JSONResponse({"ok": True})
    response.set_cookie(
        config.COOKIE_NAME, token,
        max_age=config.SESSION_HOURS * 3600,
        httponly=True, samesite="strict", path="/",
    )
    return response


@app.post("/api/logout")
def logout(request: Request):
    auth.end_session(_token(request))
    response = JSONResponse({"ok": True})
    response.delete_cookie(config.COOKIE_NAME, path="/")
    return response


# -----------------------------------------------------------------------------
# Saved chats
# -----------------------------------------------------------------------------
@app.get("/api/chats")
def list_chats(request: Request):
    if not _logged_in(request):
        return _unauthorized()
    return {"chats": chats.list_chats()}


@app.get("/api/chats/{chat_id}")
def get_chat(chat_id: str, request: Request):
    if not _logged_in(request):
        return _unauthorized()
    if not chats.exists(chat_id):
        return JSONResponse({"error": "not found"}, status_code=404)
    return {"messages": chats.get_messages(chat_id)}


@app.delete("/api/chats/{chat_id}")
def delete_chat(chat_id: str, request: Request):
    if not _logged_in(request):
        return _unauthorized()
    chats.delete_chat(chat_id)
    _memories.pop(chat_id, None)
    return {"ok": True}


# -----------------------------------------------------------------------------
# Chat
# -----------------------------------------------------------------------------
@app.post("/api/chat")
async def chat(request: Request):
    if not _logged_in(request):
        return _unauthorized()

    try:
        body = await request.json()
        question = str(body.get("message", "")).strip()
        chat_id = body.get("chat_id")
    except Exception:
        return JSONResponse({"error": "bad request"}, status_code=400)

    if not question:
        return JSONResponse({"error": "empty question"}, status_code=400)
    if len(question) > config.MAX_QUESTION_CHARS:
        return JSONResponse({"error": "question too long"}, status_code=400)

    if not _chat_lock.acquire(blocking=False):
        return JSONResponse({"error": "Still answering another question. "
                             "Try again in a moment."}, status_code=409)

    try:
        # Unknown or missing id: start a new chat titled by the first question
        if not chats.exists(chat_id):
            chat_id = chats.create_chat(question)
        memory = _memory_for(chat_id)           # load history BEFORE saving this question
        chats.add_message(chat_id, "user", question)
    except Exception:
        _chat_lock.release()
        raise

    log.info("web question (%d chars)", len(question))   # length only, not the text

    def stream():
        answer = ""
        try:
            yield json.dumps({"type": "chat", "id": chat_id}) + "\n"
            for event in run_turn(memory, question):
                if event["type"] == "tool_call":
                    answer = ""                  # only the text after the last tool counts
                elif event["type"] == "text":
                    answer += event["text"]
                elif event["type"] == "done" and answer.strip():
                    chats.add_message(chat_id, "assistant", answer)   # save right away
                    answer = ""
                yield json.dumps(event, ensure_ascii=False, default=str) + "\n"
        except Exception as e:
            log.error("chat failed: %s", e, exc_info=True)
            yield json.dumps({"type": "error",
                              "text": "Something went wrong. Is Ollama running?"}) + "\n"
        finally:
            _chat_lock.release()

    return StreamingResponse(stream(), media_type="application/x-ndjson")


# -----------------------------------------------------------------------------
# Scanning
# -----------------------------------------------------------------------------
def _scan_in_background():
    from indexer.scan import scan_now
    try:
        scan_now()
    except Exception as e:
        log.error("scan failed: %s", e, exc_info=True)
    finally:
        _scan_lock.release()


@app.post("/api/scan")
def scan(request: Request):
    if not _logged_in(request):
        return _unauthorized()
    if not _scan_lock.acquire(blocking=False):
        return {"ok": True, "message": "A scan is already running."}
    threading.Thread(target=_scan_in_background, daemon=True).start()
    return {"ok": True, "message": "Scan started."}


@app.get("/api/status")
def status(request: Request):
    if not _logged_in(request):
        return _unauthorized()
    with db.connect(read_only=True) as conn:
        counts = db.status_counts(conn)
    waiting = sum(counts.get(s, 0) for s in ("pending", "extracted", "embedded"))
    return {
        "counts": counts,
        "total": sum(counts.values()),
        "waiting": waiting,
        "scanning": _scan_lock.locked(),
        "busy": _chat_lock.locked(),
    }


# -----------------------------------------------------------------------------
# Start the server
# -----------------------------------------------------------------------------
if __name__ == "__main__":
    import uvicorn

    if not auth.is_password_set():
        raise SystemExit("No password set yet. Run:  python -m web.auth set-password")

    db.init_db()
    chats.init()
    print(f"Open http://{config.HOST}:{config.PORT}")
    uvicorn.run(app, host=config.HOST, port=config.PORT, log_level="warning")
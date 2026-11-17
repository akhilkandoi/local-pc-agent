# =============================================================================
# web/auth.py
# -----------------------------------------------------------------------------
# The lock on the web UI. Your agent can read every file on this PC, so even
# on localhost it needs a password.
#
# What it does:
#   - Stores ONE password as a salted hash (scrypt, built into Python) in
#     data/auth.json. The password itself is never saved or logged.
#   - Hands out session tokens after a correct login (kept in memory, so
#     restarting the server logs everyone out).
#   - Slows down guessing: after MAX_LOGIN_FAILS wrong tries, that client is
#     locked out for a while, and the lockout grows if they keep trying.
#   - Checks the Host header, which blocks "DNS rebinding" (a malicious web
#     page tricking your browser into talking to this server).
#
# Used by web/server.py:
#   is_password_set(), verify_password(pw)
#   locked_for(client), record_failure(client), record_success(client)
#   create_session(), session_valid(token), end_session(token)
#   host_allowed(host_header)
#
# Set or change the password:   python -m web.auth set-password
# =============================================================================

import getpass
import hashlib
import hmac
import json
import os
import secrets
import sys
import time

import config
from core.logger import get_logger

log = get_logger(__name__)

MIN_PASSWORD_LENGTH = 8
ALLOWED_HOSTS = {"localhost", "127.0.0.1", "[::1]"}

# scrypt cost settings (memory-hard, so guessing is slow even for attackers)
_N, _R, _P = 2 ** 14, 8, 1

_sessions: dict[str, float] = {}     # token -> expiry time
_failures: dict[str, list] = {}      # client -> [fail count, locked until, lock rounds]


# -----------------------------------------------------------------------------
# Password storage
# -----------------------------------------------------------------------------
def _hash(password: str, salt: bytes) -> bytes:
    return hashlib.scrypt(password.encode("utf-8"), salt=salt,
                          n=_N, r=_R, p=_P, dklen=32)


def is_password_set() -> bool:
    return config.AUTH_PATH.exists()


def set_password(password: str):
    """Save a new password (as a salted hash), replacing any old one."""
    if len(password) < MIN_PASSWORD_LENGTH:
        raise ValueError(f"Password must be at least {MIN_PASSWORD_LENGTH} characters.")
    salt = os.urandom(16)
    data = {"salt": salt.hex(), "hash": _hash(password, salt).hex(),
            "n": _N, "r": _R, "p": _P}
    config.AUTH_PATH.write_text(json.dumps(data), encoding="utf-8")
    _sessions.clear()                # a new password logs everyone out
    log.info("Web password updated")


def verify_password(password: str) -> bool:
    """True if `password` matches the saved one."""
    if not is_password_set():
        return False
    data = json.loads(config.AUTH_PATH.read_text(encoding="utf-8"))
    salt = bytes.fromhex(data["salt"])
    expected = bytes.fromhex(data["hash"])
    # compare_digest takes the same time however many characters match
    return hmac.compare_digest(_hash(password or "", salt), expected)


# -----------------------------------------------------------------------------
# Guess limiting
# -----------------------------------------------------------------------------
def locked_for(client: str) -> int:
    """Seconds this client must still wait (0 = free to try)."""
    entry = _failures.get(client)
    if not entry:
        return 0
    return max(0, int(entry[1] - time.time()))


def record_failure(client: str):
    entry = _failures.setdefault(client, [0, 0.0, 0])
    entry[0] += 1
    log.warning("Failed web login from %s (%d)", client, entry[0])
    if entry[0] >= config.MAX_LOGIN_FAILS:
        entry[2] += 1                                    # each lockout is longer
        entry[1] = time.time() + config.LOGIN_LOCK_SECONDS * (2 ** (entry[2] - 1))
        entry[0] = 0


def record_success(client: str):
    _failures.pop(client, None)


# -----------------------------------------------------------------------------
# Sessions
# -----------------------------------------------------------------------------
def create_session() -> str:
    token = secrets.token_urlsafe(32)
    _sessions[token] = time.time() + config.SESSION_HOURS * 3600
    return token


def session_valid(token: str | None) -> bool:
    if not token:
        return False
    expiry = _sessions.get(token)
    if expiry is None:
        return False
    if expiry < time.time():
        _sessions.pop(token, None)
        return False
    return True


def end_session(token: str | None):
    _sessions.pop(token or "", None)


# -----------------------------------------------------------------------------
# Host check
# -----------------------------------------------------------------------------
def host_allowed(host_header: str | None) -> bool:
    """Accept only requests addressed to localhost (blocks DNS rebinding)."""
    if not host_header:
        return False
    host = host_header.rsplit(":", 1)[0] if not host_header.endswith("]") else host_header
    return host.lower() in ALLOWED_HOSTS


# -----------------------------------------------------------------------------
# Command line: python -m web.auth set-password
# -----------------------------------------------------------------------------
if __name__ == "__main__":
    if sys.argv[1:] != ["set-password"]:
        print("Usage: python -m web.auth set-password")
        sys.exit(1)

    first = getpass.getpass("New password: ")
    if first != getpass.getpass("Repeat it:   "):
        sys.exit("The two passwords did not match.")
    try:
        set_password(first)
    except ValueError as e:
        sys.exit(str(e))
    print("Password saved.")
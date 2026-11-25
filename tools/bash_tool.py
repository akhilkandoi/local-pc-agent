# =============================================================================
# tools/bash_tool.py
# -----------------------------------------------------------------------------
# Lets the agent run read-only shell commands (ls, cat, grep, find, wc ...).
#
#   run_bash(command) -> dict
#       {"ok": True,  "output": "...", "truncated": bool}
#       {"ok": False, "error": "..."}
#
# Safety, in layers:
#   1. ALLOWLIST: the first word must be in config.BASH_ALLOWED_COMMANDS.
#   2. NO OPERATORS: ; & | > < ` $( ) newlines are rejected, so one command
#      cannot become several, and nothing can be written or chained.
#   3. DOCKER SANDBOX (config.USE_DOCKER_SANDBOX): the command runs inside a
#      throwaway container with --network none, drives mounted READ-ONLY,
#      a read-only filesystem, limited memory/CPU, and deleted afterwards.
#   4. TIMEOUT and OUTPUT CAP (config.BASH_TIMEOUT_SEC / BASH_MAX_OUTPUT_CHARS).
#
# Paths: inside the container, drive D: appears as /mnt/d and C: as /mnt/c.
# Windows paths in a command (D:\code\x) are converted automatically.
#
# Logs the command only, never its output.
#
# Test: python -m tools.bash_tool
# =============================================================================

import os
import re
import shlex
import subprocess
import time

import config
from core.logger import get_logger

log = get_logger(__name__)

_BAD_CHARS = re.compile(r"[;&|<>`$\n\r(){}]")
_DRIVE_PATH = re.compile(r"([A-Za-z]):[\\/]")
# find options that can run programs or delete files
_BAD_FIND_ARGS = {"-exec", "-execdir", "-delete", "-ok", "-okdir", "-fprint"}


def _mounts() -> list[str]:
    """Docker -v arguments: each drive we index, mounted read-only."""
    letters = {r.drive[:1].upper() for r in config.get_index_roots() if r.drive}
    args = []
    for letter in sorted(letters):
        args += ["-v", f"{letter}:\\:/mnt/{letter.lower()}:ro"]
    return args


def _to_container_path(command: str) -> str:
    """D:\\code\\x -> /mnt/d/code/x, so the model can use either style."""
    def fix(match):
        return f"/mnt/{match.group(1).lower()}/"
    converted = _DRIVE_PATH.sub(fix, command)
    return converted.replace("\\", "/")


def _check(command: str) -> str | None:
    """Return an error message if the command is not allowed, else None."""
    command = command.strip()
    if not command:
        return "Empty command."
    if _BAD_CHARS.search(command):
        return ("Pipes, redirects, chaining and substitution are not allowed. "
                "Run one simple command.")
    try:
        parts = shlex.split(command)
    except ValueError as e:
        return f"Could not parse the command: {e}"
    if not parts:
        return "Empty command."
    if parts[0] not in config.BASH_ALLOWED_COMMANDS:
        allowed = ", ".join(sorted(config.BASH_ALLOWED_COMMANDS))
        return f"'{parts[0]}' is not allowed. Allowed commands: {allowed}."
    if parts[0] == "find" and _BAD_FIND_ARGS & set(parts):
        return "That find option is not allowed (no -exec, -delete)."
    return None



def docker_ready() -> bool:
    """True if the Docker engine answers."""
    try:
        r = subprocess.run(["docker", "info"], capture_output=True, timeout=10,
                           creationflags=0x08000000 if os.name == "nt" else 0)
        return r.returncode == 0
    except Exception:
        return False

def _find_docker_desktop() -> str | None:
    """Look for Docker Desktop in the usual places. Env var overrides all."""
    candidates = [
        os.environ.get("DOCKER_DESKTOP_EXE"),
        os.path.join(os.environ.get("APPDATA", ""), "Microsoft", "Windows",
                     "Start Menu", "Docker Desktop.lnk"),
        os.path.join(os.environ.get("ProgramData", ""), "Microsoft", "Windows",
                     "Start Menu", "Programs", "Docker Desktop.lnk"),
        os.path.join(os.environ.get("ProgramFiles", ""), "Docker", "Docker",
                     "Docker Desktop.exe"),
    ]
    return next((p for p in candidates if p and os.path.exists(p)), None)


def ensure_docker(wait_seconds: int = 90) -> bool:
    """Start Docker Desktop if it is not running. Returns True when ready."""
    if not config.USE_DOCKER_SANDBOX or docker_ready():
        return True

    exe = _find_docker_desktop()
    if not exe:
        log.warning("Docker Desktop not found. Start it manually, "
                    "or set the DOCKER_DESKTOP_EXE environment variable.")
        return False

    log.info("Starting Docker Desktop...")
    os.startfile(exe)     # opens the shortcut or .exe like a double-click
    deadline = time.time() + wait_seconds
    while time.time() < deadline:
        if docker_ready():
            log.info("Docker is ready")
            return True
        time.sleep(3)
    log.warning("Docker did not start within %d s", wait_seconds)
    return False

def run_bash(command: str) -> dict:
    """Run one allowed read-only command and return its output."""
    problem = _check(command or "")
    if problem:
        log.info("bash_tool rejected: %s", problem)
        return {"ok": False, "error": problem}

    command = command.strip()
    log.info("bash_tool | %s", command[:200])

    if not config.USE_DOCKER_SANDBOX:
        return {"ok": False, "error": "Docker sandbox is off. Set "
                "USE_DOCKER_SANDBOX = True (allowlist mode on Windows is not "
                "supported for these Linux commands)."}

    if not ensure_docker():
        return {"ok": False, "error": "Docker could not be started. "
                "Open Docker Desktop manually and try again."}

    docker_cmd = [
        "docker", "run", "--rm",
        "--network", "none",                  # no internet
        "--read-only",                        # container filesystem is read-only
        "--memory", config.SANDBOX_MEMORY,
        "--cpus", config.SANDBOX_CPUS,
        "--pids-limit", "64",
        "--cap-drop", "ALL",                  # no special Linux privileges
        "--security-opt", "no-new-privileges",
        *_mounts(),
        config.SANDBOX_IMAGE,
        "sh", "-c", _to_container_path(command),
    ]

    try:
        proc = subprocess.run(
            docker_cmd, capture_output=True, text=True, errors="replace",
            timeout=config.BASH_TIMEOUT_SEC, creationflags=0x08000000 if os.name == "nt" else 0,
        )
    except subprocess.TimeoutExpired:
        return {"ok": False, "error": f"Timed out after {config.BASH_TIMEOUT_SEC} s. "
                "The search was too broad. Try a smaller folder, or use the SQL "
                "tool to find files by name instead."}
    except FileNotFoundError:
        return {"ok": False, "error": "Docker is not installed or not on PATH."}

    output = (proc.stdout + proc.stderr).strip()
    if proc.returncode != 0 and not output:
        output = f"(command failed with exit code {proc.returncode})"

    limit = config.BASH_MAX_OUTPUT_CHARS
    truncated = len(output) > limit
    return {"ok": True, "output": output[:limit], "truncated": truncated}


# -----------------------------------------------------------------------------
# Self-test: `python -m tools.bash_tool`
# -----------------------------------------------------------------------------
if __name__ == "__main__":
    for cmd in [
        r"ls D:\code\ai-engineer\pc-agent",
        r"wc -l D:\code\ai-engineer\pc-agent\config.py",
        r"grep -rn SCAN_MODE D:\code\ai-engineer\pc-agent\config.py",
        r"find D:\code\ai-engineer\pc-agent\indexer -name '*.py'",
        "rm -rf /",                    # not allowed
        "ls | cat",                    # operators rejected
        "find . -delete",              # bad find option
        r"cat D:\code\ai-engineer\pc-agent\config.py > x.txt",   # redirect rejected
    ]:
        print("\n>", cmd)
        print(run_bash(cmd))
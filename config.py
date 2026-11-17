# =============================================================================
# config.py
# -----------------------------------------------------------------------------
# Central settings for the local PC agent. Every other file imports from here.
#
# AUTOMATIC behavior (no editing needed):
#   - Detects all fixed drives (C:, D:, ...)
#   - Non-system drives are scanned fully
#   - The system drive (C:) is scanned only in personal folders
#     (Documents, Pictures, Desktop, ...) to skip Windows/program junk
#
# Optional edits: ONLY_DRIVES / SKIP_DRIVES, model names, USE_DOCKER_SANDBOX.
# Run `python config.py` to preview what will be scanned.
# =============================================================================

import os
import ctypes
from pathlib import Path

# -----------------------------------------------------------------------------
# Paths for generated data
# -----------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent      # folder containing config.py
DATA_DIR = BASE_DIR / "data"                    # databases live here
LOG_DIR = BASE_DIR / "logs"                     # log files live here
DB_PATH = DATA_DIR / "files.db"                 # SQLite: metadata + pipeline state
CHROMA_PATH = DATA_DIR / "chroma"               # Chroma: chunks + embeddings

DATA_DIR.mkdir(exist_ok=True)
LOG_DIR.mkdir(exist_ok=True)

# -----------------------------------------------------------------------------
# Drive selection (leave empty for fully automatic behavior)
# -----------------------------------------------------------------------------
ONLY_DRIVES = set()      # if not empty, scan only these letters, e.g. {"D"}
SKIP_DRIVES = set()      # never scan these letters, e.g. {"E"}

# Personal folders scanned on the system drive (only existing ones are used)
PERSONAL_FOLDER_NAMES = [
    "Documents", "Pictures", "Desktop", "Downloads", "Videos", "Music",
]

# -----------------------------------------------------------------------------
# Exclusions (apply everywhere, compared case-insensitively)
# -----------------------------------------------------------------------------
EXCLUDE_DIRS = {
    "node_modules", ".git", "__pycache__", "venv", ".venv", "env",
    ".idea", ".vscode", "$recycle.bin", "system volume information",
    "appdata", ".cache", "dist", "build", "windows", "program files",
    "program files (x86)", "programdata", "$windows.~bt", "recovery",
    "steamapps", ".next", ".nuxt", ".turbo", ".gradle", ".pytest_cache", ".mypy_cache",
    ".ruff_cache", "coverage", "site-packages", ".dart_tool", "target", "eval"
}
# File types with no useful content for search (binaries, temp files)
EXCLUDE_EXTENSIONS = {
    ".tmp", ".log", ".pyc", ".dll", ".exe", ".sys", ".iso", ".msi",
    ".kdbx",   # encrypted password database: unreadable binary
}
MAX_FILE_SIZE_MB = 200   # skip files larger than this

# -----------------------------------------------------------------------------
# Which file types get text extracted (everything else = metadata only)
# -----------------------------------------------------------------------------
TEXT_EXTENSIONS = {
    ".txt", ".md", ".py", ".js", ".ts", ".java", ".c", ".cpp", ".h", ".cs",
    ".go", ".rs", ".html", ".css", ".json", ".yaml", ".yml", ".toml",
    ".ini", ".sql", ".sh", ".bat", ".csv", ".map", ".sst", ".pack", ".lock", ".min.js",
}
DOC_EXTENSIONS = {".pdf", ".docx", ".xlsx"}
IMAGE_EXTENSIONS = {".png", ".bmp", ".tiff"}  # OCR candidates

# Data-like files (tables, dumps) are huge but repetitive: headers and the
# first rows explain them, so we only read a small part
DATA_EXTENSIONS = {".csv", ".json"}
MAX_EXTRACT_CHARS = 200_000   # most characters read from any one file
MAX_DATA_CHARS = 20_000       # most characters read from .csv / .json files
MAX_XLSX_ROWS = 200           # rows read per Excel sheet


# -----------------------------------------------------------------------------
# Chunking and summarizing (map-reduce)
# -----------------------------------------------------------------------------
CHUNK_SIZE = 800            # characters per chunk
CHUNK_OVERLAP = 100         # characters shared between neighbor chunks
MAX_SUMMARY_CHUNKS = 4      # summarize only this many chunks per file (sampled)
MIN_CHARS_FOR_SUMMARY = 600 # smaller files: content itself is the summary
SUMMARY_MAX_TOKENS = 120    # longest summary the model may write

# -----------------------------------------------------------------------------
# Models (served by Ollama, fully local)
# -----------------------------------------------------------------------------
OLLAMA_URL = "http://localhost:11434"
CHAT_MODEL = "qwen3.5:4b"          # fits 6GB VRAM; test qwen3:4b later
EMBED_MODEL = "nomic-embed-text"
CHAT_CONTEXT = 6144                # context window we request from the model
EMBED_ON_CPU = False               # set True if GPU is too busy while chatting
JUDGE_MODEL = "qwen3:8b"
# -----------------------------------------------------------------------------
# Tool limits (protect the small context window)
# -----------------------------------------------------------------------------
SQL_MAX_ROWS = 50           # max rows the SQL tool returns
CHROMA_TOP_K = 10            # chunks returned per semantic search
CHUNK_PREVIEW_CHARS = 250   # chars of each chunk shown to the LLM
READ_FILE_MAX_CHARS = 4000  # max chars read_file returns
BASH_TIMEOUT_SEC = 10
BASH_MAX_OUTPUT_CHARS = 4000
MAX_TOOL_ROUNDS = 5         # agent can call tools at most this many times
HISTORY_MAX_TURNS = 6       # chat turns kept in memory

# -----------------------------------------------------------------------------
# Sandbox for bash_tool
# -----------------------------------------------------------------------------
USE_DOCKER_SANDBOX = True   # False = allowlist-only mode, no Docker needed
SANDBOX_IMAGE = "pc-agent-sandbox"
BASH_ALLOWED_COMMANDS = {
    "ls", "cat", "head", "tail", "grep", "find", "wc", "file", "stat", "du", "tree",
}

# -----------------------------------------------------------------------------
# When should indexing run?
#   "plugged": watcher runs, but heavy work (LLM, embeddings) only on AC power
#   "auto":    always runs
#   "manual":  no watcher; run scan.bat yourself
# -----------------------------------------------------------------------------
SCAN_MODE = "plugged"
MIN_BATTERY_PERCENT = 30   # manual scan on battery refuses below this
NOTIFY = True              # Windows pop-up messages

# -----------------------------------------------------------------------------
# Logging of tool use (kept off by default so file contents stay out of logs)
# -----------------------------------------------------------------------------
LOG_TOOL_RESULTS = False   # True = also log what tools returned (debugging only)
SQL_TIMEOUT_SEC = 5        # a query running longer than this is cancelled


# Drives shared with the sandbox (read-only). Auto-detected from the index roots.
SANDBOX_MEMORY = "256m"
SANDBOX_CPUS = "1"


# -----------------------------------------------------------------------------
# Web server
# -----------------------------------------------------------------------------
HOST = "127.0.0.1"   # localhost only: not reachable from other devices
PORT = 8000


# -----------------------------------------------------------------------------
# Web login
# -----------------------------------------------------------------------------
AUTH_PATH = DATA_DIR / "auth.json"   # stores the salted password hash (not the password)
SESSION_HOURS = 12                   # stay logged in this long
MAX_LOGIN_FAILS = 5                  # wrong passwords allowed before a lockout
LOGIN_LOCK_SECONDS = 60              # lockout length (doubles on repeat offenses)
COOKIE_NAME = "pcagent_session"


# Largest question the web UI accepts (characters)
MAX_QUESTION_CHARS = 2000   


CHAT_DB_PATH = DATA_DIR / "chats.db"   # saved conversations
# -----------------------------------------------------------------------------
# Automatic drive / folder detection
# -----------------------------------------------------------------------------
def get_fixed_drives():
    """Return fixed (internal) drive roots like [Path('C:/'), Path('D:/')].

    Skips USB sticks, CD drives, and network drives on Windows.
    On Linux/Mac there are no drive letters, so the home folder is returned.
    """
    if os.name != "nt":
        return [Path.home()]

    drives = []
    for letter in "ABCDEFGHIJKLMNOPQRSTUVWXYZ":
        root = f"{letter}:\\"
        if not os.path.exists(root):
            continue                                   # letter not in use
        if ctypes.windll.kernel32.GetDriveTypeW(root) != 3:
            continue                                   # 3 = fixed disk only
        if ONLY_DRIVES and letter not in ONLY_DRIVES:
            continue
        if letter in SKIP_DRIVES:
            continue
        drives.append(Path(root))
    return drives

def get_personal_folders():
    """Return your real personal folders, as Windows records them.

    Reads the 'User Shell Folders' registry entries, so localized names
    (like 'Dokumen') and OneDrive-redirected folders are found automatically.
    """
    home = Path.home()
    if os.name != "nt":
        return [home / n for n in PERSONAL_FOLDER_NAMES if (home / n).exists()]

    import winreg
    # Registry names for Documents, Pictures, Desktop, Downloads, Videos, Music
    value_names = ["Personal", "My Pictures", "Desktop",
                   "{374DE290-123F-4565-9164-39C4925E467B}",   # Downloads
                   "My Video", "My Music"]
    found = []
    key_path = r"Software\Microsoft\Windows\CurrentVersion\Explorer\User Shell Folders"
    with winreg.OpenKey(winreg.HKEY_CURRENT_USER, key_path) as key:
        for name in value_names:
            try:
                raw, _ = winreg.QueryValueEx(key, name)
            except FileNotFoundError:
                continue
            folder = Path(os.path.expandvars(raw))     # turns %USERPROFILE% into a real path
            if folder.exists() and folder not in found:
                found.append(folder)
    return found

def get_index_roots():
    """Return the folders the crawler should walk.

    System drive (C:) -> only personal folders. Other drives -> whole drive.
    """
    if os.name != "nt":
        return get_personal_folders()

    system_drive = os.environ.get("SystemDrive", "C:").upper()
    roots = []
    for drive in get_fixed_drives():
        if drive.drive.upper() == system_drive:
            for folder in get_personal_folders():
                if folder.drive.upper() == system_drive:
                    roots.append(folder)
        else:
            roots.append(drive)
    return roots


# -----------------------------------------------------------------------------
# Self-test: `python config.py` prints what would be scanned
# -----------------------------------------------------------------------------
if __name__ == "__main__":
    print("Folders that will be scanned:")
    for r in get_index_roots():
        print("  ", r)
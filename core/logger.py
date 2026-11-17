# =============================================================================
# core/logger.py
# -----------------------------------------------------------------------------
# Logging for the whole project (checklist item #10).
#
# Usage in any file:
#     from core.logger import get_logger
#     log = get_logger(__name__)
#     log.info("crawled %d files", n)
#     log.error("failed to read %s", path, exc_info=True)
#
# Log line layout (in logs/agent.log):
#     date time | LEVEL | message
# The message carries the path of the file being processed, because during a
# long run the useful question is "which file was it on?".
#
# Writes to two places:
#   - Console: INFO and above, short format
#   - logs/agent.log: DEBUG and above, rotates at 2 MB (keeps 3 old)
# =============================================================================

import logging
import sys
from logging.handlers import RotatingFileHandler

import config

# Log line layouts.
# To also see which code file and line wrote a message (handy when debugging
# our own code), use:
#   "%(asctime)s | %(levelname)-7s | %(filename)s:%(lineno)d | %(message)s"
FILE_FORMAT = "%(asctime)s | %(levelname)-7s | %(message)s"
CONSOLE_FORMAT = "%(levelname)-7s | %(message)s"
DATE_FORMAT = "%Y-%m-%d %H:%M:%S"     # no milliseconds

_configured = False  # makes sure we set up handlers only once


def _setup_root_logger():
    """Attach the console and file handlers to the root logger (runs once)."""
    global _configured
    if _configured:
        return

    root = logging.getLogger()
    root.setLevel(logging.DEBUG)  # handlers below decide what actually shows

    # Console handler: only INFO and above, to keep the terminal readable
    console = logging.StreamHandler(sys.stdout)
    console.setLevel(logging.INFO)
    console.setFormatter(logging.Formatter(CONSOLE_FORMAT))
    root.addHandler(console)

    # File handler: everything, rotating so the log never grows forever.
    # encoding="utf-8" matters on Windows: file names can contain any characters.
    file_handler = RotatingFileHandler(
        config.LOG_DIR / "agent.log",
        maxBytes=2 * 1024 * 1024,   # 2 MB per file
        backupCount=3,              # keep agent.log.1 .. agent.log.3
        encoding="utf-8",
    )
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(logging.Formatter(FILE_FORMAT, datefmt=DATE_FORMAT))
    root.addHandler(file_handler)

    # Quiet down noisy third-party libraries so our logs stay readable
    for noisy in ("httpx", "httpcore", "chromadb", "urllib3", "watchdog"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    _configured = True


def get_logger(name: str) -> logging.Logger:
    """Return a logger for the given module name (pass __name__)."""
    _setup_root_logger()
    return logging.getLogger(name)


# -----------------------------------------------------------------------------
# Self-test: `python -m core.logger` writes one line at each level
# -----------------------------------------------------------------------------
if __name__ == "__main__":
    log = get_logger("logger-test")
    log.debug("debug line (file only)")
    log.info("info line (console and file)")
    log.warning("warning line")
    print("Check logs/agent.log")
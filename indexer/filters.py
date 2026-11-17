# =============================================================================
# indexer/filters.py
# -----------------------------------------------------------------------------
# Decides what the crawler should NOT look at. Purely about noise and
# speed, not privacy: this is your own PC and your own agent, so secrets,
# passwords, and keys inside files are indexed like anything else.
#
# What gets skipped:
#   - junk folders (node_modules, .git, Windows, ...) from config.EXCLUDE_DIRS
#   - this project's own data/ and logs/ folders (we must not index our own
#     database, it lives on D: which is scanned fully)
#   - useless file types (.dll, .exe, ...) from config.EXCLUDE_EXTENSIONS
#   - files bigger than config.MAX_FILE_SIZE_MB
#
# Used by crawler.py. No extra packages needed.
# Run `python -m indexer.filters` to self-test.
# =============================================================================

import os

import config

# This project's own folders. normcase makes the comparison ignore
# upper/lower case on Windows.
_OWN_DIRS = {
    os.path.normcase(str(config.DATA_DIR)),
    os.path.normcase(str(config.LOG_DIR)),
}


def skip_dir(dir_path: str) -> bool:
    """Return True if the crawler should not enter this folder.

    `dir_path` is the full path of the folder, as a string.
    """
    # Folder's own name against the exclude list (case-insensitive)
    name = os.path.basename(dir_path).lower()
    if name in config.EXCLUDE_DIRS:
        return True

    # Our own data/ and logs/ folders
    if os.path.normcase(dir_path) in _OWN_DIRS:
        return True

    return False


def skip_file(name: str, size_bytes: int) -> str | None:
    """Decide whether to skip a file. Returns the REASON, or None to keep it.

    Returning a reason (instead of just True/False) lets the crawler count
    and log why files were skipped.
    """
    ext = os.path.splitext(name.lower())[1]   # ".pdf", ".dll", ""...

    if ext in config.EXCLUDE_EXTENSIONS:
        return "useless extension"

    # Very large files are slow and rarely useful to index
    if size_bytes > config.MAX_FILE_SIZE_MB * 1024 * 1024:
        return "too large"

    return None


# -----------------------------------------------------------------------------
# Self-test: `python -m indexer.filters`
# -----------------------------------------------------------------------------
if __name__ == "__main__":
    print("report.pdf        ->", skip_file("report.pdf", 100))
    print("setup.exe         ->", skip_file("setup.exe", 100))
    print("huge.pdf (500 MB) ->", skip_file("huge.pdf", 500 * 1024 * 1024))
    print("node_modules      ->", skip_dir("D:\\code\\app\\node_modules"))
    print("data folder       ->", skip_dir(str(config.DATA_DIR)))
    print("my project folder ->", skip_dir("D:\\code\\my-project"))
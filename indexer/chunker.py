# =============================================================================
# indexer/chunker.py
# -----------------------------------------------------------------------------
# Cuts a file's text into pieces ("chunks") for Chroma, and fingerprints each
# piece so we can tell later which pieces changed.
#
#   make_chunks(text, ext) -> list of Chunk
#
# Two strategies:
#   CODE (.py .js .ts .java ...): split at function/class boundaries, so a
#       function is not cut in half. Very long functions are cut by lines.
#   PROSE (everything else): split at paragraph/line/sentence breaks, with
#       a small overlap so a sentence at the edge is not lost.
#
# Every chunk starts with a header like "[file: tax.pdf]" is NOT added here;
# the pipeline adds file info as metadata. Chunks hold only the content.
#
# Test:  python -m indexer.chunker "D:\path\to\file.py"
# =============================================================================

import hashlib
import re
from dataclasses import dataclass

import config

# File types treated as code
CODE_EXTENSIONS = {
    ".py", ".js", ".ts", ".java", ".c", ".cpp", ".h", ".cs", ".go", ".rs",
    ".sh", ".bat", ".sql",
}

# -----------------------------------------------------------------------------
# The one function other files call
# -----------------------------------------------------------------------------
# Pieces shorter than this get merged into the previous piece
# (stops lone divider lines and stray fragments becoming their own chunks)
MIN_CHUNK_CHARS = 150


# A line matching this starts a new top-level block (function, class...).
# Only lines with NO indentation count, so methods stay inside their class.
_BOUNDARY = re.compile(
    r"^(?:"
    r"def |async def |class |@"                              # python
    r"|function |async function |export |const \w+ = \(|"    # js / ts
    r"public |private |protected |static |fn |func |impl |"  # java/go/rust/c#
    r"struct |interface |enum |type |namespace "
    r")"
)


@dataclass
class Chunk:
    index: int       # position in the file: 0, 1, 2...
    text: str        # the content
    hash: str        # fingerprint of the content


def _hash(text: str) -> str:
    """Short fingerprint of a piece of text (same text -> same hash)."""
    return hashlib.sha1(text.encode("utf-8", errors="ignore")).hexdigest()


# -----------------------------------------------------------------------------
# Prose splitting
# -----------------------------------------------------------------------------
def _split_prose(text: str, size: int, overlap: int) -> list[str]:
    """Cut text into ~`size` character pieces, preferring natural breaks."""
    pieces = []
    start = 0
    n = len(text)

    while start < n:
        end = min(start + size, n)

        if end < n:
            # Look for the best break in the last 30% of the window:
            # paragraph break, then line break, then sentence end, then space
            window_start = start + int(size * 0.7)
            for sep in ("\n\n", "\n", ". ", " "):
                cut = text.rfind(sep, window_start, end)
                if cut != -1:
                    end = cut + len(sep)
                    break

        piece = text[start:end].strip()
        if piece:
            pieces.append(piece)

        if end >= n:
            break
        # Step forward, but keep `overlap` characters from the previous piece.
        # max(...) guarantees we always move forward (no infinite loop).
        start = max(end - overlap, start + 1)

    return pieces


# -----------------------------------------------------------------------------
# Code splitting
# -----------------------------------------------------------------------------
def _split_code(text: str, size: int) -> list[str]:
    """Split code at top-level boundaries, then pack blocks up to `size`."""
    lines = text.splitlines(keepends=True)

    # 1) Cut into blocks: a new block starts at each unindented boundary line
    blocks = []
    current = []
    for line in lines:
        if _BOUNDARY.match(line) and current:
            # Decorators (@) belong to the function below them, so if the
            # previous line was a decorator, do not cut between them
            if not current[-1].lstrip().startswith("@"):
                blocks.append("".join(current))
                current = []
        current.append(line)
    if current:
        blocks.append("".join(current))

    # 2) Pack small blocks together; cut oversized blocks by lines
    pieces = []
    buffer = ""
    for block in blocks:
        if len(block) > size * 1.5:
            # Flush what we have, then cut this long block by lines
            if buffer.strip():
                pieces.append(buffer.strip())
                buffer = ""
            pieces.extend(_split_long_block(block, size))
        elif len(buffer) + len(block) > size and buffer:
            pieces.append(buffer.strip())
            buffer = block
        else:
            buffer += block
    if buffer.strip():
        pieces.append(buffer.strip())

    return pieces


def _split_long_block(block: str, size: int) -> list[str]:
    """Cut one very long function by whole lines (never mid-line)."""
    pieces = []
    current = ""
    for line in block.splitlines(keepends=True):
        if len(current) + len(line) > size and current:
            pieces.append(current.strip())
            current = ""
        current += line
    if current.strip():
        pieces.append(current.strip())
    return pieces





def make_chunks(text: str, ext: str) -> list[Chunk]:
    """Cut `text` into chunks. `ext` (like ".py") picks code vs prose mode."""
    if not text.strip():
        return []

    if ext in CODE_EXTENSIONS:
        pieces = _split_code(text, config.CHUNK_SIZE)
    else:
        pieces = _split_prose(text, config.CHUNK_SIZE, config.CHUNK_OVERLAP)

    # Merge tiny pieces into the one before them. A tiny first piece stays
    # as it is (there is nothing before it to merge into).
    merged = []
    for piece in pieces:
        if merged and len(piece) < MIN_CHUNK_CHARS:
            merged[-1] += "\n" + piece
        else:
            merged.append(piece)

    return [Chunk(index=i, text=p, hash=_hash(p)) for i, p in enumerate(merged)]

# -----------------------------------------------------------------------------
# Self-test: `python -m indexer.chunker "path\to\file"`
# -----------------------------------------------------------------------------
if __name__ == "__main__":
    import os
    import sys
    from indexer.extractors import extract

    if len(sys.argv) < 2:
        print('Usage: python -m indexer.chunker "path\\to\\file"')
        sys.exit(1)

    path = sys.argv[1]
    ext = os.path.splitext(path)[1].lower()
    chunks = make_chunks(extract(path, ext), ext)

    print(f"{len(chunks)} chunks")
    for c in chunks[:3]:
        print(f"\n--- chunk {c.index} ({len(c.text)} chars, hash {c.hash[:8]}) ---")
        print(c.text[:300])
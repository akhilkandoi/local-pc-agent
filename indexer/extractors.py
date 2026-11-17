# =============================================================================
# indexer/extractors.py
# -----------------------------------------------------------------------------
# Turns a file into plain text, so it can be cut into chunks later.
#
#   extract(path, ext) -> str
#
# What the returned text means:
#   "some text"  -> readable content, ready for chunking
#   ""           -> nothing readable (binary file, minified code, scanned PDF
#                   with no text layer). The pipeline marks it metadata_only
#                   (scanned PDFs may get OCR later).
#
# If something goes wrong (corrupt file, locked file), it raises an error.
# The pipeline catches it and sets the file's status to `failed`.
#
# Safety caps (from config.py) stop huge files from creating thousands of
# useless chunks:
#   - any file: at most MAX_EXTRACT_CHARS characters
#   - .csv/.json: at most MAX_DATA_CHARS (headers + first rows say it all)
#
# Test on one file:  python -m indexer.extractors "D:\path\to\file.pdf"
# =============================================================================

import os
import sys

import config
from core.logger import get_logger

log = get_logger(__name__)

# If the average line is longer than this, the file is probably minified code
# (one giant line) and not worth reading. Not applied to data files (.csv, .json).
MINIFIED_AVG_LINE_CHARS = 500


# -----------------------------------------------------------------------------
# Plain text and code
# -----------------------------------------------------------------------------
def _read_text_file(path: str, limit: int, ext: str = "") -> str:
    """Read up to `limit` characters from a text or code file."""
    # Look at the first bytes to work out what kind of file this is
    with open(path, "rb") as f:
        head = f.read(2048)

    # UTF-16 files (common for CSVs saved by Excel) start with a BOM marker
    # and contain null bytes on purpose, so check for that BEFORE the
    # "null byte = binary file" test.
    if head.startswith((b"\xff\xfe", b"\xfe\xff")):
        encodings = ("utf-16",)
    elif b"\x00" in head:
        return ""                      # real binary file
    else:
        # utf-8 first; latin-1 can decode any byte, so reading never crashes
        encodings = ("utf-8-sig", "latin-1")

    text = ""
    for encoding in encodings:
        try:
            with open(path, "r", encoding=encoding) as f:
                text = f.read(limit)
            break
        except UnicodeDecodeError:
            continue
    else:
        return ""   # no encoding worked

    # Minified code check (one giant line). Skipped for data files like CSV,
    # whose rows can legitimately be long.
    if ext not in config.DATA_EXTENSIONS:
        line_count = text.count("\n") + 1
        if len(text) > 2000 and len(text) / line_count > MINIFIED_AVG_LINE_CHARS:
            return ""

    return text


# -----------------------------------------------------------------------------
# PDF
# -----------------------------------------------------------------------------
def _read_pdf(path: str, limit: int) -> str:
    """Read text page by page until we have `limit` characters."""
    import pymupdf as fitz  # newer name; "fitz" is deprecated

    parts = []
    total = 0
    with fitz.open(path) as doc:
        for page in doc:
            page_text = page.get_text().strip()
            if page_text:
                parts.append(page_text)
                total += len(page_text)
            if total >= limit:
                break   # enough text: stop reading more pages

    text = "\n\n".join(parts)
    # A scanned PDF has no text layer, so this stays empty -> returns ""
    return text[:limit]


# -----------------------------------------------------------------------------
# Word (.docx)
# -----------------------------------------------------------------------------
def _read_docx(path: str, limit: int) -> str:
    """Read paragraphs, then table cells, from a Word document."""
    import docx  # python-docx

    document = docx.Document(path)
    parts = [p.text for p in document.paragraphs if p.text.strip()]

    # Tables are separate from paragraphs in Word files
    for table in document.tables:
        for row in table.rows:
            cells = [c.text.strip() for c in row.cells if c.text.strip()]
            if cells:
                parts.append(" | ".join(cells))

    return "\n".join(parts)[:limit]


# -----------------------------------------------------------------------------
# Excel (.xlsx)
# -----------------------------------------------------------------------------
def _read_xlsx(path: str, limit: int) -> str:
    """Read the first rows of every sheet, as 'cell | cell | cell' lines."""
    import openpyxl

    # read_only streams rows instead of loading the whole file into RAM.
    # data_only gives the calculated values instead of the formulas.
    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    parts = []
    try:
        for sheet in wb.worksheets:
            parts.append(f"## Sheet: {sheet.title}")
            for i, row in enumerate(sheet.iter_rows(values_only=True)):
                if i >= config.MAX_XLSX_ROWS:
                    break
                cells = [str(c) for c in row if c is not None]
                if cells:
                    parts.append(" | ".join(cells))
            if sum(len(p) for p in parts) >= limit:
                break
    finally:
        wb.close()

    return "\n".join(parts)[:limit]


# -----------------------------------------------------------------------------
# The one function other files call
# -----------------------------------------------------------------------------
def extract(path: str, ext: str) -> str:
    """Return the text of a file ("" if it has no readable text).

    `ext` is the lowercase extension, e.g. ".pdf" (the database stores it).
    Images are not handled here: they go to ocr.py.
    """
    # Data files get a smaller cap than everything else
    limit = (config.MAX_DATA_CHARS if ext in config.DATA_EXTENSIONS
             else config.MAX_EXTRACT_CHARS)

    if ext == ".pdf":
        text = _read_pdf(path, limit)
    elif ext == ".docx":
        text = _read_docx(path, limit)
    elif ext == ".xlsx":
        text = _read_xlsx(path, limit)
    elif ext in config.TEXT_EXTENSIONS:
        text = _read_text_file(path, limit, ext)
    else:
        return ""   # type we don't read

    # Treat whitespace-only results as empty
    return text if text.strip() else ""


# -----------------------------------------------------------------------------
# Self-test: `python -m indexer.extractors "path\to\file"`
# -----------------------------------------------------------------------------
if __name__ == "__main__":
    if len(sys.argv) < 2:
        print('Usage: python -m indexer.extractors "path\\to\\file"')
        sys.exit(1)

    file_path = sys.argv[1]
    file_ext = os.path.splitext(file_path)[1].lower()
    result = extract(file_path, file_ext)

    print(f"Type: {file_ext}   Characters read: {len(result)}")
    print("-" * 60)
    print(result[:800] or "(no readable text)")
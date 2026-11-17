# =============================================================================
# indexer/summarizer.py
# -----------------------------------------------------------------------------
# Writes the short "what is this file" summary using map-reduce:
#
#   MAP     summarize a few chunks of the file, one sentence each
#   REDUCE  combine those sentences into a 1-2 sentence summary of the file
#
# Keeps the work small, because generating text on a 6 GB GPU is slow:
#   - only MAX_SUMMARY_CHUNKS chunks per file are summarized, evenly spread
#     from start to end (config.MAX_SUMMARY_CHUNKS)
#   - tiny files skip the model: their own text is the summary
#   - chunks whose text did not change reuse their old summary (`known`)
#
# Thinking mode is turned OFF: it makes the model write a long hidden
# reasoning block first, which wastes time for a one-sentence summary.
#
# Main function (used by pipeline.py):
#   summarize_file(name, ext, chunks, known=None) -> (file_summary, chunk_summaries)
#       known:           {chunk_hash: old_summary} from the database
#       chunk_summaries: {chunk_hash: summary} for the chunks we summarized
#
# Test: python -m indexer.summarizer "D:\path\to\file.pdf"
# =============================================================================

import re

import ollama

import config
from core.logger import get_logger

log = get_logger(__name__)

_client = ollama.Client(host=config.OLLAMA_URL)

# Set to False after the first time the model or library rejects think=False,
# so we don't retry the failing call for every chunk
_supports_think_flag = True

# Matches a reasoning block, in case the model writes one anyway
_THINK_BLOCK = re.compile(r"<think>.*?</think>", re.DOTALL)

MAP_PROMPT = (
    "Summarize this part of the file '{name}' in ONE short sentence. "
    "Say what it contains or does. Reply with the sentence only.\n\n{text}"
)

REDUCE_PROMPT = (
    "Below are summaries of different parts of the file '{name}'. "
    "Write 1-2 sentences describing what the whole file is and what it is "
    "for. Reply with the description only.\n\n{text}"
)


# -----------------------------------------------------------------------------
# Talking to the model
# -----------------------------------------------------------------------------
def _ask(prompt: str) -> str:
    """Send one prompt to the chat model and return its cleaned-up answer."""
    global _supports_think_flag

    kwargs = dict(
        model=config.CHAT_MODEL,
        messages=[{"role": "user", "content": prompt}],
        options={
            "num_ctx": config.CHAT_CONTEXT,
            "temperature": 0.2,                     # low = steady, factual
            "num_predict": config.SUMMARY_MAX_TOKENS,
        },
    )

    resp = None
    if _supports_think_flag:
        try:
            resp = _client.chat(think=False, **kwargs)     # thinking OFF
        except (TypeError, ollama.ResponseError) as e:
            # Old ollama library, or a model without a thinking switch
            log.warning("think=False not accepted (%s); retrying without it", e)
            _supports_think_flag = False
    if resp is None:
        resp = _client.chat(**kwargs)

    text = resp["message"]["content"]
    text = _THINK_BLOCK.sub("", text)       # drop any reasoning block
    return " ".join(text.split())           # collapse line breaks and spaces


# -----------------------------------------------------------------------------
# Map: pick chunks and summarize each
# -----------------------------------------------------------------------------
def _pick_chunks(chunks: list) -> list:
    """Choose up to MAX_SUMMARY_CHUNKS chunks, spread evenly through the file."""
    limit = config.MAX_SUMMARY_CHUNKS
    if len(chunks) <= limit:
        return list(chunks)
    # Example: 61 chunks, limit 4 -> positions 0, 20, 40, 60
    step = (len(chunks) - 1) / (limit - 1)
    return [chunks[round(i * step)] for i in range(limit)]


# -----------------------------------------------------------------------------
# The one function other files call
# -----------------------------------------------------------------------------
def summarize_file(name: str, ext: str, chunks: list, known: dict | None = None):
    """Return (file_summary, chunk_summaries) for one file.

    `chunks` come from chunker.make_chunks(). `known` maps chunk hash to a
    summary we already have, so unchanged chunks cost nothing.
    """
    known = known or {}
    if not chunks:
        return "", {}

    # Tiny file: its own text is the summary, no model needed
    full_text = "\n".join(c.text for c in chunks)
    if len(full_text) < config.MIN_CHARS_FOR_SUMMARY:
        return " ".join(full_text.split())[:300], {}

    # MAP: one sentence per chosen chunk
    chunk_summaries = {}
    for chunk in _pick_chunks(chunks):
        if chunk.hash in known:
            chunk_summaries[chunk.hash] = known[chunk.hash]    # reuse
            continue
        try:
            chunk_summaries[chunk.hash] = _ask(
                MAP_PROMPT.format(name=name, text=chunk.text)
            )
        except Exception as e:
            log.warning("summary failed for a chunk of %s: %s", name, e)

    sentences = [s for s in chunk_summaries.values() if s]
    if not sentences:
        return "", chunk_summaries

    # REDUCE: combine into the file summary (one sentence needs no combining)
    if len(sentences) == 1:
        return sentences[0], chunk_summaries

    bullets = "\n".join(f"- {s}" for s in sentences)
    try:
        file_summary = _ask(REDUCE_PROMPT.format(name=name, text=bullets))
    except Exception as e:
        log.warning("reduce step failed for %s: %s", name, e)
        file_summary = " ".join(sentences)[:400]     # fallback: join them
    return file_summary, chunk_summaries


# -----------------------------------------------------------------------------
# Self-test: `python -m indexer.summarizer "path\to\file"`
# -----------------------------------------------------------------------------
if __name__ == "__main__":
    import os
    import sys
    import time
    from indexer.chunker import make_chunks
    from indexer.extractors import extract

    if len(sys.argv) < 2:
        print('Usage: python -m indexer.summarizer "path\\to\\file"')
        sys.exit(1)

    path = sys.argv[1]
    ext = os.path.splitext(path)[1].lower()
    chunks = make_chunks(extract(path, ext), ext)

    start = time.time()
    summary, parts = summarize_file(os.path.basename(path), ext, chunks)

    print(f"{len(chunks)} chunks, {len(parts)} summarized "
          f"in {time.time() - start:.1f} s\n")
    for i, s in enumerate(parts.values(), 1):
        print(f"  part {i}: {s}")
    print("\nFILE SUMMARY:", summary or "(none)")
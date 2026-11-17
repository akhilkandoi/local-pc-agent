# =============================================================================
# indexer/embedder.py
# -----------------------------------------------------------------------------
# Talks to two things:
#   - Ollama:  turns text into embeddings (lists of numbers that capture
#              meaning)
#   - Chroma:  stores them so they can be searched by meaning
#
# Chroma has TWO collections ("shelves") in the same folder:
#   chunks          one entry per chunk of text      (detail search)
#   file_summaries  one entry per file, its summary  (topic search)  <- NEW
#
# Main functions (used by pipeline.py and tools/chroma_tool.py):
#   embed_texts(texts)                -> list of embeddings
#   store_chunks(file_row, chunks)    -> saves chunks to Chroma, returns ids
#   delete_file_chunks(chroma_ids)    -> removes chunks from Chroma
#   search(query, top_k, where)       -> most similar chunks
#   store_summaries(items)            -> NEW: saves file summary cards
#   delete_summaries(file_ids)        -> NEW: removes summary cards
#   search_summaries(query, top_k)    -> NEW: most similar file summaries
#
# Each chunk entry looks like:
#   id        "<file_id>:<chunk_index>:<hash8>"
#   document  the chunk text
#   metadata  path, name, ext, folder, modified_at, chunk_index
#
# Each summary entry ("index card") looks like:
#   id        "<file_id>"   (one card per file, so a new summary replaces it)
#   document  "<name> in <folder>: <summary>"
#   metadata  file_id, path, name, ext, folder, modified_at
#
# Test: python -m indexer.embedder
# =============================================================================

import chromadb
import ollama

import config
from core.logger import get_logger

log = get_logger(__name__)

COLLECTION_NAME = "chunks"
SUMMARY_COLLECTION_NAME = "file_summaries"   # NEW: the second shelf
EMBED_BATCH = 16     # texts embedded per request to Ollama

_client = None
_collections = {}    # name -> opened collection (each is opened only once)
_ollama = ollama.Client(host=config.OLLAMA_URL)


def _get_client():
    """Open the Chroma folder once, then reuse it."""
    global _client
    if _client is None:
        _client = chromadb.PersistentClient(path=str(config.CHROMA_PATH))
    return _client


def _open_collection(name: str):
    """Open (or create) one collection by name. Cached after the first time."""
    if name not in _collections:
        # cosine distance suits text embeddings: 0 = identical meaning
        _collections[name] = _get_client().get_or_create_collection(
            name=name, metadata={"hnsw:space": "cosine"}
        )
    return _collections[name]


def get_collection():
    """The chunks collection (same as before)."""
    return _open_collection(COLLECTION_NAME)


def get_summary_collection():
    """NEW: the file summaries collection."""
    return _open_collection(SUMMARY_COLLECTION_NAME)


def embed_texts(texts: list[str]) -> list[list[float]]:
    """Turn texts into embeddings using the Ollama embedding model."""
    embeddings = []
    for i in range(0, len(texts), EMBED_BATCH):
        batch = texts[i:i + EMBED_BATCH]
        options = {"num_gpu": 0} if config.EMBED_ON_CPU else {}
        resp = _ollama.embed(model=config.EMBED_MODEL, input=batch, options=options)
        embeddings.extend(resp["embeddings"])
    return embeddings


def make_chroma_id(file_id: int, chunk) -> str:
    """Unique id for one chunk. Includes the hash, so changed text = new id."""
    return f"{file_id}:{chunk.index}:{chunk.hash[:8]}"


def store_chunks(file_row, chunks: list) -> list[str]:
    """Embed chunks and save them to Chroma. Returns their Chroma ids."""
    if not chunks:
        return []

    ids = [make_chroma_id(file_row["id"], c) for c in chunks]
    texts = [c.text for c in chunks]
    metadatas = [
        {
            "file_id": file_row["id"],
            "path": file_row["path"],
            "name": file_row["name"],
            "ext": file_row["ext"],
            "folder": file_row["folder"],
            "modified_at": file_row["modified_at"],
            "chunk_index": c.index,
        }
        for c in chunks
    ]

    get_collection().upsert(
        ids=ids,
        documents=texts,
        embeddings=embed_texts(texts),
        metadatas=metadatas,
    )
    return ids


def delete_file_chunks(chroma_ids: list[str]):
    """Remove chunks from Chroma by id (used when a file changes or vanishes)."""
    if chroma_ids:
        get_collection().delete(ids=chroma_ids)


def search(query: str, top_k: int = None, where: dict = None) -> list[dict]:
    """Find the chunks closest in meaning to `query`.

    `where` is an optional Chroma filter, e.g. {"ext": ".pdf"}.
    Returns a list of dicts: path, name, chunk_index, text, distance.
    """
    top_k = top_k or config.CHROMA_TOP_K
    query_emb = embed_texts([query])[0]

    res = get_collection().query(
        query_embeddings=[query_emb], n_results=top_k, where=where
    )

    results = []
    for doc, meta, dist in zip(
        res["documents"][0], res["metadatas"][0], res["distances"][0]
    ):
        results.append({
            "path": meta["path"],
            "name": meta["name"],
            "chunk_index": meta["chunk_index"],
            "text": doc,
            "distance": round(dist, 3),    # smaller = more similar
        })
    return results


# -----------------------------------------------------------------------------
# NEW: file summary cards
# -----------------------------------------------------------------------------

def make_card_text(file_row, summary: str) -> str:
    """The text that gets embedded: file name + folder + summary.
    Putting the name and folder in makes the card match on them too."""
    return f"{file_row['name']} in {file_row['folder']}: {summary}"


def store_summaries(items: list[tuple]) -> int:
    """Embed and save summary cards.

    `items` is a list of (file_row, summary) pairs. Files with an empty
    summary are skipped. The id is just the file id, so saving again for the
    same file replaces its old card. Returns how many cards were saved.
    """
    items = [(row, s) for row, s in items if s and s.strip()]
    if not items:
        return 0

    ids = [str(row["id"]) for row, _ in items]
    texts = [make_card_text(row, s) for row, s in items]
    metadatas = [
        {
            "file_id": row["id"],
            "path": row["path"],
            "name": row["name"],
            "ext": row["ext"],
            "folder": row["folder"],
            "modified_at": row["modified_at"],
        }
        for row, _ in items
    ]

    get_summary_collection().upsert(
        ids=ids,
        documents=texts,
        embeddings=embed_texts(texts),
        metadatas=metadatas,
    )
    return len(ids)


def delete_summaries(file_ids: list[int]):
    """Remove summary cards by file id (file changed, vanished, or orphaned).
    Ids that do not exist are simply ignored by Chroma."""
    if file_ids:
        get_summary_collection().delete(ids=[str(i) for i in file_ids])


def search_summaries(query: str, top_k: int = None, where: dict = None) -> list[dict]:
    """Find the files whose summary is closest in meaning to `query`.

    Returns a list of dicts: file_id, path, name, text (the card), distance.
    """
    top_k = top_k or config.CHROMA_TOP_K
    query_emb = embed_texts([query])[0]

    res = get_summary_collection().query(
        query_embeddings=[query_emb], n_results=top_k, where=where
    )

    results = []
    for doc, meta, dist in zip(
        res["documents"][0], res["metadatas"][0], res["distances"][0]
    ):
        results.append({
            "file_id": meta["file_id"],
            "path": meta["path"],
            "name": meta["name"],
            "text": doc,
            "distance": round(dist, 3),    # smaller = more similar
        })
    return results


# -----------------------------------------------------------------------------
# Self-test: `python -m indexer.embedder`
# Stores 3 tiny fake chunks and 1 fake summary card, searches them, then
# deletes everything it created.
# -----------------------------------------------------------------------------
if __name__ == "__main__":
    from indexer.chunker import Chunk, _hash

    fake_file = {"id": -1, "path": "test.txt", "name": "test.txt",
                 "ext": ".txt", "folder": "test", "modified_at": 0.0}
    texts = [
        "The apartment lease runs for twelve months and rent is due on the first.",
        "Recipe: mix flour, eggs and sugar, then bake for thirty minutes.",
        "The GPU driver crashed during training because of out-of-memory errors.",
    ]
    chunks = [Chunk(i, t, _hash(t)) for i, t in enumerate(texts)]

    ids = store_chunks(fake_file, chunks)
    print("Stored:", ids)

    for hit in search("renting a flat", top_k=3):
        print(f"{hit['distance']:.3f}  {hit['text'][:60]}")

    delete_file_chunks(ids)

    # summary card test
    n = store_summaries([(fake_file, "A book about saving money and building wealth.")])
    print("Stored summary cards:", n)
    for hit in search_summaries("personal finance", top_k=1):
        print(f"{hit['distance']:.3f}  {hit['text'][:70]}")
    delete_summaries([-1])

    print("Cleaned up test data.")
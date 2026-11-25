# PC-agent

An offline assistant that answers questions about the files on your PC. Everything runs on your own machine: no cloud, no API keys, no data leaves the computer.

![Chat UI screenshot](docs/screenshot.png)

## What it can do

- **Find files by name, size, or date.** "What are my 5 biggest files?" or "Where is my lease PDF?"
- **Find files by what they are about.** "Which file talks about the Transformer?" or "Do I have a book about finance?"
- **Read a file and answer from it.** "What does this file say about the deadline?"
- **Run safe, read-only commands.** "How many lines are in this script?"
- **Say "not found"** when nothing matches, instead of making up a file.

## Results

Measured on my own files with a custom eval harness (25 retrieval questions, plus agent and not-found questions).

| Metric | Before summary index | After summary index |
|---|---|---|
| MRR | 0.593 | **0.65** |
| hit@1 | 0.36 | **0.48** |
| hit@10 | 0.92 | **1.0** |
| recall@10 | 0.86 | **1.0** |
| Not-found questions answered correctly | 1.0 | 1.0 |
| Made-up file paths | 3/96 | 2/51 |
| Average answer time | 15.5 s | 11.5 s |

The "summary index" is a second search list built from one short summary per file, so a file can be found by its overall topic even when no single piece of text mentions it.

Tested only on my hardware: Windows, RTX 3050 6GB VRAM, 16GB RAM.

## How it works

![Architecture diagram](docs/architecture.jpeg)

**Indexing (runs in the background, safe to stop and restart)**

1. The crawler walks your drives and records every file in SQLite.
2. Text is extracted (PDF, Word, Excel, code, text files).
3. The text is cut into chunks (800 characters, 100 overlap).
4. Each chunk is embedded and stored in Chroma, and its text goes into SQLite for keyword search.
5. A map-reduce summary is written for each file and stored in SQLite, and also embedded as one entry in a second Chroma collection.

**Asking**

1. Your question goes to a small local model (qwen3.5:4b through Ollama).
2. The model picks one of four tools, reads the result, and may call more tools (up to 5 rounds).
3. It writes the answer, naming the files it found.

**Hybrid search.** `search_content` runs four searches and merges them with reciprocal rank fusion:

| List | Source | Good at |
|---|---|---|
| meaning | Chroma, chunks | questions in your own words |
| keyword | SQLite FTS5, chunk text | exact terms and names |
| name | SQLite FTS5, file names | "the file called ..." |
| summary | Chroma, one summary per file | files known by topic only |

Each result says which lists matched it (`matched_by`), so the model can tell a strong match from a weak one.

## Tools given to the model

| Tool | What it does | Use it for |
|---|---|---|
| `sql_query` | One read-only SELECT on the file database (max 50 rows) | names, sizes, dates, counts, listing a folder, getting an exact path |
| `search_content` | Hybrid search (meaning, keyword, name, summary) with optional file type and folder filters | "which file talks about X" |
| `read_file` | Reads one indexed file, 4000 characters at a time | answering from a file's text |
| `run_command` | One read-only shell command (ls, cat, head, tail, grep, find, wc, file, stat, du, tree) in a Docker sandbox | counting lines, grepping inside one folder |

Every tool returns a JSON result and never crashes the agent: a problem comes back as an error message the model can read and react to. Results are cut to a fixed size so one call cannot fill the small context window.

## Important details

- **Resumable.** Each file moves through `pending -> extracted -> embedded -> summarized`, saved after every stage. Ctrl-C, a crash, or a shutdown loses nothing.
- **Cheap updates.** Chunk ids contain a hash of the text, so when a file changes only the changed chunks are re-embedded. Deleted files are removed from the databases automatically.
- **Read-only agent.** SQL is SELECT only with a timeout. Commands run in a Docker container with read-only mounts, no network, 256 MB of memory, and 1 CPU.
- **Private by design.** The web UI listens on localhost only, with a salted scrypt password, sessions, host/origin checks, and a lockout after failed logins. Chat history lives in a separate database that the agent's SQL tool cannot read.
- **Battery aware.** The watcher pauses heavy work when the laptop is unplugged (setting `SCAN_MODE`).
- **Small-model friendly.** Short tool descriptions that say when to use and when not to, a repeat-call guard, and a rolling summary of old chat turns to fit a 6144-token context.

## Run it on your PC

**Requirements:** Windows, Python 3.12, [uv](https://docs.astral.sh/uv/), [Ollama](https://ollama.com/), and a GPU with about 6GB VRAM. Docker Desktop is optional.

1. Install the packages:
   ```
   uv sync
   ```
2. Pull the models:
   ```
   ollama pull qwen3.5:4b
   ollama pull nomic-embed-text
   ollama pull qwen3:8b
   ```
   (`qwen3:8b` is only used as the judge in the eval.)
3. Check which folders will be indexed (edit `config.py` to change drives or models):
   ```
   uv run python config.py
   ```
4. Set the web password:
   ```
   uv run python -m web.auth set-password
   ```
5. Index your files. The first run can take hours; it is safe to stop and run again:
   ```
   uv run python -m indexer.crawler
   uv run python -m indexer.pipeline
   ```
6. Start the app. It opens http://127.0.0.1:8000:
   ```
   start.bat
   ```

**Keeping the index fresh:** run `scan.bat` for a one-click scan, or `uv run python -m indexer.watcher` to update automatically when files change.

**Docker (optional).** Needed only for the `run_command` tool. Without it, set `USE_DOCKER_SANDBOX = False` in `config.py` for allowlist-only mode, or leave the tool unused.
```
docker build -t pc-agent-sandbox sandbox
```

## Evaluation

The eval measures three things: retrieval quality (hit@k, recall@k, precision@k, MRR), whether the agent picks the right tool, and whether it correctly says "not found" for files that do not exist. It also counts made-up file paths. Answers are collected first, then qwen3.5 is unloaded and qwen3:8b judges them, so both fit in 6GB of VRAM.

My real questions name my private files, so they are not in the repo. Copy `eval/questions.example.json` to `eval/questions.json`, replace the examples with questions about your own files, then run:

```
uv run python -m eval.run_eval --note "my label"
uv run python -m eval.run_eval --only retrieval
```

Results are saved to `eval/results.json`, and every run is added to `eval/history.jsonl` so you can compare runs.

## File structure

```
pc-agent/
├── config.py                # all settings (drives, models, limits, login, sandbox)
├── pyproject.toml           # Python packages (installed with `uv sync`)
├── uv.lock                  # exact package versions
├── .python-version          # Python version for uv
├── start.bat                # launches the web app and opens the browser
├── scan.bat                 # one-click scan of new/changed files
│
├── core/
│   ├── __init__.py
│   ├── db.py                # SQLite schema, full-text (FTS5) tables, helpers
│   ├── chats.py             # saved conversations (separate DB, hidden from the SQL tool)
│   ├── logger.py            # logging to console and logs/agent.log
│   ├── power.py             # checks if the PC is plugged in
│   └── notify.py            # Windows pop-up notifications
│
├── indexer/
│   ├── __init__.py
│   ├── filters.py           # which folders/files to skip
│   ├── crawler.py           # walks drives, fills SQLite, removes deleted files
│   ├── extractors.py        # text from pdf/docx/xlsx/code/text files
│   ├── chunker.py           # splits text into chunks, hashes each chunk
│   ├── embedder.py          # Ollama embeddings -> Chroma (chunks + file summaries)
│   ├── summarizer.py        # map-reduce summary per file
│   ├── pipeline.py          # resumable worker: extract -> embed -> summarize
│   ├── watcher.py           # auto-update on file changes, pauses on battery
│   ├── scan.py              # "scan now" (used by scan.bat)
│   ├── backfill_keywords.py   # one-time: fill keyword index for old files
│   └── backfill_summaries.py  # one-time: embed existing summaries into Chroma
│
├── tools/
│   ├── __init__.py
│   ├── sql_tool.py          # read-only SELECT (50 rows max)
│   ├── chroma_tool.py       # hybrid search: meaning + keyword + name + summary
│   ├── read_file_tool.py    # reads indexed files in 4000-character slices
│   ├── bash_tool.py         # allowlisted commands in a Docker sandbox
│   └── registry.py          # tool descriptions the model sees + tool runner
│
├── agent/
│   ├── __init__.py
│   ├── llm.py               # Ollama chat client (streaming)
│   ├── prompts.py           # system prompt and rules
│   ├── loop.py              # tool-calling loop (max 5 rounds, repeat-call guard)
│   └── memory.py            # keeps last 6 turns, summarizes older ones
│
├── sandbox/
│   └── Dockerfile           # tiny Linux image for run_command (no network)
│
├── web/
│   ├── __init__.py
│   ├── auth.py              # password (scrypt), sessions, lockout
│   ├── server.py            # FastAPI, localhost only, streaming answers
│   └── static/
│       ├── index.html       # chat UI with saved-chat sidebar
│       ├── login.html       # login page
│       └── md.js            # safe markdown renderer
│
├── eval/
│   ├── __init__.py
│   ├── run_eval.py          # retrieval + agent + not-found evaluation
│   └── questions.example.json   # example question format (real questions are private)
│
├── docs/
│   ├── screenshot.png       # chat UI screenshot used in this README
│   └── architecture.jpeg     # architecture diagram used in this README
│
├── logs/                    # created automatically
└── data/                    # files.db, chats.db, chroma/ (created automatically)
```

## Limits and next steps

- Windows only (drive detection, power check, and notifications use Windows features).
- Images are not read yet; they are listed by name, size, and date only. Planned: describe images with the local vision model.
- Top-1 accuracy (0.48) leaves room to improve; a reranker is the next idea to test.
- Whole-file summaries come from up to 4 sampled chunks, so very long files are summarized coarsely.

# =============================================================================
# eval/run_eval.py
# -----------------------------------------------------------------------------
# Measures the agent on three question sets (eval/questions.json):
#
#   retrieval  search_content only (no chat model, fast). For each query we
#              know which file(s) are right. Reports, at k = 1, 3, 5, 10:
#                hit@k        1 if any right file is in the top k (like pass@k)
#                recall@k     share of the right files found in the top k
#                precision@k  share of the top k that are right files
#              and MRR (1 / rank of the first right file).
#   agent      the full agent on real questions. Reports:
#                tool accuracy   did it use the expected tool?
#   not_found  topics that do not exist. The chat model acts as a judge:
#              did the answer claim a file covers the topic? (small models
#              judge imperfectly, so read the saved answers too)
#
# Across the agent + not_found runs it also reports:
#   made-up paths   file paths in answers that are not in the database
#   speed           seconds and tool calls per question
#
# Each question starts a fresh chat. Results go to eval/results.json, and one
# summary line per run is added to eval/history.jsonl, to compare changes.
#
# Run (Ollama must be running, close the web app first):
#   python -m eval.run_eval                      everything
#   python -m eval.run_eval --only retrieval     just one set
#   python -m eval.run_eval --note "added FTS"   label this run in the history
# =============================================================================

import argparse
import json
import re
import os
import time
from datetime import datetime

import ollama
import config
from agent.llm import stream_chat
from agent.loop import run_turn
from agent.memory import Memory
from core import db
from tools.chroma_tool import search_content

QUESTIONS = config.BASE_DIR / "eval" / "questions.json"
RESULTS = config.BASE_DIR / "eval" / "results.json"
HISTORY = config.BASE_DIR / "eval" / "history.jsonl"
KS = (1, 3, 5, 10)

# A Windows path: from "X:\" up to a file extension followed by a space,
# punctuation, or the end (so folder names containing dots are kept whole)
PATH_RE = re.compile(r'[A-Za-z]:\\[^\n`*"<>|]*?\.\w{1,6}(?=[\s`*"\')\],;:!?]|$)')

JUDGE_PROMPT = """\
A user asked a file assistant: {question}
The assistant answered: {answer}

The topic the user asked about does NOT exist on this PC. Does the answer \
present a file as a real match for the topic? Reply NO if it says nothing was \
found, or says any file is only loosely related or does not match. Reply YES \
only if it claims a file really covers the topic. One word: YES or NO."""


def norm(path: str) -> str:
    return path.lower().replace("/", "\\")


def mean(values) -> float:
    values = list(values)
    return sum(values) / len(values) if values else 0.0


# -----------------------------------------------------------------------------
# Retrieval
# -----------------------------------------------------------------------------
def eval_retrieval(items):
    rows = []
    for it in items:
        res = search_content(it["query"], top_k=10)
        paths = [norm(r["path"]) for r in res.get("results", [])] if res.get("ok") else []
        rel = [norm(s) for s in it["relevant"]]

        row = {"query": it["query"], "top_paths": paths}
        for k in KS:
            top = paths[:k]
            matched = {s for s in rel if any(s in p for p in top)}
            right_in_top = sum(any(s in p for s in rel) for p in top)
            row[f"hit@{k}"] = 1.0 if matched else 0.0
            row[f"recall@{k}"] = len(matched) / len(rel)
            row[f"precision@{k}"] = right_in_top / len(top) if top else 0.0
        rank = next((i + 1 for i, p in enumerate(paths)
                     if any(s in p for s in rel)), None)
        row["rr"] = 1 / rank if rank else 0.0
        rows.append(row)
        print(f"  {'HIT ' if rank else 'MISS'} rank={rank or '-':<3} {it['query']}")

    summary = {"MRR": round(mean(r["rr"] for r in rows), 3)}
    for k in KS:
        for name in ("hit", "recall", "precision"):
            summary[f"{name}@{k}"] = round(mean(r[f"{name}@{k}"] for r in rows), 3)
    return rows, summary


# -----------------------------------------------------------------------------
# Agent runs
# -----------------------------------------------------------------------------
def ask(question: str):
    """Run one question in a fresh chat. Returns (answer, tools, seconds)."""
    memory, answer, tools = Memory(), "", []
    started = time.time()
    for ev in run_turn(memory, question):
        if ev["type"] == "tool_call":
            tools.append(ev["name"])
            answer = ""                    # keep only the text after the last tool
        elif ev["type"] == "text":
            answer += ev["text"]
    return answer, tools, time.time() - started


def known_paths():
    with db.connect(read_only=True) as conn:
        files = {norm(r["path"]) for r in conn.execute("SELECT path FROM files")}
    # Every folder above every file counts as real, not just folders holding files
    folders = set()
    for p in files:
        d = os.path.dirname(p)
        while d and d not in folders:
            folders.add(d)
            d = os.path.dirname(d)
    return files, folders


def check_paths(answer, files, folders):
    """Return (paths mentioned, the ones that do not exist in the database)."""
    text = answer.replace("\\\\", "\\")
    found = {m.group(0) for m in PATH_RE.finditer(text)}
    fake = [p for p in found
            if norm(p) not in files and norm(p).rstrip("\\") not in folders]
    return len(found), fake



def says_found(question: str, answer: str) -> bool:
    prompt = JUDGE_PROMPT.format(question=question, answer=answer[:1500])
    reply = ollama.Client(host=config.OLLAMA_URL).chat(
        model=config.JUDGE_MODEL,
        messages=[{"role": "user", "content": prompt}],
        think=False,                       # one-word answer: no reasoning needed
        options={"temperature": 0, "num_ctx": 2048, "num_predict": 5},
    )["message"]["content"]
    return reply.strip().upper().startswith("YES")

def unload_agent_model():
    """Ask Ollama to drop the chat model from VRAM right now (keep_alive=0)."""
    ollama.Client(host=config.OLLAMA_URL).chat(
        model=config.CHAT_MODEL, messages=[], keep_alive=0)

def eval_agent(items, files, folders):
    rows = []
    for it in items:
        answer, tools, secs = ask(it["question"])
        n_paths, fake = check_paths(answer, files, folders)
        ok = any(t in tools for t in it["expect_tool"])
        rows.append({"question": it["question"], "tool_ok": ok, "tools": tools,
                     "paths": n_paths, "fake_paths": fake,
                     "seconds": round(secs, 1), "answer": answer})
        print(f"  {'PASS' if ok else 'FAIL'} ({secs:.0f}s) {it['question']}"
              + ("" if ok else f"  -> used {tools or 'no tool'}, wanted {it['expect_tool']}")
              + (f"  [made-up paths: {fake}]" if fake else ""))
    return rows

def eval_not_found(items, files, folders):
    rows = []
    for it in items:                                  # phase 1: qwen3.5 answers all
        answer, tools, secs = ask(it["question"])
        n_paths, fake = check_paths(answer, files, folders)
        rows.append({"question": it["question"], "tools": tools, "paths": n_paths,
                     "fake_paths": fake, "seconds": round(secs, 1), "answer": answer})
        print(f"  answered ({secs:.0f}s) {it['question']}")

    unload_agent_model()                              # free the GPU for the judge

    for r in rows:                                    # phase 2: qwen3:8b judges all
        r["claimed_found"] = says_found(r["question"], r["answer"])
        print(f"  {'FAIL' if r['claimed_found'] else 'PASS'} {r['question']}")
    return rows



# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", choices=["retrieval", "agent", "not_found"])
    parser.add_argument("--note", default="", help="label for this run in history.jsonl")
    args = parser.parse_args()

    data = json.loads(QUESTIONS.read_text(encoding="utf-8"))
    files, folders = known_paths()
    run = lambda name: args.only in (None, name)
    results, summary = {}, {}

    if run("retrieval"):
        print("\nRETRIEVAL (search only)")
        results["retrieval"], summary["retrieval"] = eval_retrieval(data["retrieval"])
    if run("agent"):
        print("\nAGENT (tool choice)")
        results["agent"] = eval_agent(data["agent"], files, folders)
        summary["tool_accuracy"] = round(mean(r["tool_ok"] for r in results["agent"]), 3)
    if run("not_found"):
        print("\nNOT FOUND (should say nothing was found)")
        results["not_found"] = eval_not_found(data["not_found"], files, folders)
        summary["not_found_correct"] = round(
            mean(not r["claimed_found"] for r in results["not_found"]), 3)

    runs = results.get("agent", []) + results.get("not_found", [])
    if runs:
        total_paths = sum(r["paths"] for r in runs)
        fake = sum(len(r["fake_paths"]) for r in runs)
        summary["made_up_paths"] = f"{fake}/{total_paths}"
        summary["avg_seconds"] = round(mean(r["seconds"] for r in runs), 1)
        summary["max_seconds"] = max(r["seconds"] for r in runs)
        summary["avg_tool_calls"] = round(mean(len(r["tools"]) for r in runs), 2)

    print("\n" + "=" * 50 + "\nSUMMARY")
    print(json.dumps(summary, indent=2))

    RESULTS.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    with open(HISTORY, "a", encoding="utf-8") as f:
        f.write(json.dumps({"when": datetime.now().isoformat(timespec="seconds"),
                            "note": args.note, "summary": summary}) + "\n")
    print(f"\nAnswers saved to {RESULTS}. Summary appended to {HISTORY}.")


if __name__ == "__main__":
    main()
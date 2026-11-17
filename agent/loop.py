# =============================================================================
# agent/loop.py
# -----------------------------------------------------------------------------
# The agent loop: question in, answer out, tools in between.
#
#   run_turn(memory, question) -> generator of events:
#       {"type": "text",        "text": "..."}        piece of the answer
#       {"type": "tool_call",   "name": ..., "arguments": {...}}
#       {"type": "tool_result", "name": ..., "ok": bool}
#       {"type": "done"}                              answer is complete
#
# How one question goes:
#   1. Add the question to memory.
#   2. Ask the model (with tools). If it asks for tools, run them, add the
#      results to memory, and ask again. Repeat.
#   3. When the model answers in plain text, we are done.
#
# Guards against small-model problems:
#   - At most config.MAX_TOOL_ROUNDS rounds of tool calls. After that the
#     model is asked once more WITHOUT tools, so it must answer.
#   - Repeating the exact same tool call is refused (with a hint), which
#     stops loops where the model keeps asking the same thing.
#   - An empty reply gets a fallback message instead of silence.
#
# After "done" is yielded, the chat summary is updated (one model call).
# The caller has already shown the answer by then, so nobody waits for it.
#
# Logs tool names and arguments, never results (see LOG_TOOL_RESULTS).
#
# Test (chat in the terminal): python -m agent.loop
# =============================================================================

import json

import config
from agent.llm import stream_chat
from agent.memory import Memory
from agent.prompts import build_system_prompt
from core.logger import get_logger
from tools.registry import TOOL_SCHEMAS, call_tool

log = get_logger(__name__)

FALLBACK = "Sorry, I could not produce an answer. Try asking in different words."


def _ask_model(messages, tools):
    """Run one model call. Returns (text, tool_calls) after streaming it.

    Text pieces are yielded to the caller as they arrive, so this is a
    generator whose final value is read from the last 'result' event.
    """
    text = ""
    calls = []
    for ev in stream_chat(messages, tools):
        if ev["type"] == "text":
            text += ev["text"]
            yield ev
        elif ev["type"] == "tool_call":
            calls.append(ev)
    yield {"type": "result", "text": text, "calls": calls}


def run_turn(memory: Memory, question: str):
    """Answer one question, yielding events as they happen."""
    memory.add_user(question)
    system = build_system_prompt()
    seen_calls = set()          # (tool name, arguments) already run this turn
    answered = False

    for round_no in range(config.MAX_TOOL_ROUNDS + 1):
        last_round = round_no == config.MAX_TOOL_ROUNDS
        messages = memory.build(system)

        if last_round:
            # Out of tool rounds: force an answer from what we have.
            # This nudge is sent but not stored in memory.
            messages.append({"role": "user", "content":
                             "Answer now using only what you have found so far."})

        text, calls = "", []
        for ev in _ask_model(messages, None if last_round else TOOL_SCHEMAS):
            if ev["type"] == "result":
                text, calls = ev["text"], ev["calls"]
            else:
                yield ev                       # stream the text onwards

        # ---- plain answer: finished
        if not calls:
            if text.strip():
                memory.add_assistant({"role": "assistant", "content": text})
                answered = True
            break

        # ---- tool calls: remember them, run them, add the results
        memory.add_assistant({
            "role": "assistant",
            "content": text,
            "tool_calls": [{"function": {"name": c["name"], "arguments": c["arguments"]}}
                           for c in calls],
        })
        for c in calls:
            name, args = c["name"], c["arguments"]
            yield {"type": "tool_call", "name": name, "arguments": args}
            log.info("agent tool call | %s | %s", name,
                     json.dumps(args, ensure_ascii=False)[:200])

            key = (name, json.dumps(args, sort_keys=True, default=str))
            if key in seen_calls:
                result = json.dumps({"ok": False, "error":
                    "You already made this exact call. Use its result, "
                    "or try a different query."})
            else:
                seen_calls.add(key)
                result = call_tool(name, args)

            try:
                ok = bool(json.loads(result).get("ok"))
            except (json.JSONDecodeError, AttributeError):
                ok = False
            yield {"type": "tool_result", "name": name, "ok": ok}
            memory.add_tool_result(name, result)

    if not answered:
        memory.add_assistant({"role": "assistant", "content": FALLBACK})
        yield {"type": "text", "text": FALLBACK}

    yield {"type": "done"}

    # The answer is already shown; now fold old turns into the summary
    memory.update_summary()


# -----------------------------------------------------------------------------
# Terminal chat: `python -m agent.loop`  (type "exit" to quit)
# -----------------------------------------------------------------------------
if __name__ == "__main__":
    mem = Memory()
    print("Ask about your files. Type 'exit' to quit.\n")
    while True:
        try:
            q = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if q.lower() in ("exit", "quit"):
            break
        if not q:
            continue
        print("agent> ", end="", flush=True)
        for event in run_turn(mem, q):
            if event["type"] == "text":
                print(event["text"], end="", flush=True)
            elif event["type"] == "tool_call":
                print(f"\n  [tool: {event['name']} {event['arguments']}]\nagent> ",
                      end="", flush=True)
            elif event["type"] == "tool_result":
                print(f"  [{'ok' if event['ok'] else 'error'}]\nagent> ",
                      end="", flush=True)
        print("\n")
# =============================================================================
# agent/memory.py
# -----------------------------------------------------------------------------
# Keeps the conversation short enough to fit the model's context window.
#
#   Memory.add_user(text)            start of a new question
#   Memory.add_assistant(message)    model reply (may contain tool calls)
#   Memory.add_tool_result(name, s)  what a tool returned
#   Memory.build(system_prompt)      -> message list to send to the model
#   Memory.update_summary()          fold dropped turns into the summary
#   Memory.clear()
#
# Strategy:
#   1. Keep only the last HISTORY_MAX_TURNS question/answer turns.
#   2. Older turns in that window are shrunk to question + final answer
#      (bulky tool results are dropped).
#   3. The current turn is kept in full (the model needs its fresh tool results).
#   4. A turn that falls out of the window is not lost: it waits in `pending`,
#      and update_summary() folds it into a short running summary. The summary
#      is sent as "Earlier in this conversation: ..." with every request.
#   5. If it is still too big, drop the oldest turns, then shorten long tool
#      results, until it fits.
#
# The summary is only for conversational continuity ("open that PDF from
# earlier"). Facts about files always come from the tools.
#
# update_summary() makes one model call, so the loop should run it AFTER the
# answer has been shown, and the user never waits for it.
#
# Session only: everything is lost when the program stops.
#
# Size is estimated as characters / 3 (a safe over-estimate), so we never
# need a tokenizer.
#
# Test: python -m agent.memory
# =============================================================================

import config
from core.logger import get_logger

log = get_logger(__name__)

# Tokens we allow for the whole prompt, leaving room for the model's answer
ANSWER_RESERVE = 1000
CHARS_PER_TOKEN = 3

# Tool schemas (~700 tokens) are sent with every request but are not part of
# the messages, so we subtract their size from the budget
TOOLS_RESERVE_TOKENS = 750

SUMMARY_MAX_CHARS = 600      # about 150-200 tokens

SUMMARY_PROMPT = """\
You keep a short memory of a chat between a user and a PC file assistant.

Current memory:
{summary}

New exchanges to add:
{turns}

Write the updated memory in under 100 words. Keep what the user is looking \
for, and keep every file path and file name EXACTLY as written. Drop small \
talk and anything no longer relevant. Reply with the memory text only."""


def _size(messages: list[dict]) -> int:
    """Estimated tokens for a list of messages."""
    chars = 0
    for m in messages:
        chars += len(m.get("content") or "")
        for call in m.get("tool_calls") or []:
            chars += len(str(call))
    return chars // CHARS_PER_TOKEN


def _default_ask(prompt: str) -> str:
    """Send one prompt to the chat model and return the full reply."""
    from agent.llm import stream_chat      # imported here to avoid a loop
    messages = [{"role": "user", "content": prompt}]
    return "".join(ev["text"] for ev in stream_chat(messages) if ev["type"] == "text")


class Memory:
    def __init__(self):
        # One entry per question: a list of messages (user, tool steps, answer)
        self.turns: list[list[dict]] = []
        self.pending: list[list[dict]] = []   # dropped turns not yet summarized
        self.summary = ""                     # running summary of older turns

    # -- adding messages -------------------------------------------------
    def add_user(self, text: str):
        self.turns.append([{"role": "user", "content": text}])
        # Too many turns: the oldest one leaves the window and waits to be summarized
        while len(self.turns) > config.HISTORY_MAX_TURNS:
            self.pending.append(self.turns.pop(0))

    def add_assistant(self, message: dict):
        """`message` is a dict like {"role": "assistant", "content": ..., "tool_calls": [...]}."""
        self.turns[-1].append(message)

    def add_tool_result(self, name: str, content: str):
        self.turns[-1].append({"role": "tool", "tool_name": name, "content": content})

    def clear(self):
        self.turns, self.pending, self.summary = [], [], ""

    # -- summary ---------------------------------------------------------
    @staticmethod
    def _compact(turn: list[dict]) -> list[dict]:
        """Shrink a turn to its question and final answer."""
        question = turn[0]
        answers = [m for m in turn
                   if m["role"] == "assistant" and m.get("content")
                   and not m.get("tool_calls")]
        return [question] + answers[-1:]

    def update_summary(self, ask=None):
        """Fold pending (dropped) turns into the running summary.

        Does nothing if there is nothing pending. If the model call fails,
        the turns stay pending and are retried next time. `ask` is a function
        prompt -> text, only used by tests.
        """
        if not self.pending:
            return
        ask = ask or _default_ask

        lines = []
        for turn in self.pending:
            for m in self._compact(turn):
                who = "User" if m["role"] == "user" else "Assistant"
                lines.append(f"{who}: {m['content'][:400]}")

        prompt = SUMMARY_PROMPT.format(
            summary=self.summary or "(empty)", turns="\n".join(lines))
        try:
            text = " ".join(ask(prompt).split())
        except Exception as e:
            log.warning("could not update chat summary: %s", e)
            return

        if text:
            self.summary = text[:SUMMARY_MAX_CHARS]
            self.pending = []

    # -- building the prompt ---------------------------------------------
    def build(self, system_prompt: str) -> list[dict]:
        """Return the messages to send, trimmed to fit the context budget."""
        if self.summary:
            system_prompt += "\n\nEarlier in this conversation: " + self.summary

        budget = (config.CHAT_CONTEXT - ANSWER_RESERVE - TOOLS_RESERVE_TOKENS
                  - len(system_prompt) // CHARS_PER_TOKEN)

        # Compact all turns but the current one
        shaped = [self._compact(t) for t in self.turns[:-1]] + self.turns[-1:]

        # Drop the oldest turns until it fits (always keep the current turn)
        while len(shaped) > 1 and _size([m for t in shaped for m in t]) > budget:
            shaped.pop(0)

        # Last resort: the current turn alone is too big (huge tool results).
        # Shorten the longest tool results instead of failing.
        current = shaped[-1] if shaped else []
        while _size([m for t in shaped for m in t]) > budget:
            tools = [m for m in current if m["role"] == "tool" and len(m["content"]) > 500]
            if not tools:
                break
            longest = max(tools, key=lambda m: len(m["content"]))
            longest["content"] = longest["content"][: len(longest["content"]) // 2] \
                + "... [shortened to fit]"

        messages = [{"role": "system", "content": system_prompt}]
        for t in shaped:
            messages.extend(t)
        return messages


# -----------------------------------------------------------------------------
# Self-test: `python -m agent.memory` (uses a fake summarizer, no model needed)
# -----------------------------------------------------------------------------
if __name__ == "__main__":
    mem = Memory()
    for i in range(10):
        mem.add_user(f"question {i}")
        mem.add_assistant({"role": "assistant", "content": "", "tool_calls": [
            {"function": {"name": "sql_query", "arguments": {"query": "SELECT 1"}}}]})
        mem.add_tool_result("sql_query", "x" * 3000)      # bulky result
        mem.add_assistant({"role": "assistant", "content": f"answer {i}"})

    print("turns kept:", len(mem.turns), "| waiting for summary:", len(mem.pending))

    mem.update_summary(ask=lambda p: "User asked questions 0-3 about files.")
    print("summary:", mem.summary, "| pending now:", len(mem.pending))

    msgs = mem.build("You are a test assistant.")
    print("roles:", [m["role"] for m in msgs])
    print("estimated tokens:", _size(msgs))
    print("oldest kept question:", msgs[1]["content"])
    print("system message:", msgs[0]["content"])
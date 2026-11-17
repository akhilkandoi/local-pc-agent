# =============================================================================
# agent/llm.py
# -----------------------------------------------------------------------------
# Talks to the chat model through Ollama, with tools, and streams the answer.
#
#   stream_chat(messages, tools=None) -> generator of events:
#       {"type": "text",      "text": "..."}          a piece of the answer
#       {"type": "tool_call", "name": ..., "arguments": {...}}
#       {"type": "done"}
#
# Thinking mode is OFF (same reason as the summarizer: it is slow, and the
# small model's reasoning block would flood the context). If the model or
# library rejects the flag, we retry without it and strip <think> blocks.
#
# Test: python -m agent.llm
# =============================================================================

import re

import ollama

import config
from core.logger import get_logger

log = get_logger(__name__)

_client = ollama.Client(host=config.OLLAMA_URL)
_supports_think_flag = True
_THINK_BLOCK = re.compile(r"<think>.*?</think>", re.DOTALL)


def _open_stream(messages, tools):
    """Start a streaming chat request, handling the think flag."""
    global _supports_think_flag
    kwargs = dict(
        model=config.CHAT_MODEL,
        messages=messages,
        tools=tools or None,
        stream=True,
        options={"num_ctx": config.CHAT_CONTEXT, "temperature": 0.3},
    )
    if _supports_think_flag:
        try:
            return _client.chat(think=False, **kwargs)
        except (TypeError, ollama.ResponseError) as e:
            log.warning("think=False not accepted (%s); retrying without it", e)
            _supports_think_flag = False
    return _client.chat(**kwargs)


def stream_chat(messages: list, tools: list | None = None):
    """Yield text pieces and tool calls as the model produces them."""
    buffer = ""          # text held back while we check for a <think> block
    in_think = False

    for part in _open_stream(messages, tools):
        msg = part["message"]

        for call in msg.get("tool_calls") or []:
            yield {
                "type": "tool_call",
                "name": call["function"]["name"],
                "arguments": dict(call["function"]["arguments"] or {}),
            }

        text = msg.get("content") or ""
        if not text:
            continue

        # Drop any <think>...</think> block that slips through
        buffer += text
        while True:
            if in_think:
                end = buffer.find("</think>")
                if end == -1:
                    buffer = ""
                    break
                buffer = buffer[end + len("</think>"):]
                in_think = False
            else:
                start = buffer.find("<think>")
                if start == -1:
                    # Keep a short tail in case "<think>" is split across pieces
                    safe = max(0, len(buffer) - 7)
                    if safe:
                        yield {"type": "text", "text": buffer[:safe]}
                        buffer = buffer[safe:]
                    break
                if start:
                    yield {"type": "text", "text": buffer[:start]}
                buffer = buffer[start + len("<think>"):]
                in_think = True

    if buffer and not in_think:
        yield {"type": "text", "text": buffer}
    yield {"type": "done"}


# -----------------------------------------------------------------------------
# Self-test: `python -m agent.llm`
# -----------------------------------------------------------------------------
if __name__ == "__main__":
    from tools.registry import TOOL_SCHEMAS

    print("--- plain answer ---")
    for ev in stream_chat([{"role": "user", "content": "Say hello in five words."}]):
        if ev["type"] == "text":
            print(ev["text"], end="", flush=True)
    print("\n\n--- should call a tool ---")
    msgs = [{"role": "user", "content": "How many files do I have in total?"}]
    for ev in stream_chat(msgs, TOOL_SCHEMAS):
        print(ev)
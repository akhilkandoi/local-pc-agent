# =============================================================================
# tools/registry.py
# -----------------------------------------------------------------------------
# The single place that connects the agent to the tools.
#
#   TOOL_SCHEMAS            -> list handed to the model (Ollama tool format)
#   call_tool(name, args)   -> runs a tool, returns a JSON string for the model
#
# Why descriptions matter: a 4B model chooses tools from these texts alone.
# Each one says WHEN to use it and WHEN NOT to, because the most common small
# model mistake is using the wrong tool (for example, searching content by
# meaning when the user asked for the biggest files).
#
# call_tool never raises: any problem becomes {"ok": false, "error": ...},
# so the model sees what went wrong and can try again.
#
# Results are shortened to MAX_RESULT_CHARS so one tool call cannot fill
# the model's small context window.
#
# Test: python -m tools.registry
# =============================================================================

import json

import config
from core.logger import get_logger
from tools.bash_tool import run_bash
from tools.chroma_tool import search_content
from tools.read_file_tool import read_file
from tools.sql_tool import SCHEMA_HELP, run_sql

log = get_logger(__name__)

MAX_RESULT_CHARS = 6000     # about 1,500 tokens

TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "sql_query",
            "description": (
                "Exact questions about files: find by NAME, folder, type, size, "
                "or date; counts; biggest/newest/oldest files; list a folder. "
                "Also use it to get the exact path of a file before reading it. "
                "NOT for what a file talks about.\n\n" + SCHEMA_HELP
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string",
                              "description": "One SQLite SELECT statement with a LIMIT."},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_content",
            "description": (
                "Search what files are ABOUT, by meaning. Use for questions like "
                "'which file talks about X' or 'where did I write code for Y'. "
                "Returns the best matching files with a snippet and summary. "
                "NOT for names, sizes, or dates (use sql_query for those)."
                "Optional folder name or part of a path, like 'pc-agent'."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string",
                              "description": "What to look for, in plain words."},
                    "ext": {"type": "string",
                            "description": "Optional file type filter, like '.pdf' or '.py'."},
                    "folder": {"type": "string",
                               "description": "Optional folder; only files under it."},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": (
                "Read the text of ONE file, up to 4000 characters at a time. "
                "Needs the exact path (get it from sql_query or search_content). "
                "If 'has_more' is true, call again with start set to the previous 'end'."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Exact file path."},
                    "start": {"type": "integer",
                              "description": "Character to start from. Default 0."},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_command",
            "description": (
                "Run ONE read-only shell command (ls, cat, head, tail, grep, find, "
                "wc, file, stat, du, tree). No pipes or redirects. Drive D: is "
                "/mnt/d, C: is /mnt/c. Slow on big folders: to find files by name, "
                "use sql_query instead. Use this for things like counting lines or "
                "grepping inside one known folder."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string", "description": "A single command."},
                },
                "required": ["command"],
            },
        },
    },
]

# Tool name -> function that runs it
_HANDLERS = {
    "sql_query": lambda a: run_sql(a.get("query", "")),
    "search_content": lambda a: search_content(
        a.get("query", ""), ext=a.get("ext") or None, folder=a.get("folder") or None),
    "read_file": lambda a: read_file(a.get("path", ""), a.get("start", 0)),
    "run_command": lambda a: run_bash(a.get("command", "")),
}


def call_tool(name: str, arguments) -> str:
    """Run a tool and return its result as a JSON string. Never raises."""
    # Some models send arguments as a JSON string instead of a dict
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments)
        except json.JSONDecodeError:
            return json.dumps({"ok": False, "error": "Arguments were not valid JSON."})
    arguments = arguments or {}

    handler = _HANDLERS.get(name)
    if handler is None:
        known = ", ".join(_HANDLERS)
        return json.dumps({"ok": False, "error": f"Unknown tool '{name}'. Tools: {known}."})

    try:
        result = handler(arguments)
    except Exception as e:
        log.error("tool %s crashed: %s", name, e, exc_info=True)
        result = {"ok": False, "error": f"Tool failed: {e}"}

    text = json.dumps(result, ensure_ascii=False, default=str)
    if len(text) > MAX_RESULT_CHARS:
        text = text[:MAX_RESULT_CHARS] + '... [result cut: too long]'
    return text


# -----------------------------------------------------------------------------
# Self-test: `python -m tools.registry`
# -----------------------------------------------------------------------------
if __name__ == "__main__":
    print("Tools:", [t["function"]["name"] for t in TOOL_SCHEMAS])
    schema_chars = len(json.dumps(TOOL_SCHEMAS))
    print(f"Schema size: {schema_chars} chars (~{schema_chars // 4} tokens)")

    print(call_tool("sql_query", {"query": "SELECT COUNT(*) AS n FROM files"}))
    print(call_tool("sql_query", '{"query": "SELECT ext FROM files LIMIT 2"}'))
    print(call_tool("nope", {}))
    print(call_tool("read_file", {"path": "C:\\nowhere.txt"}))
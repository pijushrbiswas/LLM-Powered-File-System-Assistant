"""LLM-powered file system assistant (Claude + tool use).

The assistant exposes the four tools from ``fs_tools.py`` to Claude. Claude
decides which tools to call based on a natural-language request; this script
executes those calls locally and feeds the results back until Claude produces
a final answer. Every tool call and result is printed so the tool-calling
loop is visible (useful for the demo video).

Usage:
    python llm_file_assistant.py                       # interactive chat
    python llm_file_assistant.py "Read all resumes in the resumes folder"
    python llm_file_assistant.py --quiet "Find resumes mentioning Python"

Requires ANTHROPIC_API_KEY (environment variable or a .env file).
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any, Callable

import anthropic

import fs_tools

MODEL = "claude-opus-5-5"
MAX_TOKENS = 16000
MAX_TOOL_ROUNDS = 25  # safety cap on model <-> tool round trips per request

SYSTEM_PROMPT = """You are a file system assistant that helps recruiters work with resume files.

You can only touch the local workspace through the provided tools:
- list_files: discover files in a directory (optionally filtered by extension)
- read_file: extract text from .pdf, .docx, .txt and .md files
- search_in_file: case-insensitive keyword search with surrounding context
- write_file: save text output (.txt, .md, .json, .csv); parent folders are created automatically

Guidelines:
- Paths are relative to the workspace root. Resumes live in the "resumes" folder unless the user says otherwise.
- When the user mentions a file by name without a folder, list the likely directory first to find the exact path.
- When a task covers many files, call the tools for all of them in parallel in a single turn rather than one at a time.
- For "find resumes mentioning X", search every resume and report which ones match, with a short quote from the context.
- When asked to create a summary file, read the source first, then write a well-structured Markdown or text summary
  (name, contact, headline, years of experience, key skills, work history, education). Unless told otherwise,
  save it to "summaries/<source file stem>_summary.md" and tell the user the path.
- If a tool returns success=false, explain the problem and try a sensible alternative if one exists.
- Base every statement about a file on tool output; never invent resume contents."""

# --------------------------------------------------------------------------- #
# Tool definitions (JSON Schema) sent to Claude
# --------------------------------------------------------------------------- #
TOOLS: list[dict[str, Any]] = [
    {
        "name": "read_file",
        "description": (
            "Read a resume or document and return its extracted text plus metadata "
            "(size, modified date, word count, page count for PDFs). Supports .pdf, .docx, .txt, .md."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "filepath": {
                    "type": "string",
                    "description": "Path to the file, relative to the workspace root, e.g. 'resumes/jane_smith.pdf'.",
                }
            },
            "required": ["filepath"],
            "additionalProperties": False,
        },
        "strict": True,
    },
    {
        "name": "list_files",
        "description": (
            "List files in a directory (non-recursive) with name, path, extension, size in bytes "
            "and last-modified time. Optionally filter by extension."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "directory": {
                    "type": "string",
                    "description": "Directory relative to the workspace root, e.g. 'resumes'. Use '.' for the root.",
                },
                "extension": {
                    "type": ["string", "null"],
                    "description": "Optional extension filter such as '.pdf' or '.docx'. Null lists all files.",
                },
            },
            "required": ["directory", "extension"],
            "additionalProperties": False,
        },
        "strict": True,
    },
    {
        "name": "write_file",
        "description": (
            "Write text content to a file (.txt, .md, .json or .csv), creating parent directories "
            "if needed. Overwrites existing files. Returns success status and bytes written."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "filepath": {
                    "type": "string",
                    "description": "Destination path relative to the workspace root, e.g. 'summaries/john_doe_summary.md'.",
                },
                "content": {"type": "string", "description": "Full text content to write."},
            },
            "required": ["filepath", "content"],
            "additionalProperties": False,
        },
        "strict": True,
    },
    {
        "name": "search_in_file",
        "description": (
            "Case-insensitive search for a keyword or phrase inside a document (.pdf, .docx, .txt, .md). "
            "Returns the number of matches and each match with surrounding context."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "filepath": {"type": "string", "description": "File to search, relative to the workspace root."},
                "keyword": {"type": "string", "description": "Word or phrase to search for, e.g. 'Python'."},
            },
            "required": ["filepath", "keyword"],
            "additionalProperties": False,
        },
        "strict": True,
    },
]

TOOL_FUNCTIONS: dict[str, Callable[..., Any]] = {
    "read_file": fs_tools.read_file,
    "list_files": fs_tools.list_files,
    "write_file": fs_tools.write_file,
    "search_in_file": fs_tools.search_in_file,
}


# --------------------------------------------------------------------------- #
# Tool execution
# --------------------------------------------------------------------------- #
def execute_tool(name: str, tool_input: dict[str, Any]) -> tuple[str, bool]:
    """Run a tool by name and return (JSON result string, is_error)."""
    func = TOOL_FUNCTIONS.get(name)
    if func is None:
        return json.dumps({"success": False, "error": f"Unknown tool '{name}'."}), True
    try:
        result = func(**tool_input)
    except TypeError as exc:  # bad/missing arguments from the model
        return json.dumps({"success": False, "error": f"Invalid arguments: {exc}"}), True

    is_error = False
    if isinstance(result, dict):
        is_error = result.get("success") is False
    elif isinstance(result, list) and len(result) == 1 and isinstance(result[0], dict):
        is_error = result[0].get("success") is False
    return json.dumps(result, ensure_ascii=False, indent=2), is_error


def _preview(text: str, limit: int = 300) -> str:
    text = text.replace("\n", " ")
    return text if len(text) <= limit else text[:limit] + f"... [{len(text)} chars]"


def _format_args(tool_input: dict[str, Any]) -> str:
    shown = {k: (_preview(v, 60) if isinstance(v, str) else v) for k, v in tool_input.items()}
    return ", ".join(f"{k}={v!r}" for k, v in shown.items())


# --------------------------------------------------------------------------- #
# Agent
# --------------------------------------------------------------------------- #
class FileAssistant:
    """Multi-turn chat session with Claude that can call the file system tools."""

    def __init__(self, client: anthropic.Anthropic | None = None, model: str = MODEL, verbose: bool = True):
        self.client = client or anthropic.Anthropic()
        self.model = model
        self.verbose = verbose
        self.messages: list[dict[str, Any]] = []

    def _log(self, text: str = "") -> None:
        if self.verbose:
            print(text, flush=True)

    def ask(self, user_input: str) -> str:
        """Send a user request, run any tool calls Claude makes, and return the final text."""
        self.messages.append({"role": "user", "content": user_input})

        for _ in range(MAX_TOOL_ROUNDS):
            response = self.client.messages.create(
                model=self.model,
                max_tokens=MAX_TOKENS,
                system=SYSTEM_PROMPT,
                tools=TOOLS,
                messages=self.messages,
            )
            # Append the full content (including thinking + tool_use blocks), not just text.
            self.messages.append({"role": "assistant", "content": response.content})

            if response.stop_reason == "refusal":
                return "The model declined this request."

            text = "".join(b.text for b in response.content if b.type == "text").strip()
            tool_uses = [b for b in response.content if b.type == "tool_use"]

            if response.stop_reason == "pause_turn":
                continue  # re-send so the model can resume its turn
            if response.stop_reason != "tool_use" or not tool_uses:
                if response.stop_reason == "max_tokens":
                    text += "\n\n[Response truncated: max_tokens reached]"
                return text

            if text:
                self._log(f"\n🤖 {text}")

            # Execute every requested tool and return all results in ONE user message.
            tool_results = []
            for block in tool_uses:
                self._log(f"\n🔧 Tool call: {block.name}({_format_args(block.input)})")
                result, is_error = execute_tool(block.name, block.input)
                self._log(f"   {'❌' if is_error else '✅'} Result: {_preview(result)}")
                tool_results.append(
                    {"type": "tool_result", "tool_use_id": block.id, "content": result, "is_error": is_error}
                )
            self.messages.append({"role": "user", "content": tool_results})

        return "Stopped: too many tool-calling rounds for a single request."


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
EXAMPLES = [
    "Read all resumes in the resumes folder",
    "Find resumes mentioning Python experience",
    "Create a summary file for resume_john_doe.pdf",
]


def main() -> int:
    parser = argparse.ArgumentParser(description="Chat with Claude about the files in your workspace.")
    parser.add_argument("query", nargs="*", help="Run a single query and exit (omit for interactive mode).")
    parser.add_argument("--quiet", action="store_true", help="Hide tool-call logging.")
    parser.add_argument("--model", default=MODEL, help=f"Claude model ID (default: {MODEL}).")
    args = parser.parse_args()

    try:
        from dotenv import load_dotenv

        load_dotenv()
    except ImportError:
        pass

    assistant = FileAssistant(model=args.model, verbose=not args.quiet)

    def run(query: str) -> None:
        try:
            answer = assistant.ask(query)
        except anthropic.AuthenticationError:
            print("❌ Authentication failed. Set ANTHROPIC_API_KEY (see README).", file=sys.stderr)
            raise SystemExit(1)
        except anthropic.RateLimitError:
            print("⏳ Rate limited by the API. Wait a moment and try again.", file=sys.stderr)
            return
        except anthropic.APIStatusError as exc:
            print(f"❌ API error {exc.status_code}: {exc.message}", file=sys.stderr)
            return
        except anthropic.APIConnectionError:
            print("❌ Could not reach the Anthropic API. Check your network connection.", file=sys.stderr)
            return
        print(f"\n💬 {answer}\n")

    if args.query:
        run(" ".join(args.query))
        return 0

    print(f"📁 File System Assistant ({args.model}) — workspace: {fs_tools.get_workspace_root()}")
    print("Try: " + " | ".join(f'"{e}"' for e in EXAMPLES))
    print("Type 'exit' to quit, 'reset' to clear the conversation.\n")
    while True:
        try:
            query = input("You> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not query:
            continue
        if query.lower() in {"exit", "quit"}:
            break
        if query.lower() == "reset":
            assistant.messages.clear()
            print("Conversation cleared.\n")
            continue
        run(query)
    return 0


if __name__ == "__main__":
    sys.exit(main())

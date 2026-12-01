# LLM-Powered File System Assistant

A command-line assistant that lets Claude (Anthropic) work with resume files through **function calling / tool use**. You ask in plain English ("Find resumes mentioning Python experience"); Claude decides which file system tools to call, the program runs them locally, and Claude answers from the results.

```
You> Find resumes mentioning Python experience

🔧 Tool call: list_files(directory='resumes', extension=None)
   ✅ Result: [ { "name": "resume_ahmed_hassan.pdf", ... } ]
🔧 Tool call: search_in_file(filepath='resumes/resume_john_doe.pdf', keyword='Python')
🔧 Tool call: search_in_file(filepath='resumes/resume_jane_smith.pdf', keyword='Python')
   ... (one call per resume, issued in parallel)

💬 4 of 8 resumes mention Python: John Doe ("Backend engineer specialising in **Python**..."), ...
```

## Project structure

| Path | Purpose |
|---|---|
| `fs_tools.py` | **Part A.** The four file system tools: `read_file`, `list_files`, `write_file`, `search_in_file` |
| `llm_file_assistant.py` | **Part B.** Tool schemas, the Claude tool-calling loop, and the CLI |
| `resumes/` | 8 dummy resumes (3 PDF, 3 DOCX, 2 TXT). All people and companies are fictional |

## Setup

Requires Python 3.10+.

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

cp .env.example .env               # then put your key in .env
# or: export ANTHROPIC_API_KEY=sk-ant-...
```

Get an API key at https://platform.claude.com/settings/keys.

## Usage

Interactive chat (keeps conversation context between questions):

```bash
python llm_file_assistant.py
```

Single query:

```bash
python llm_file_assistant.py "Read all resumes in the resumes folder"
python llm_file_assistant.py "Find resumes mentioning Python experience"
python llm_file_assistant.py "Create a summary file for resume_john_doe.pdf"
```

Options: `--quiet` hides the tool-call log, `--model <id>` picks a different Claude model (default `claude-opus-5-5`). In interactive mode type `reset` to clear the conversation or `exit` to quit.

More things to try:

- "Which candidates have Kubernetes experience? Save a CSV of name, file and matching line to reports/kubernetes.csv"
- "Compare Jane Smith and Priya Patel for an ML engineering role"
- "List only the DOCX resumes and tell me how big each one is"

### Using the tools directly

```python
from fs_tools import read_file, list_files, write_file, search_in_file

list_files("resumes", ".pdf")                  # -> [{"name", "path", "extension", "size_bytes", "modified"}, ...]
read_file("resumes/resume_john_doe.pdf")       # -> {"success": True, "content": "...", "metadata": {...}}
search_in_file("resumes/resume_john_doe.pdf", "python")
#   -> {"success": True, "match_count": 4, "matches": [{"line_number", "match", "context"}, ...]}
write_file("summaries/john.md", "# John Doe")  # -> {"success": True, "path", "bytes_written", "created", "message"}
```

## How it works

### Part A: the tools (`fs_tools.py`)

| Tool | What it does |
|---|---|
| `read_file(filepath)` | Extracts text from PDF (`pypdf`), DOCX (`python-docx`, including tables, in document order) and TXT/MD. Returns the content plus metadata: size, modified date, word/char count, and page count, title and author when the format has them |
| `list_files(directory, extension=None)` | Lists the files in a folder (not subfolders), sorted by name, with name, path, size and modified time. The extension filter accepts `.pdf`, `pdf` or `PDF` |
| `write_file(filepath, content)` | Writes UTF-8 text, creating parent folders. Reports whether the file was created or overwritten |
| `search_in_file(filepath, keyword)` | Case-insensitive literal search. Each match includes its line number and ~80 characters of context on each side, with the hit in `**bold**` |

**Error handling.** The tools never raise. Every failure (missing file, unsupported or corrupt format, password-protected PDF, bad arguments) comes back as `{"success": false, "error": "..."}`, so the model can read the error and explain it or try something else. `list_files` returns its error inside a one-item list so its return type stays a list.

**Safety.** Because an LLM chooses the arguments, every path is confined to a workspace root (the current directory, or `FS_ASSISTANT_ROOT`). Paths that resolve outside it, such as `../` or absolute paths, are rejected. `write_file` only writes text formats (`.txt`, `.md`, `.json`, `.csv`), so it can't overwrite the PDF/DOCX resumes. Files over 20 MB are not parsed.

### Part B: LLM integration (`llm_file_assistant.py`)

1. Each tool is described to Claude with a name, a description and a JSON Schema (`TOOLS`). `strict: true` makes Claude's arguments always match the schema.
2. The user's message is sent to Claude together with the tool definitions and a system prompt.
3. When Claude replies with `stop_reason == "tool_use"`, the program runs every requested `tool_use` block through `execute_tool` and sends all the results back in one `tool_result` message. Failed tools are marked `is_error: true`.
4. This repeats until Claude gives a final text answer (capped at 25 rounds per request).

Claude often asks for several tools at once, for example one `search_in_file` per resume. The loop handles any number of calls per turn. Conversation history is kept between questions, so follow-ups like "now save that as a file" work.

The default model is `claude-opus-5-5`. API errors (bad key, rate limits, network) are caught and shown as readable messages.

## Demo video script (2–3 min)

1. **(0:00–0:20)** Show the repo layout and the `resumes/` folder with mixed PDF/DOCX/TXT files.
2. **(0:20–0:40)** Briefly show `fs_tools.py` tool signatures and the `TOOLS` schemas in `llm_file_assistant.py`.
3. **(0:40–1:10)** Run `python llm_file_assistant.py` → *"Read all resumes in the resumes folder"* and point out the `list_files` call and then the parallel `read_file` calls.
4. **(1:10–1:40)** *"Find resumes mentioning Python experience"*: point out the `search_in_file` calls and the context snippets in the answer.
5. **(1:40–2:20)** *"Create a summary file for resume_john_doe.pdf"*: `list_files` → `read_file` → `write_file`, then `cat summaries/resume_john_doe_summary.md`.
6. **(2:20–2:45)** Error handling: *"Read resumes/nobody.pdf"* or *"Read ../../etc/hosts"*. Show the tool returning `success: false` and the model explaining it.

"""File system tools for an LLM-powered resume assistant.

Each public function is designed to be exposed to an LLM as a "tool": it takes
simple JSON-serialisable arguments, never raises, and always returns a
JSON-serialisable structure with a ``success`` flag so the model can reason
about failures instead of the program crashing.

Tools
-----
- read_file(filepath)                    -> dict
- list_files(directory, extension=None)  -> list
- write_file(filepath, content)          -> dict
- search_in_file(filepath, keyword)      -> dict

Supported document formats for reading/searching: .pdf, .docx, .txt, .md

Sandboxing
----------
All paths are resolved relative to a *workspace root* (the current working
directory by default, or the ``FS_ASSISTANT_ROOT`` environment variable).
Any path that resolves outside that root is rejected, so the LLM cannot read
or overwrite arbitrary files on the machine.
"""

from __future__ import annotations

import os
import re
from datetime import datetime
from pathlib import Path
from typing import Any

SUPPORTED_READ_EXTENSIONS = {".pdf", ".docx", ".txt", ".md"}
WRITABLE_EXTENSIONS = {".txt", ".md", ".json", ".csv"}
MAX_FILE_BYTES = 20 * 1024 * 1024  # refuse to parse anything larger than 20 MB
DEFAULT_CONTEXT_CHARS = 80  # characters of context shown on each side of a match


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def get_workspace_root() -> Path:
    """Return the directory all tool paths are confined to."""
    return Path(os.environ.get("FS_ASSISTANT_ROOT", os.getcwd())).resolve()


def _resolve_safe_path(path: str) -> Path:
    """Resolve ``path`` against the workspace root and ensure it stays inside it.

    Raises:
        ValueError: if the path is empty or escapes the workspace root.
    """
    if not path or not str(path).strip():
        raise ValueError("Path must be a non-empty string.")

    root = get_workspace_root()
    candidate = Path(path).expanduser()
    if not candidate.is_absolute():
        candidate = root / candidate
    resolved = candidate.resolve()

    if resolved != root and root not in resolved.parents:
        raise ValueError(f"Access denied: '{path}' is outside the workspace root '{root}'.")
    return resolved


def _relative(path: Path) -> str:
    """Display a path relative to the workspace root when possible."""
    try:
        return str(path.relative_to(get_workspace_root()))
    except ValueError:
        return str(path)


def _error(message: str, **extra: Any) -> dict:
    return {"success": False, "error": message, **extra}


def _normalise_whitespace(text: str) -> str:
    """Collapse runs of spaces/tabs and excessive blank lines left by extractors."""
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n\s*\n\s*\n+", "\n\n", text)
    return text.strip()


def _extract_pdf(path: Path) -> tuple[str, dict]:
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    if reader.is_encrypted:
        # Many "encrypted" PDFs use an empty user password; try that first.
        if not reader.decrypt(""):
            raise ValueError("PDF is password-protected.")
    pages = [page.extract_text() or "" for page in reader.pages]
    meta = {"page_count": len(reader.pages)}
    if reader.metadata:
        if reader.metadata.title:
            meta["title"] = str(reader.metadata.title)
        if reader.metadata.author:
            meta["author"] = str(reader.metadata.author)
    return "\n\n".join(pages), meta


def _extract_docx(path: Path) -> tuple[str, dict]:
    import docx

    from docx.table import Table
    from docx.text.paragraph import Paragraph

    document = docx.Document(str(path))
    parts = []
    # Walk the body in document order so tables (often used for skills or
    # experience in resumes) appear where they belong, not appended at the end.
    for item in document.iter_inner_content():
        if isinstance(item, Paragraph):
            parts.append(item.text)
        elif isinstance(item, Table):
            for row in item.rows:
                cells = [cell.text.strip() for cell in row.cells if cell.text.strip()]
                if cells:
                    parts.append(" | ".join(cells))
    meta = {"paragraph_count": len(document.paragraphs), "table_count": len(document.tables)}
    props = document.core_properties
    if props.title:
        meta["title"] = props.title
    if props.author:
        meta["author"] = props.author
    return "\n".join(parts), meta


def _extract_text(path: Path) -> tuple[str, dict]:
    for encoding in ("utf-8", "utf-8-sig", "latin-1"):
        try:
            return path.read_text(encoding=encoding), {"encoding": encoding}
        except UnicodeDecodeError:
            continue
    raise ValueError("Unable to decode text file.")


_EXTRACTORS = {
    ".pdf": _extract_pdf,
    ".docx": _extract_docx,
    ".txt": _extract_text,
    ".md": _extract_text,
}


def _load_document(path: Path) -> tuple[str, dict]:
    """Extract text and format-specific metadata from a supported document."""
    extractor = _EXTRACTORS.get(path.suffix.lower())
    if extractor is None:
        raise ValueError(
            f"Unsupported file type '{path.suffix}'. "
            f"Supported: {', '.join(sorted(SUPPORTED_READ_EXTENSIONS))}"
        )
    text, meta = extractor(path)
    return _normalise_whitespace(text), meta


def _file_metadata(path: Path) -> dict:
    stat = path.stat()
    return {
        "name": path.name,
        "path": _relative(path),
        "extension": path.suffix.lower(),
        "size_bytes": stat.st_size,
        "modified": datetime.fromtimestamp(stat.st_mtime).isoformat(timespec="seconds"),
    }


def _validate_readable_file(filepath: str) -> Path:
    path = _resolve_safe_path(filepath)
    if not path.exists():
        raise FileNotFoundError(f"File not found: '{filepath}'.")
    if not path.is_file():
        raise ValueError(f"'{filepath}' is not a file.")
    if path.stat().st_size > MAX_FILE_BYTES:
        raise ValueError(f"File is too large (> {MAX_FILE_BYTES // (1024 * 1024)} MB).")
    return path


# --------------------------------------------------------------------------- #
# Tools
# --------------------------------------------------------------------------- #
def read_file(filepath: str) -> dict:
    """Read a resume/document and return its text content plus metadata.

    Args:
        filepath: Path to a .pdf, .docx, .txt or .md file (relative to the
            workspace root, or absolute inside it).

    Returns:
        On success::

            {"success": True, "content": "...", "metadata": {
                "name", "path", "extension", "size_bytes", "modified",
                "word_count", "char_count", ...format-specific keys}}

        On failure::

            {"success": False, "error": "...", "filepath": "..."}
    """
    try:
        path = _validate_readable_file(filepath)
        content, format_meta = _load_document(path)
    except Exception as exc:  # noqa: BLE001 - tools must never raise
        return _error(str(exc) or exc.__class__.__name__, filepath=filepath)

    metadata = _file_metadata(path)
    metadata.update(format_meta)
    metadata["word_count"] = len(content.split())
    metadata["char_count"] = len(content)
    if not content:
        metadata["warning"] = "No extractable text (the file may be empty or a scanned image)."
    return {"success": True, "content": content, "metadata": metadata}


def list_files(directory: str = ".", extension: str | None = None) -> list:
    """List files in a directory (non-recursive), optionally filtered by extension.

    Args:
        directory: Directory to list (relative to the workspace root).
        extension: Optional filter such as ".pdf" or "pdf" (case-insensitive).

    Returns:
        A list of ``{"name", "path", "extension", "size_bytes", "modified"}``
        dicts sorted by name. On failure, a single-element list containing
        ``{"success": False, "error": "..."}`` so the return type stays a list.
    """
    try:
        path = _resolve_safe_path(directory or ".")
        if not path.exists():
            raise FileNotFoundError(f"Directory not found: '{directory}'.")
        if not path.is_dir():
            raise NotADirectoryError(f"'{directory}' is not a directory.")

        wanted = None
        if extension:
            wanted = extension.lower().strip()
            if not wanted.startswith("."):
                wanted = "." + wanted

        files = [
            _file_metadata(entry)
            for entry in path.iterdir()
            if entry.is_file()
            and not entry.name.startswith(".")
            and (wanted is None or entry.suffix.lower() == wanted)
        ]
        return sorted(files, key=lambda f: f["name"].lower())
    except Exception as exc:  # noqa: BLE001
        return [_error(str(exc) or exc.__class__.__name__, directory=directory)]


def write_file(filepath: str, content: str) -> dict:
    """Write text content to a file, creating parent directories as needed.

    Existing files are overwritten. Only text formats (.txt, .md, .json, .csv)
    may be written, so the model cannot clobber binary resumes.

    Returns:
        ``{"success": True, "path", "bytes_written", "created", "message"}`` or
        ``{"success": False, "error", "filepath"}``.
    """
    try:
        if not isinstance(content, str):
            raise TypeError("Content must be a string.")
        path = _resolve_safe_path(filepath)
        if path.suffix.lower() not in WRITABLE_EXTENSIONS:
            raise ValueError(
                f"Refusing to write '{path.suffix or '(no extension)'}' files. "
                f"Allowed: {', '.join(sorted(WRITABLE_EXTENSIONS))}"
            )
        if path.exists() and path.is_dir():
            raise IsADirectoryError(f"'{filepath}' is a directory.")

        existed = path.exists()
        path.parent.mkdir(parents=True, exist_ok=True)
        data = content.encode("utf-8")
        path.write_bytes(data)
    except Exception as exc:  # noqa: BLE001
        return _error(str(exc) or exc.__class__.__name__, filepath=filepath)

    return {
        "success": True,
        "path": _relative(path),
        "bytes_written": len(data),
        "created": not existed,
        "message": f"{'Overwrote' if existed else 'Created'} {_relative(path)}",
    }


def search_in_file(filepath: str, keyword: str, context_chars: int = DEFAULT_CONTEXT_CHARS) -> dict:
    """Case-insensitive keyword search with surrounding context.

    Args:
        filepath: Document to search (.pdf, .docx, .txt, .md).
        keyword: Word or phrase to look for (matched literally, case-insensitive).
        context_chars: Characters of context to include on each side of a match.

    Returns:
        ``{"success": True, "filepath", "keyword", "match_count", "matches": [
            {"line_number", "match", "context"}]}``
        where ``context`` marks the hit like ``...know **Python** and...``.
    """
    try:
        if not keyword or not keyword.strip():
            raise ValueError("Keyword must be a non-empty string.")
        path = _validate_readable_file(filepath)
        content, _ = _load_document(path)
    except Exception as exc:  # noqa: BLE001
        return _error(str(exc) or exc.__class__.__name__, filepath=filepath, keyword=keyword)

    context_chars = max(0, int(context_chars))
    pattern = re.compile(re.escape(keyword.strip()), re.IGNORECASE)
    matches = []
    for m in pattern.finditer(content):
        start, end = m.start(), m.end()
        left = max(0, start - context_chars)
        right = min(len(content), end + context_chars)
        snippet = (
            ("..." if left > 0 else "")
            + content[left:start]
            + f"**{content[start:end]}**"
            + content[end:right]
            + ("..." if right < len(content) else "")
        )
        matches.append(
            {
                "line_number": content.count("\n", 0, start) + 1,
                "match": content[start:end],
                "context": " ".join(snippet.split()),  # flatten newlines for readability
            }
        )

    return {
        "success": True,
        "filepath": _relative(path),
        "keyword": keyword,
        "match_count": len(matches),
        "matches": matches,
    }


__all__ = ["read_file", "list_files", "write_file", "search_in_file", "get_workspace_root"]

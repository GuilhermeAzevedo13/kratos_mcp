"""Token estimation (tiktoken with fallback) and output truncation helpers."""

from __future__ import annotations

try:
    import tiktoken

    _ENCODING = tiktoken.get_encoding("o200k_base")
except Exception:
    _ENCODING = None


def estimate_tokens(text: str) -> int:
    """Count tokens using tiktoken (o200k_base) with a conservative fallback (~3 chars/token)."""
    if not text:
        return 0
    if _ENCODING is not None:
        return max(1, len(_ENCODING.encode(text, disallowed_special=())))
    return max(1, len(text) // 3)


def truncate_text(text: str, max_chars: int = 8000) -> tuple[str, bool]:
    """Truncate text cleanly at a line boundary if it exceeds max_chars."""
    if len(text) <= max_chars:
        return text, False
    cut = text[:max_chars]
    last_nl = cut.rfind("\n")
    if last_nl > max_chars // 2:
        cut = cut[:last_nl]
    return f"{cut}\n... [truncated at {len(cut)}/{len(text)} chars; narrow query or line range]", True


def truncate_line(line: str, max_chars: int = 180) -> str:
    """Cap a single line to prevent minified/long lines from bloating context."""
    stripped = line.rstrip("\r\n")
    if len(stripped) <= max_chars:
        return stripped
    return f"{stripped[:max_chars]}..."

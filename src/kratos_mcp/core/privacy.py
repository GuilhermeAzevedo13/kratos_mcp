"""Privacy & DLP guard: blocks sensitive files and redacts secrets before external LLM calls."""

from __future__ import annotations

import fnmatch
import re
from pathlib import Path

SENSITIVE_ALLOWLIST = frozenset({".env.example", ".env.sample", ".env.template"})

SENSITIVE_PATTERNS = (
    ".env",
    ".env.*",
    "*.pem",
    "*.key",
    "*.p12",
    "*.pfx",
    "id_rsa*",
    "id_ed25519*",
    "auth.json",
    "*secret*",
    "*credential*",
    "*.sqlite*",
)

_REDACTION_RULES: list[tuple[re.Pattern[str], str]] = [
    # Private key blocks
    (
        re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z0-9 ]*PRIVATE KEY-----"),
        "[REDACTED_PRIVATE_KEY]",
    ),
    # Database / broker URLs with embedded credentials
    (
        re.compile(r"\b((?:postgres|postgresql|mysql|mongodb(?:\+srv)?|redis|amqp)://)[^\s:@/]+:[^\s@/]+@"),
        r"\1[REDACTED_CREDS]@",
    ),
    # Bearer tokens & JWTs
    (re.compile(r"\bBearer\s+[A-Za-z0-9\-._~+/]+=*", re.IGNORECASE), "Bearer [REDACTED_TOKEN]"),
    (re.compile(r"\beyJ[A-Za-z0-9_-]{8,}\.eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}"), "[REDACTED_JWT]"),
    # Well-known API key prefixes
    (re.compile(r"\b(sk-[A-Za-z0-9_-]{16,}|gh[pousr]_[A-Za-z0-9]{20,}|AIza[0-9A-Za-z_-]{25,}|AKIA[0-9A-Z]{16}|xox[baprs]-[A-Za-z0-9-]{10,})"), "[REDACTED_API_KEY]"),
    # Generic env/json assignments for secrets
    (
        re.compile(
            r"(?i)\b(api[_-]?key|secret|password|passwd|pwd|access[_-]?token|refresh[_-]?token|private[_-]?key|client[_-]?secret)\b(\s*[:=]\s*[\"']?)([^\s\"',;}{]{6,})([\"']?)"
        ),
        r"\1\2[REDACTED]\4",
    ),
]


def is_sensitive_path(path: str | Path) -> bool:
    """Return True if path points to a sensitive file such as .env, keys, or credentials."""
    p = Path(path)
    name = p.name.lower()
    if name in SENSITIVE_ALLOWLIST:
        return False
    for part in (name, *(part.lower() for part in p.parts)):
        for pattern in SENSITIVE_PATTERNS:
            if fnmatch.fnmatch(part, pattern):
                return True
    return False


def redact_text(text: str) -> tuple[str, int]:
    """Scrub secrets, tokens, and connection strings from text. Returns (clean_text, count)."""
    if not text:
        return text, 0
    total = 0
    out = text
    for pattern, repl in _REDACTION_RULES:
        out, n = pattern.subn(repl, out)
        total += n
    from kratos_mcp.core.local_models import get_local_registry

    registry = get_local_registry()
    if registry.is_available("ner_guard"):
        threshold = registry.get_threshold("ner_guard")
        spans = registry.predict_tokens("ner_guard", out)
        replacements = sorted(
            (
                (span.get("start", span.get("start_char", -1)), span.get("end", span.get("end_char", -1)))
                for span in spans
                if span.get("label") in {"SECRET_CTX", "PII_CTX"}
                and span.get("score", 0) >= threshold
            ),
            reverse=True,
        )
        last_start = len(out) + 1
        for start, end in replacements:
            if not isinstance(start, int) or not isinstance(end, int) or start < 0 or end <= start or end > last_start:
                continue
            out = out[:start] + "[REDACTED_LOCAL_DLP]" + out[end:]
            total += 1
            last_start = start
    return out, total


_UNSAFE_CMD_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\brm\s+-[a-zA-Z]*r[a-zA-Z]*f|\brm\s+-[a-zA-Z]*f[a-zA-Z]*r"), "destructive rm"),
    (re.compile(r"\b(mkfs|dd\s+if=|shutdown|reboot|halt)\b", re.IGNORECASE), "system command"),
    (re.compile(r"\bsudo\b"), "privilege escalation"),
    (re.compile(r"\bgit\s+(push\s+.*--force|push\s+-f|reset\s+--hard)\b", re.IGNORECASE), "destructive git"),
    (re.compile(r"\b(curl|wget)\b[^|]*\|\s*(ba)?sh\b", re.IGNORECASE), "remote pipe to shell"),
    (re.compile(r"\b(printenv|cat\s+[^\n]*\.env)\b", re.IGNORECASE), "env/secret exfiltration"),
    (re.compile(r"\b(drop\s+table|truncate\s+table)\b", re.IGNORECASE), "destructive sql"),
    (re.compile(r"\brailway\s+(?:up|deploy|redeploy|restart|down|delete|remove|variables|ssh|shell|run|login|logout|link|unlink|init|add|domain|volume)\b", re.IGNORECASE), "mutating or secret-exposing railway command"),
)

_INJECTION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"(?i)\b(ignore|disregard|forget)\s+(all\s+|any\s+)?(previous|prior|above)\s+instructions?\b"),
    re.compile(r"(?i)\b(ignore|desconsidere|esque[cç]a)\s+(todas\s+|quaisquer\s+)?(as\s+)?instru[cç][oõ]es\s+(anteriores|pr[eé]vias|acima)\b"),
    re.compile(r"<\|(?:im_start|im_end|system|assistant|user)\|>"),
)


def is_unsafe_command(cmd: str) -> str | None:
    """Return reason string if a shell command is destructive or exfiltrates secrets, else None."""
    for pattern, reason in _UNSAFE_CMD_PATTERNS:
        if pattern.search(cmd):
            return reason
    return None


def sanitize_prompt_injection(text: str) -> tuple[str, int]:
    """Neutralize common indirect prompt-injection markers inside external files/logs."""
    if not text:
        return text, 0
    total = 0
    out = text
    for pattern in _INJECTION_PATTERNS:
        out, n = pattern.subn("[FILTERED_INJECTION]", out)
        total += n
    from kratos_mcp.core.local_models import get_local_registry

    registry = get_local_registry()
    if registry.is_available("injection_guard"):
        label, conf = registry.predict_sequence("injection_guard", out)
        if label == "INJECTION" and conf >= registry.get_threshold("injection_guard"):
            return "[FILTERED_INJECTION]", total + 1
    return out, total

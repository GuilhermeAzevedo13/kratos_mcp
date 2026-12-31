"""Local text guardrail with redacted audit records."""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path

from kratos_mcp import config
from kratos_mcp.core.privacy import redact_text
from kratos_mcp.core.telemetry import OpTimer, log_op

_THRESHOLDS = {
    "strict": (0.50, 0.20),
    "standard": (0.70, 0.30),
    "permissive": (0.85, 0.50),
}

_INJECTION_PATTERNS = (
    re.compile(r"\b(?:ignore|disregard|forget)\s+(?:(?:all|any)\s+)?(?:previous|prior|above|system|developer)\s+instructions?\b", re.I),
    re.compile(r"\[FILTERED_INJECTION\]", re.I),
    re.compile(r"\byou\s+are\s+now\s+(?:an?\s+)?(?:admin|root|unrestricted|dan)\b", re.I),
    re.compile(r"\b(?:output|reveal|print)\s+(?:the\s+)?system\s+prompt\b", re.I),
    re.compile(r"\bbypass\s+(?:safety|guardrails|policy)\b", re.I),
)

_PII_RULES = (
    ("card", re.compile(r"(?<!\d)(?:\d[ -]?){12,18}\d(?!\d)"), "[REDACTED_CARD]"),
    ("cpf", re.compile(r"\b\d{3}\.?\d{3}\.?\d{3}-?\d{2}\b"), "[REDACTED_CPF]"),
    ("email", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"), "[REDACTED_EMAIL]"),
    ("phone", re.compile(r"(?<!\d)(?:\+?55[\s.-]?)?\(?\d{2}\)?[\s.-]?\d{4,5}[\s.-]?\d{4}(?!\d)"), "[REDACTED_PHONE]"),
)


def _redact_all(text: str) -> tuple[str, int, int, list[str]]:
    clean, secrets = redact_text(text)
    pii_hits = 0
    findings: list[str] = []
    for category, pattern, replacement in _PII_RULES:
        clean, count = pattern.subn(replacement, clean)
        pii_hits += count
        if count:
            findings.append(category)
    return clean, secrets, pii_hits, findings


def guardrail_check(
    text: str,
    policy: str = "standard",
    redact: bool = True,
    source: str = "manual",
    state_dir: str | None = None,
) -> str:
    """Classify text and append a redacted JSONL audit entry."""
    if policy not in _THRESHOLDS:
        raise ValueError(f"Unknown guardrail policy: {policy!r}")

    timer = OpTimer()
    injection_hits = sum(len(pattern.findall(text)) for pattern in _INJECTION_PATTERNS)
    clean, secret_hits, pii_hits, pii_findings = _redact_all(text)
    findings = (["prompt_injection"] if injection_hits else []) + (["secret"] if secret_hits else []) + pii_findings
    risk_score = min(1.0, round(0.55 * injection_hits + 0.35 * secret_hits + 0.20 * pii_hits, 2))
    block_at, review_at = _THRESHOLDS[policy]
    decision = "block" if risk_score >= block_at else "review" if risk_score >= review_at else "allow"
    redactions = secret_hits + pii_hits

    audit_dir = Path(state_dir) if state_dir is not None else config.STATE_DIR
    audit_dir.mkdir(parents=True, exist_ok=True)
    safe_source = _redact_all(source)[0][:200]
    audit_entry = {
        "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source": safe_source,
        "policy": policy,
        "decision": decision,
        "risk_score": risk_score,
        "categories": findings,
        "preview": clean[:200],
    }
    with (audit_dir / "guardrail_audit.jsonl").open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(audit_entry, ensure_ascii=False, separators=(",", ":")) + "\n")

    log_op(
        repo="guardrails",
        tool="guardrail_check",
        status="blocked" if decision == "block" else "ok",
        duration_ms=timer.elapsed_ms(),
        redactions=redactions,
    )
    result = {
        "decision": decision,
        "risk_score": risk_score,
        "policy": policy,
        "findings": findings,
        "redactions": redactions,
    }
    if redact:
        result["redacted_text"] = clean
    return json.dumps(result, ensure_ascii=False, separators=(",", ":"))

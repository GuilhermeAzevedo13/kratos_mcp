"""Observability & self-audit tool using ops.jsonl and free LLMs."""

from __future__ import annotations

import json
from pathlib import Path

from kratos_mcp.config import resolve_repo_root
from kratos_mcp.core.budget import estimate_tokens, truncate_text
from kratos_mcp.core.codex_usage import read_codex_usage
from kratos_mcp.core.privacy import redact_text
from kratos_mcp.core.quota import QuotaGovernor
from kratos_mcp.core.telemetry import OpTimer, log_op, read_recent_ops, summarize_ops_stats
from kratos_mcp.tools.offload import call_free_llm


def _provider_budget_alerts(quota: dict) -> list[str]:
    alerts: list[str] = []
    for name, usage in quota.items():
        if not usage.get("configured"):
            continue
        for label, used_key, safe_key in (
            ("TPM", "used_tpm_1m", "safe_tpm"),
            ("RPM", "used_rpm_1m", "safe_rpm"),
            ("RPD", "used_rpd", "safe_rpd"),
        ):
            used, safe = usage.get(used_key, 0), usage.get(safe_key, 0)
            if safe and used / safe > 0.8:
                alerts.append(f"ALERT (>80%): {name} {label} {used}/{safe} ({used / safe:.0%})")
    return alerts


def ops_diagnose(limit_issues: int = 25, use_free_ai: bool = True) -> str:
    """Analyze recent MCP operation stats and failures, optionally using a free LLM for fixes."""
    timer = OpTimer()
    stats = summarize_ops_stats(limit=200)
    issues = read_recent_ops(limit=max(1, min(limit_issues, 50)), only_issues=True)
    quota = QuotaGovernor().get_status()
    codex = read_codex_usage()

    lines = [
        "=== Kratos MCP Observability ===",
        f"Total ops: {stats['total_ops']} | OK: {stats['ok']} | Issues: {stats['issues']} | Est. tokens saved: {stats['tokens_saved_est']}",
    ]
    if stats.get("by_tool"):
        top_calls = sorted(stats["by_tool"].items(), key=lambda kv: kv[1]["calls"], reverse=True)[:5]
        calls_str = ", ".join(f"{name}={d['calls']}" for name, d in top_calls)
        lines.append(f"Top tool calls: {calls_str}")
    latency = ", ".join(
        f"{name}={data['p95_ms']}ms"
        for name, data in sorted(stats.get("by_provider", {}).items(), key=lambda item: item[1]["calls"], reverse=True)[:5]
    ) or "n/a"
    lines.append(f"Provider latency (p95): {latency} | Fallback rate: {stats.get('fallback_rate_pct', 0):.1f}%")
    if stats.get("friction_loops"):
        loops_str = ", ".join(f"{f['target']}({f['count']}x)" for f in stats["friction_loops"])
        lines.append(f"Friction loops (3+ non-ok): {loops_str}")
    if codex.get("available"):
        models_str = ", ".join(f"{m}={t}" for m, t in codex.get("by_model", {}).items()) or "n/a"
        lines.append(
            f"Codex (OpenAI, last {codex['sessions_scanned']} sessions): "
            f"total={codex['total_tokens']} tok (in={codex['input_tokens']}, cached={codex['cached_input_tokens']}, out={codex['output_tokens']}) | models: {models_str}"
        )
    else:
        lines.append(f"Codex (OpenAI): unavailable ({codex.get('reason', 'unknown')})")

    lines.extend([
        "",
        "Quota status (configured providers):",
    ])
    for name, q in quota.items():
        if q["configured"]:
            lines.append(
                f"- {name} ({q['model']}): {q['free_pct']}% free | 1m={q['used_tpm_1m']}/{q['safe_tpm']} tok "
                f"({q['used_rpm_1m']}/{q['safe_rpm']} req) | day={q['used_rpd']}/{q['safe_rpd']} req"
            )
    alerts = _provider_budget_alerts(quota)
    if alerts:
        lines.extend(["", "budget_alerts:", *alerts, f"Est. tokens saved: {stats['tokens_saved_est']}"])

    provider = "local"
    if issues:
        clean_issues, _ = redact_text(json.dumps(issues, ensure_ascii=False, indent=1))
        if use_free_ai:
            prompt = (
                "Analyze these sanitized MCP tool operation failures/truncations/empty results. "
                "Identify root causes and concrete fixes (max 8 bullet points):\n\n"
                f"{clean_issues[:16000]}"
            )
            ai_diag, provider = call_free_llm(prompt, allow_training=True, task_type="reasoning")
            if ai_diag:
                lines.extend(["", f"=== Free AI Diagnosis ({provider}) ===", ai_diag])
            else:
                lines.extend(["", "=== Recent Issues (local) ===", clean_issues[:2500]])
        else:
            lines.extend(["", "=== Recent Issues (local) ===", clean_issues[:2500]])
    else:
        lines.append("\nNo recent errors/issues recorded.")

    out, _ = truncate_text("\n".join(lines), max_chars=5000)
    log_op(
        repo="kratos-mcp",
        tool="ops_diagnose",
        status="ok",
        duration_ms=timer.elapsed_ms(),
        provider=provider,
        returned_chars=len(out),
    )
    return out


def harness_budget(repo_path: str | None = None, include_global: bool = True) -> str:
    """Audit always-on agent context files (AGENTS.md, CLAUDE.md, .codex/*) against 18KB/file & 20k-token budget."""
    timer = OpTimer()
    root = resolve_repo_root(repo_path)
    candidates: list[tuple[str, Path]] = [
        ("AGENTS.md", root / "AGENTS.md"),
        ("CLAUDE.md", root / "CLAUDE.md"),
        (".cursorrules", root / ".cursorrules"),
        (".codex/AGENTS.md", root / ".codex" / "AGENTS.md"),
        (".codex/config.toml", root / ".codex" / "config.toml"),
    ]
    agents_dir = root / ".codex" / "agents"
    if agents_dir.is_dir():
        for toml in sorted(agents_dir.glob("*.toml")):
            candidates.append((f".codex/agents/{toml.name}", toml))
    if include_global:
        home = Path.home()
        candidates.extend([
            ("~/.codex/AGENTS.md", home / ".codex" / "AGENTS.md"),
            ("~/.claude/CLAUDE.md", home / ".claude" / "CLAUDE.md"),
        ])

    total_tokens = 0
    lines_out = [f"# Harness Context Budget ({root.name})"]
    for label, fpath in candidates:
        if not fpath.is_file():
            continue
        text = fpath.read_text(encoding="utf-8", errors="ignore")
        size_kb = len(text.encode("utf-8")) / 1024.0
        toks = estimate_tokens(text)
        total_tokens += toks
        flag = " [OVER 24KB]" if size_kb > 24 else (" [WARN >18KB]" if size_kb > 18 else "")
        lines_out.append(f"- `{label}`: {size_kb:.1f} KB (~{toks} tok){flag}")

    status_badge = "OVER BUDGET" if total_tokens > 20_000 else "WITHIN BUDGET"
    lines_out.append(f"\nAlways-On Total: ~{total_tokens} / 20000 tokens [{status_badge}]")
    alerts = _provider_budget_alerts(QuotaGovernor().get_status())
    if total_tokens / 20_000 > 0.8:
        alerts.append(f"ALERT (>80%): session budget {total_tokens}/20000 tokens ({total_tokens / 20_000:.0%})")
    if alerts:
        saved = summarize_ops_stats(limit=200)["tokens_saved_est"]
        lines_out.extend(["", "budget_alerts:", *alerts, f"Est. tokens saved: {saved}"])
    out = "\n".join(lines_out)
    log_op(
        repo=root.name,
        tool="harness_budget",
        status="ok",
        duration_ms=timer.elapsed_ms(),
        returned_chars=len(out),
    )
    return out

"""Kratos MCP stdio server for Codex and other MCP clients."""

from __future__ import annotations

import functools
import json

from mcp.server.mcpserver import MCPServer

from kratos_mcp.cli import pack_prompt
from kratos_mcp.core.codex_usage import read_codex_usage
from kratos_mcp.core.quota import QuotaGovernor
from kratos_mcp.core.telemetry import OpTimer, log_op, summarize_ops_stats
from kratos_mcp.tools.audit import audit_dates, audit_logs
from kratos_mcp.tools.code import (
    code_outline,
    code_read_slice,
    code_search,
    detect_hotspots,
    repo_map,
    repo_overview,
)
from kratos_mcp.tools.compliance import host_security_check, iso27001_verify
from kratos_mcp.tools.documents import doc_extract_structured
from kratos_mcp.tools.graph import graph_query, graph_summary
from kratos_mcp.tools.guardrails import guardrail_check
from kratos_mcp.tools.issues import kratos_issue
from kratos_mcp.tools.linux_library import linux_cmd_library
from kratos_mcp.tools.meetings import meeting_capture
from kratos_mcp.tools.network_monitor import wifi_network_monitor
from kratos_mcp.tools.obsidian import (
    obsidian_capture_idea,
    obsidian_read_section,
    obsidian_reindex_graph,
    obsidian_search,
    obsidian_upsert_note,
    record_lesson,
)
from kratos_mcp.tools.offload import codex_exec, llm_summarize, review_git_diff, run_check, verification_loop
from kratos_mcp.tools.ops import harness_budget, ops_diagnose
from kratos_mcp.tools.railway import railway_prod_logs
from kratos_mcp.tools.study import study_daily_brief, study_edital_plan, study_log_session
from kratos_mcp.tools.workflow import workflow_checkpoint

mcp = MCPServer(
    "kratos-hub",
    instructions=(
        "Token-saving hub: always start with obsidian_search/graph_query/code_search, "
        "then code_outline, and only read exact lines with code_read_slice. Never read whole large files. "
        "Use run_check/verification_loop for lint/build/test and review_git_diff before finishing so raw logs and diffs stay in free LLMs. "
        "After completing a task, save key file paths and architecture decisions via obsidian_upsert_note "
        "(use separate topic files for distinct subjects so the Obsidian vault forms a clean knowledge graph)."
    ),
)

def pack_task(task: str, repo_path: str | None = None, save_to_obsidian: bool = False) -> str:
    """Normalize natural-language task to structured English, gather context, and route FREE_AI vs CODEX."""
    return pack_prompt(task=task, repo_path=repo_path, use_free_ai=True, save_to_obsidian=save_to_obsidian)


def _register_tool(fn):
    """Register an MCP tool and log any unhandled exception to ops.jsonl before re-raising."""
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        timer = OpTimer()
        try:
            return fn(*args, **kwargs)
        except Exception as exc:
            repo_hint = str(kwargs.get("repo_path") or "kratos-mcp")
            log_op(
                repo=repo_hint.rstrip("/").split("/")[-1] or "kratos-mcp",
                tool=fn.__name__,
                status="error",
                duration_ms=timer.elapsed_ms(),
                error=f"{type(exc).__name__}: {str(exc)[:180]}",
            )
            raise

    return mcp.tool()(wrapper)


for _tool_fn in (
    audit_logs,
    audit_dates,
    repo_overview,
    repo_map,
    detect_hotspots,
    code_search,
    code_outline,
    code_read_slice,
    graph_summary,
    graph_query,
    obsidian_search,
    obsidian_read_section,
    obsidian_upsert_note,
    obsidian_capture_idea,
    obsidian_reindex_graph,
    record_lesson,
    llm_summarize,
    run_check,
    verification_loop,
    review_git_diff,
    codex_exec,
    pack_task,
    ops_diagnose,
    harness_budget,
    railway_prod_logs,
    kratos_issue,
    iso27001_verify,
    host_security_check,
    guardrail_check,
    meeting_capture,
    wifi_network_monitor,
    workflow_checkpoint,
    doc_extract_structured,
    study_edital_plan,
    study_log_session,
    study_daily_brief,
    linux_cmd_library,
):
    _register_tool(_tool_fn)


@mcp.resource("kratos://quota")
def resource_quota() -> str:
    """Current free LLM provider quota and remaining headroom (compact YAML-like)."""
    status = QuotaGovernor().get_status()
    lines = ["quota:"]
    for name, q in status.items():
        if q["configured"]:
            lines.append(
                f"  {name}: model={q['model']} free={q['free_pct']}% "
                f"1m={q['used_tpm_1m']}/{q['safe_tpm']}tok day={q['used_rpd']}/{q['safe_rpd']}req"
            )
    return "\n".join(lines)


@mcp.resource("kratos://ops/summary")
def resource_ops_summary() -> str:
    """Summary of kratos-mcp token savings and recent Codex usage (compact YAML-like)."""
    ops = summarize_ops_stats(limit=200)
    codex = read_codex_usage()
    lines = [
        "kratos_ops:",
        f"  total: {ops['total_ops']} ok={ops['ok']} issues={ops['issues']} saved_tok={ops['tokens_saved_est']}",
    ]
    if codex.get("available"):
        lines.append(
            f"codex_usage: total={codex['total_tokens']} in={codex['input_tokens']} "
            f"cached={codex['cached_input_tokens']} out={codex['output_tokens']}"
        )
    else:
        lines.append(f"codex_usage: unavailable ({codex.get('reason', 'unknown')})")
    return "\n".join(lines)


@mcp.resource("kratos://obsidian/{project}")
def resource_obsidian_project(project: str) -> str:
    """Read stored project memory note from Obsidian (Appis/ or Projects/)."""
    for folder in ("Appis", "Projects"):
        content = obsidian_read_section(f"{folder}/{project}.md")
        if not content.startswith("Note not found"):
            return content
    return f"No Obsidian memory note found for project '{project}'."


@mcp.resource("kratos://graph/{project}")
def resource_graph_project(project: str) -> str:
    """Read compact knowledge-graph summary for a project name or path."""
    return graph_summary(project)


@mcp.prompt()
def analyze_before_edit(task: str, repo_path: str = ".") -> str:
    """Structured token-saving analysis prompt before editing code."""
    return (
        f"Use kratos_hub tools (`obsidian_search`, `graph_query`, `code_search`, `code_outline`, `code_read_slice`) "
        f"on `{repo_path}` to analyze this task WITHOUT reading whole files or graph.json.\n"
        f"Present existing endpoints/components and the edit plan before changing code.\n\n"
        f"Task: {task}"
    )


@mcp.prompt()
def review_diff(repo_path: str = ".") -> str:
    """Focused final review prompt using run_check and surgical slices."""
    return (
        f"Review uncommitted changes in `{repo_path}`. Use `run_check` for lint/build/test "
        f"(so logs are summarized by free LLMs) and `code_read_slice` only for changed lines. "
        f"Report bugs, edge cases, and security risks concisely."
    )


@mcp.prompt()
def spec_driven_task(spec_dir: str, repo_path: str = ".") -> str:
    """Execute ONLY the next unchecked task from spec.md/plan.md/tasks.md to keep chats tiny."""
    return (
        f"Read `{spec_dir}/spec.md` (strictly obey Non-Goals), `{spec_dir}/plan.md`, and `{spec_dir}/tasks.md` "
        f"in `{repo_path}` using `code_read_slice`. Execute ONLY the next unchecked `- [ ]` task, "
        f"verify with `run_check`, and mark it `- [x]` in `{spec_dir}/tasks.md`. Stop after that single task."
    )


@mcp.prompt()
def mode_dev(task: str = "", repo_path: str = ".") -> str:
    """ECC Development Context: code first, atomic edits, verify with verification_loop."""
    return (
        f"Mode: Active Development (`{repo_path}`).\n"
        "- Inspect only relevant slices with `code_search` + `code_read_slice`.\n"
        "- Write working, minimal code first; explain briefly after.\n"
        "- Run `verification_loop` (or `run_check`) after changes and `review_git_diff` before committing.\n"
        + (f"\nTask: {task}" if task else "")
    )


@mcp.prompt()
def mode_review(repo_path: str = ".") -> str:
    """ECC Review Context: severity-first PR/diff review focused on correctness, security, and tests."""
    return (
        f"Mode: Code Review (`{repo_path}`).\n"
        "- Call `review_git_diff` first and inspect changed lines with `code_read_slice`.\n"
        "- Group findings by severity (`critical > high > medium > low`).\n"
        "- Check logic errors, edge cases, error handling, injection/auth/secrets, and missing tests.\n"
        "- Suggest concrete fixes rather than vague observations."
    )


@mcp.prompt()
def mode_research(topic: str = "", repo_path: str = ".") -> str:
    """ECC Research Context: read-only exploration using Obsidian, Graphify, and code_outline."""
    return (
        f"Mode: Read-Only Research (`{repo_path}`). Do NOT edit files.\n"
        "- Start with `obsidian_search` and `graph_query`.\n"
        "- Trace execution paths using `code_search`, `code_outline`, and `code_read_slice`.\n"
        "- Cite exact file paths, line numbers, and symbols.\n"
        + (f"\nTopic: {topic}" if topic else "")
    )


def main() -> None:
    """Run the MCP server over stdio."""
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()

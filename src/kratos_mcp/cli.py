"""Local CLI (kratos-pack) to pack context via Obsidian/Graphify/rg/Free-AI BEFORE calling Codex."""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

from kratos_mcp.config import FREE_MAX_FILES, FREE_MAX_TOKENS, OBSIDIAN_VAULT, resolve_repo_root
from kratos_mcp.core.budget import estimate_tokens, truncate_text
from kratos_mcp.core.privacy import redact_text
from kratos_mcp.core.local_models import get_local_registry, load_fusion_weights, record_distill_sample
from kratos_mcp.core.telemetry import OpTimer, log_op
from kratos_mcp.tools.code import code_outline, code_read_slice, code_search
from kratos_mcp.tools.graph import graph_query
from kratos_mcp.tools.obsidian import (
    obsidian_link_graph,
    obsidian_reindex_graph,
    obsidian_search,
    obsidian_upsert_note,
)
from kratos_mcp.tools.offload import call_free_llm, detect_stack_checks
from kratos_mcp.tools.ops import ops_diagnose

_STOPWORDS = frozenset({
    "para", "com", "sem", "que", "uma", "uns", "das", "dos", "nos", "nas",
    "alterar", "mudar", "criar", "fazer", "quero", "codex", "card", "tela",
    "the", "and", "for", "with", "from", "into", "this", "that",
})


def _extract_keywords(task: str) -> list[str]:
    seen: list[str] = []
    registry = get_local_registry()
    if registry.is_available("ner_guard"):
        try:
            spans = registry.predict_tokens("ner_guard", task)
        except Exception:
            spans = []
        threshold = registry.get_threshold("ner_guard")
        for span in spans:
            value = span.get("text", "")
            if (
                span.get("label") in {"SYMBOL", "FILE_HINT", "ENDPOINT", "DOMAIN_TERM"}
                and span.get("score", 0) >= threshold
                and value
                and value.lower() not in [s.lower() for s in seen]
            ):
                seen.append(value)
                if len(seen) == 4:
                    return seen
    words = re.findall(r"[A-Za-zÀ-ÿ0-9_]{3,}", task)
    for w in words:
        lw = w.lower()
        if lw not in _STOPWORDS and lw not in [s.lower() for s in seen]:
            seen.append(w)
            if len(seen) == 4:
                break
    return seen or [task[:30]]


def normalize_task(task: str, use_free_ai: bool = True) -> tuple[str, list[str], str]:
    """Convert raw natural-language input into compact structured English + search keywords."""
    clean_task, _ = redact_text(task.strip())
    if not use_free_ai or len(clean_task) <= 25:
        return clean_task, _extract_keywords(clean_task), "local"

    prompt = (
        "Translate and structure this request into compact English WITHOUT omitting, altering, or inventing "
        "any requirement, constraint, field, endpoint, or behavior. Preserve 100% of the user's intent.\n"
        "Format:\n"
        "Goal: <1 sentence>\n"
        "Requirements: <semicolon-separated list preserving every detail>\n"
        "Keywords: <kw1, kw2, kw3, kw4>\n\n"
        f"Input: {clean_task[:3000]}"
    )
    normalized, provider = call_free_llm(prompt, allow_training=False, task_type="fast", max_wall_sec=15.0)
    if not normalized:
        return clean_task, _extract_keywords(clean_task), "local"
    record_distill_sample("router_norm", clean_task, normalized)

    kw_match = re.search(r"Keywords:\s*(.+)", normalized, re.IGNORECASE)
    if kw_match:
        kws = [k.strip(" `\"'") for k in kw_match.group(1).split(",") if k.strip()]
        if kws:
            return normalized.strip(), kws[:4], provider
    return normalized.strip(), _extract_keywords(clean_task), provider


_COMPLEX_HINTS = (
    "migrat", "refactor", "arquitetura", "architecture", "azure sql", "security", "auth", "rbac"
)


def classify_route(task: str, context_text: str) -> tuple[str, str, int, int]:
    """Decide whether task fits FREE_AI or should escalate to CODEX based on context barrier."""
    est_tokens = estimate_tokens(context_text)
    files = {
        m.group(1)
        for m in re.finditer(r"([A-Za-z0-9_./-]+\.[A-Za-z0-9]{1,6}):\d+", context_text)
    }
    file_count = len(files)
    lower_task = task.lower()

    if any(h in lower_task for h in _COMPLEX_HINTS):
        return "CODEX", "complex/high-risk keyword", est_tokens, file_count
    if est_tokens > FREE_MAX_TOKENS:
        return "CODEX", f"tokens {est_tokens} > {FREE_MAX_TOKENS}", est_tokens, file_count
    if file_count > FREE_MAX_FILES:
        return "CODEX", f"files {file_count} > {FREE_MAX_FILES}", est_tokens, file_count
    registry = get_local_registry()
    if registry.is_available("router"):
        label, conf = registry.predict_sequence("router", f"{task}\nfiles={file_count} tokens={est_tokens}")
        threshold = registry.get_threshold("router")
        if label in {"CODEX", "FREE_AI"} and conf >= threshold:
            return label, f"local_onnx conf={conf:.2f}", est_tokens, file_count
        if conf < threshold:
            log_op(
                repo="router",
                tool="classify_route",
                status="ok",
                duration_ms=0,
                provider="local_onnx_drift",
                confidence=conf,
            )
    return "FREE_AI", f"tokens={est_tokens}<={FREE_MAX_TOKENS}, files={file_count}<={FREE_MAX_FILES}", est_tokens, file_count


def _validate_referenced_files(text: str, roots: list[Path]) -> tuple[str, list[str]]:
    """Verify that file paths mentioned in LLM output actually exist on disk (anti-hallucination)."""
    candidates = {
        m.group(1)
        for m in re.finditer(r"(?<![A-Za-z0-9_./-])([A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+)+\.[A-Za-z0-9]{1,6})(?::\d+(?:-\d+)?)?", text)
    }
    missing: list[str] = []
    for rel in sorted(candidates):
        if rel.startswith(("http://", "https://")):
            continue
        if not any((r / rel).exists() for r in roots):
            missing.append(rel)
    if not missing:
        return text, []
    note = f"\n<!-- anti-hallucination check: paths not found on disk: {', '.join(missing[:6])} -->"
    return text + note, missing


def _dedup_and_rank_files(
    code_hits_list: list[str],
    graph_hits: str,
    obs_hits: str,
    limit: int,
) -> tuple[str, list[str]]:
    """Deduplicate search lines and rank candidate files across Code Search + Graphify + Obsidian."""
    seen_lines: set[str] = set()
    dedup_lines: list[str] = []
    file_scores: dict[str, int] = {}

    for block in code_hits_list:
        for raw_line in block.splitlines():
            line = raw_line.strip()
            if not line or line.startswith("No matches for "):
                continue
            if line not in seen_lines:
                seen_lines.add(line)
                dedup_lines.append(line)
            m = re.match(r"([A-Za-z0-9_./-]+\.[A-Za-z0-9]{1,6}):\d+", line)
            if m:
                fp = m.group(1)
                file_scores[fp] = file_scores.get(fp, 0) + 1

    # Ensemble boost: files also mentioned in Graphify or Obsidian rank higher
    weights = load_fusion_weights()
    for fp in list(file_scores.keys()):
        fname = Path(fp).name
        if fp in graph_hits or fname in graph_hits:
            file_scores[fp] += int(round(weights["graph_boost"]))
        if fp in obs_hits or fname in obs_hits:
            file_scores[fp] += int(round(weights["obsidian_boost"]))

    ranked = [fp for fp, _ in sorted(file_scores.items(), key=lambda kv: kv[1], reverse=True)][:limit]
    return ("\n".join(dedup_lines) if dedup_lines else "(no code matches)"), ranked


def _collect_repo_context(
    root: Path,
    normalized_task: str,
    keywords: list[str],
    char_budget: int = 9000,
    obs_hits: str = "",
) -> str:
    """Gather graphify, deduplicated code_search, and ensemble-ranked code_outline."""
    max_search = 6 if char_budget >= 6000 else 3
    max_outlines = 4 if char_budget >= 6000 else 2

    graph_hits = graph_query(normalized_task, repo_path=str(root), budget=600 if char_budget >= 6000 else 350)
    code_hits_list = [code_search(kw, repo_path=str(root), max_results=max_search) for kw in keywords[:3]]
    combined_hits, candidate_files = _dedup_and_rank_files(code_hits_list, graph_hits, obs_hits, max_outlines)

    outlines = [code_outline(fp, repo_path=str(root)) for fp in candidate_files]
    outline_block = "\n---\n".join(outlines) if outlines else "(none)"

    top_slices = [
        code_read_slice(fp, start_line=1, end_line=25, repo_path=str(root))
        for fp in candidate_files[:2]
    ]
    slice_block = "\n---\n".join(top_slices) if top_slices else "(none)"

    block = (
        f"=== Repo: {root} ===\n"
        f"[Graphify]\n{graph_hits}\n\n"
        f"[Code Search]\n{combined_hits}\n\n"
        f"[Pre-computed Outlines]\n{outline_block}\n\n"
        f"[Top File Previews (L1-25)]\n{slice_block}"
    )
    trimmed, _ = truncate_text(block, max_chars=max(2000, char_budget))
    return trimmed


def assemble_sectioned_prompt(sections: list[tuple[str, str, int]], max_chars: int) -> str:
    """Fill a character budget by priority, then present sections in input order."""
    remaining = max(0, max_chars)
    selected: dict[int, str] = {}
    for index, (label, body, _) in sorted(enumerate(sections), key=lambda item: item[1][2]):
        header = f"[{label}]\n" if label else ""
        separator_len = 2 if selected else 0
        room = remaining - separator_len - len(header)
        if room <= 0:
            continue
        section = header + body[:room]
        selected[index] = section
        remaining -= separator_len + len(section)
    return "\n\n".join(selected[index] for index in sorted(selected))


def pack_prompt(
    task: str,
    repo_path: str | list[str] | None = None,
    use_free_ai: bool = True,
    save_to_obsidian: bool = False,
) -> str:
    """Normalize input to structured English, pre-outline candidates, and route to FREE_AI or CODEX."""
    timer = OpTimer()
    if isinstance(repo_path, list):
        roots = [resolve_repo_root(p) for p in repo_path] if repo_path else [resolve_repo_root(None)]
    else:
        roots = [resolve_repo_root(repo_path)]

    normalized_task, keywords, norm_provider = normalize_task(task, use_free_ai=use_free_ai)

    # Parallel context gathering (Obsidian first, then multi-repo ensemble search/outlines)
    total_budget = 16000
    per_repo_budget = max(2500, total_budget // max(1, len(roots)))
    obs_hits = obsidian_search(" ".join(keywords[:2]), max_results=5)
    with ThreadPoolExecutor(max_workers=min(4, max(1, len(roots)))) as pool:
        repo_futures = [
            pool.submit(_collect_repo_context, r, normalized_task, keywords, per_repo_budget, obs_hits)
            for r in roots
        ]
        repo_blocks = [f.result() for f in repo_futures]

    raw_context = (
        f"Normalized:\n{normalized_task}\n"
        f"Keywords: {', '.join(keywords)}\n\n"
        f"[Obsidian / Past Exemplars]\n{obs_hits}\n\n"
        + "\n\n".join(repo_blocks)
    )
    clean_context, redactions = redact_text(raw_context)
    route, reason, _, _ = classify_route(f"{task}\n{normalized_task}", clean_context)

    provider = norm_provider
    if use_free_ai:
        if route == "FREE_AI":
            prompt = (
                f"Structured Task:\n{normalized_task}\n\n"
                f"<findings>\n{clean_context[:18000]}\n</findings>\n\n"
                "This task fits within the FREE_AI context barrier. Based ONLY on <findings> above, "
                "produce the exact code change / diff and `run_check` command so the user can apply it "
                "directly (or only validate in Codex). Max 25 lines."
            )
            task_kind = "reasoning"
        else:
            prompt = (
                f"Structured Task:\n{normalized_task}\n\n"
                f"<findings>\n{clean_context[:18000]}\n</findings>\n\n"
                "Organize a surgical, token-minimal prompt in English for Codex based ONLY on <findings> above. "
                "CRITICAL: NEVER prescribe creating new DB entities, migrations, or new files unless <findings> proves they are missing; "
                "always instruct Codex to inspect and REUSE existing endpoints/services first. "
                "If `[Obsidian / Past Exemplars]` has a solved pattern for this repo, reuse it. "
                "Instruct Codex to: skip repo_overview/code_search/code_outline for already-outlined files, "
                "go straight to `code_read_slice` on exact lines, apply minimal edits, and use `run_check` for lint/build/test. "
                "Preserve 100% of requirements. Max 24 lines."
            )
            task_kind = "coding"

        packed, pack_provider = call_free_llm(
            prompt,
            allow_training=False,
            system_prompt=_SPEC_SYSTEM_PROMPT,
            task_type=task_kind,
            max_wall_sec=25.0,
        )
        if packed and not _looks_like_tool_call(packed):
            provider = f"{norm_provider}->{pack_provider}" if norm_provider != "local" else pack_provider
            verified_packed, _ = _validate_referenced_files(packed, roots)
            out = assemble_sectioned_prompt([
                ("Route", f"{route} ({reason}) | packed via {provider}", 0),
                ("Packed prompt", verified_packed, 1),
            ], max_chars=18000)
        else:
            provider = f"{norm_provider}->local_fallback" if norm_provider != "local" else "local_fallback"
            out = assemble_sectioned_prompt([
                ("Route", f"{route} ({reason}) | {provider}", 0),
                ("Task", normalized_task, 1),
                ("Next steps", "Skip repo_overview/code_search; go straight to `code_read_slice` and `run_check`.", 2),
                ("Context", clean_context, 3),
            ], max_chars=6000)
    else:
        out = assemble_sectioned_prompt([
            ("Route", f"{route} ({reason})", 0),
            ("Task", task, 1),
            ("Next steps", "Skip repo_overview/code_search; go straight to `code_read_slice` and `run_check`.", 2),
            ("Context", clean_context, 3),
        ], max_chars=6000)

    if save_to_obsidian:
        primary = roots[0]
        folder = "Appis" if "APPIS" in primary.parts else "Projects"
        topic_slug = _slugify(keywords[0] if keywords else task[:40])
        note_path = f"{folder}/{primary.name}/{topic_slug}.md"
        tag_str = f"repos={','.join(r.name for r in roots)} | keywords={','.join(keywords)}"
        obsidian_upsert_note(note_path, task[:60], out, tags=tag_str)

    log_op(
        repo=",".join(r.name for r in roots),
        tool="kratos_pack",
        status="ok",
        duration_ms=timer.elapsed_ms(),
        provider=provider,
        raw_chars=len(raw_context),
        returned_chars=len(out),
        redactions=redactions,
    )
    return out


_SPEC_SYSTEM_PROMPT = (
    "You are a software architect writing a concise Markdown specification. "
    "You have NO tools and CANNOT run searches or read files. "
    'NEVER output JSON, tool calls (such as {"tool": ...}), or XML tool tags. '
    "Output ONLY raw Markdown matching the requested sections using the facts already provided in <findings>."
)

_TOOL_CALL_RE = re.compile(r'(?m)^\s*\{\s*"tool"\s*:|<tool_call\b|<function_call\b')


def _looks_like_tool_call(text: str) -> bool:
    stripped = text.strip()
    if not stripped:
        return True
    if _TOOL_CALL_RE.search(stripped):
        return True
    if stripped.startswith("{") and stripped.endswith("}"):
        return True
    return False


def _is_valid_spec_md(text: str) -> bool:
    return not _looks_like_tool_call(text) and ("## " in text)


def _is_valid_plan_md(text: str) -> bool:
    return not _looks_like_tool_call(text) and ("## " in text)


def _is_valid_tasks_md(text: str) -> bool:
    return not _looks_like_tool_call(text) and ("- [ ] " in text)


def _call_validated_spec_llm(
    prompt: str,
    task_type: str,
    validator: Callable[[str], bool],
    roots: list[Path],
) -> tuple[str | None, str]:
    """Call free LLM with Markdown-only guardrails, retrying once if it emits tool-call JSON."""
    gen, prov = call_free_llm(
        prompt,
        allow_training=False,
        system_prompt=_SPEC_SYSTEM_PROMPT,
        task_type=task_type,
    )
    if gen and validator(gen):
        validated, _ = _validate_referenced_files(gen.strip(), roots)
        return validated + "\n", prov

    if gen:
        retry_prompt = (
            "Your previous output was invalid because it contained tool calls or lacked required Markdown sections. "
            "Do NOT output JSON or tool calls. Output ONLY the requested Markdown.\n\n"
            + prompt
        )
        fallback_type = "reasoning" if task_type == "coding" else "coding"
        gen2, prov2 = call_free_llm(
            retry_prompt,
            allow_training=False,
            system_prompt=_SPEC_SYSTEM_PROMPT,
            task_type=fallback_type,
        )
        if gen2 and validator(gen2):
            validated, _ = _validate_referenced_files(gen2.strip(), roots)
            return validated + "\n", prov2
        return None, f"{prov}->invalid_output"
    return None, prov


def _slugify(name: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9_-]+", "-", name.strip().lower()).strip("-")
    return slug[:48] or "feature-spec"


def generate_spec_bundle(
    task: str,
    repo_path: str | list[str] | None = None,
    spec_name: str = "feature",
    use_free_ai: bool = True,
    save_to_obsidian: bool = False,
    harness: str | None = None,
    vault_dir: Path | None = None,
) -> str:
    """Generate spec.md, plan.md, and tasks.md inside Obsidian (Specs/<harness>/<date>_<slug>/) so repos stay clean."""
    timer = OpTimer()
    if isinstance(repo_path, list):
        roots = [resolve_repo_root(p) for p in repo_path] if repo_path else [resolve_repo_root(None)]
    else:
        roots = [resolve_repo_root(repo_path)]

    normalized_task, keywords, norm_provider = normalize_task(task, use_free_ai=use_free_ai)
    obs_hits = obsidian_search(" ".join(keywords[:2]), max_results=5)
    per_repo_budget = max(2500, 14000 // max(1, len(roots)))
    with ThreadPoolExecutor(max_workers=min(4, max(1, len(roots)))) as pool:
        repo_futures = [
            pool.submit(_collect_repo_context, r, normalized_task, keywords, per_repo_budget, obs_hits)
            for r in roots
        ]
        repo_blocks = [f.result() for f in repo_futures]

    raw_context = (
        f"Normalized:\n{normalized_task}\n\n"
        f"[Obsidian / Past Exemplars]\n{obs_hits}\n\n"
        + "\n\n".join(repo_blocks)
    )
    clean_context, redactions = redact_text(raw_context)

    spec_md = (
        f"# Spec: {spec_name}\n\n"
        f"## Problem\n{task}\n\n"
        f"## Goals\n{normalized_task}\n\n"
        "## Non-Goals\n- Do NOT create unnecessary DB tables/entities/migrations if existing endpoints already serve the data.\n\n"
        "## Edge Cases\n- Handle empty results, pagination boundaries, and permission checks.\n"
    )
    plan_md = f"# Plan: {spec_name}\n\n## Existing Context\n{clean_context[:3500]}\n"
    tasks_md = (
        f"# Tasks: {spec_name}\n\n"
        "- [ ] Task 1: Inspect existing backend/frontend files with `code_read_slice` | Done when: contract confirmed\n"
        "- [ ] Task 2: Implement minimal changes | Done when: `run_check` passes\n"
    )

    providers_used: list[str] = [norm_provider] if norm_provider != "local" else []
    if use_free_ai:
        # Divide & Conquer: 3 focused calls (spec -> plan -> tasks), each cleanly within 1024 output tokens
        spec_prompt = (
            f"Structured Task:\n{normalized_task}\n\n"
            f"<findings>\n{clean_context[:14000]}\n</findings>\n\n"
            "Write ONLY `spec.md` with sections: `## Problem`, `## Goals`, `## Non-Goals` "
            "(explicitly forbid inventing DB tables/entities/migrations if endpoints exist), and `## Edge Cases`. "
            "Be concise and complete."
        )
        s_gen, s_prov = _call_validated_spec_llm(spec_prompt, "reasoning", _is_valid_spec_md, roots)
        if s_gen:
            spec_md = s_gen
        providers_used.append(s_prov)

        plan_prompt = (
            f"Spec:\n{spec_md[:3000]}\n\n"
            f"<findings>\n{clean_context[:12000]}\n</findings>\n\n"
            "Write ONLY `plan.md` with sections: `## Existing Files to Reuse`, `## Architecture`, and `## Data Flow`. "
            "Use ONLY paths verified in <findings>. If a path is missing from <findings>, note it as 'to inspect' rather than calling tools. Be concise."
        )
        p_gen, p_prov = _call_validated_spec_llm(plan_prompt, "coding", _is_valid_plan_md, roots)
        if p_gen:
            plan_md = p_gen
        providers_used.append(p_prov)

        tasks_prompt = (
            f"Spec:\n{spec_md[:2500]}\n\n"
            f"Plan:\n{plan_md[:3500]}\n\n"
            "Write ONLY `tasks.md` as a complete `- [ ]` markdown checklist (4-7 small tasks covering backend & frontend). "
            "Each task MUST include: exact file path (or 'inspect <area>'), action, `Done when:`, and `run_check` command."
        )
        t_gen, t_prov = _call_validated_spec_llm(tasks_prompt, "coding", _is_valid_tasks_md, roots)
        if t_gen:
            tasks_md = t_gen
        providers_used.append(t_prov)

    provider = "->".join(providers_used) if providers_used else "local"

    slug = _slugify(spec_name)
    harness_name = _slugify(harness or os.getenv("KRATOS_HARNESS", "codex"))
    today = datetime.now().strftime("%Y-%m-%d")
    base_vault = (vault_dir or OBSIDIAN_VAULT).expanduser()
    spec_dir = base_vault / "Specs" / harness_name / f"{today}_{slug}"
    spec_dir.mkdir(parents=True, exist_ok=True)
    repos_header = f"> Repos: {', '.join(str(r) for r in roots)} | Harness: {harness_name} | Date: {today}\n\n"
    spec_file = spec_dir / "spec.md"
    spec_file.write_text(repos_header + spec_md, encoding="utf-8")
    obsidian_link_graph(
        spec_file,
        f"{spec_name} {' '.join(r.name for r in roots)} {' '.join(keywords)} {spec_md[:1500]}",
        vault_dir=base_vault,
        bidirectional=True,
    )
    (spec_dir / "plan.md").write_text(repos_header + plan_md, encoding="utf-8")
    (spec_dir / "tasks.md").write_text(repos_header + tasks_md, encoding="utf-8")

    summary = (
        f"<!-- spec={spec_dir} | via={provider} -->\n"
        f"Created in Obsidian (repo kept clean):\n- {spec_dir / 'spec.md'}\n- {spec_dir / 'plan.md'}\n- {spec_dir / 'tasks.md'}\n\n"
        f"Next in {harness_name}: execute ONLY the next `- [ ]` task in `{spec_dir / 'tasks.md'}`."
    )
    log_op(
        repo=",".join(r.name for r in roots),
        tool="kratos_spec",
        status="ok",
        duration_ms=timer.elapsed_ms(),
        provider=provider,
        raw_chars=len(raw_context),
        returned_chars=len(summary),
        redactions=redactions,
    )
    return summary


def session_context(repo_path: str | None = None) -> str:
    """Compact SessionStart context for Codex hooks: stack checks, git branch/status, and Obsidian hits."""
    root = resolve_repo_root(repo_path)
    checks = detect_stack_checks(root)
    stack_str = ", ".join(f"{name} (`{cmd}`)" for name, cmd in checks) if checks else "none detected"

    git_info = "no git"
    if (root / ".git").exists():
        proc = subprocess.run(
            ["git", "status", "-sb"],
            cwd=str(root),
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        lines = [l.strip() for l in (proc.stdout or "").splitlines() if l.strip()]
        if lines:
            branch = lines[0].lstrip("#").strip()
            dirty = max(0, len(lines) - 1)
            git_info = f"{branch} ({dirty} modified)"

    obs = obsidian_search(root.name, max_results=4)
    obs_lines = [l for l in obs.splitlines() if not l.startswith("No Obsidian")][:4]
    obs_block = "\n".join(f"  - {l}" for l in obs_lines) if obs_lines else "  - (none yet)"
    return (
        f"[kratos_hub SessionStart] repo={root.name} | git={git_info}\n"
        f"Checks: {stack_str}\n"
        f"Obsidian memory:\n{obs_block}"
    )


def init_codex_agents(target_dir: str | None = None) -> str:
    """Scaffold ECC-style .codex/ multi-agent roles (explorer, reviewer, docs-researcher) and SessionStart hook."""
    root = resolve_repo_root(target_dir)
    codex_dir = root / ".codex"
    agents_dir = codex_dir / "agents"
    agents_dir.mkdir(parents=True, exist_ok=True)

    config_toml = codex_dir / "config.toml"
    if not config_toml.exists():
        config_toml.write_text(
            'persistent_instructions = "Follow AGENTS.md and prefer kratos_hub tools before reading whole files."\n\n'
            "[features]\n"
            "multi_agent = true\n\n"
            "[agents]\n"
            "max_threads = 6\n"
            "max_depth = 1\n\n"
            "[agents.explorer]\n"
            'description = "Read-only codebase explorer using kratos_hub search/outline/slice."\n'
            'config_file = "agents/explorer.toml"\n\n'
            "[agents.reviewer]\n"
            'description = "PR/diff reviewer focused on correctness, security, and missing tests."\n'
            'config_file = "agents/reviewer.toml"\n\n'
            "[agents.docs_researcher]\n"
            'description = "Documentation & Obsidian memory verifier."\n'
            'config_file = "agents/docs-researcher.toml"\n\n'
            "[agents.coder]\n"
            'description = "Focused implementer making minimal, surgical edits."\n'
            'config_file = "agents/coder.toml"\n\n'
            "[agents.tester]\n"
            'description = "Test engineer running verification_loop and adding missing tests."\n'
            'config_file = "agents/tester.toml"\n',
            encoding="utf-8",
        )

    roles = {
        "explorer.toml": (
            'model = "gpt-6-luna"\n'
            'model_reasoning_effort = "medium"\n'
            'sandbox_mode = "read-only"\n\n'
            'developer_instructions = """\n'
            "Stay in read-only exploration mode.\n"
            "Start with kratos_hub (`obsidian_search`, `graph_query`, `code_search`, `code_outline`, `code_read_slice`).\n"
            "Trace the real execution path, cite exact file paths and symbols, and avoid proposing unrequested edits.\n"
            '"""\n'
        ),
        "reviewer.toml": (
            'model = "gpt-6.2-sol"\n'
            'model_reasoning_effort = "high"\n'
            'sandbox_mode = "read-only"\n\n'
            'developer_instructions = """\n'
            "Review like an owner.\n"
            "Run kratos_hub `review_git_diff` and `verification_loop` first.\n"
            "Prioritize correctness, security (injection, auth, secrets), behavioral regressions, and missing tests.\n"
            '"""\n'
        ),
        "docs-researcher.toml": (
            'model = "gpt-6-luna"\n'
            'model_reasoning_effort = "low"\n'
            'sandbox_mode = "read-only"\n\n'
            'developer_instructions = """\n'
            "Verify APIs, specs, and architectural decisions using `obsidian_search` and `obsidian_read_section`.\n"
            "Cite exact sources and flag any mismatch with the codebase.\n"
            '"""\n'
        ),
        "coder.toml": (
            'model = "gpt-6-sol"\n'
            'model_reasoning_effort = "medium"\n'
            'sandbox_mode = "workspace-write"\n\n'
            'developer_instructions = """\n'
            "Implement only the scoped task with minimal, surgical edits.\n"
            "Check `detect_hotspots` before touching legacy code, use `code_read_slice`, and never read whole large files.\n"
            '"""\n'
        ),
        "tester.toml": (
            'model = "gpt-6-luna"\n'
            'model_reasoning_effort = "medium"\n'
            'sandbox_mode = "workspace-write"\n\n'
            'developer_instructions = """\n'
            "Verify changes using kratos_hub `verification_loop` and `run_check`.\n"
            "Write focused unit/integration tests for edge cases and regressions.\n"
            '"""\n'
        ),
    }
    for fname, body in roles.items():
        fpath = agents_dir / fname
        if not fpath.exists():
            fpath.write_text(body, encoding="utf-8")

    hooks_file = codex_dir / "hooks.json"
    if not hooks_file.exists():
        mcp_root = Path(__file__).resolve().parents[2]
        hooks_payload = {
            "description": "kratos_hub SessionStart bootstrap hook for Codex",
            "hooks": {
                "SessionStart": [
                    {
                        "matcher": ".*",
                        "hooks": [
                            {
                                "type": "command",
                                "command": f"uv run --directory {mcp_root} kratos-pack --session-context --repo {root}",
                            }
                        ],
                    }
                ]
            },
        }
        hooks_file.write_text(json.dumps(hooks_payload, indent=2) + "\n", encoding="utf-8")

    return f"Initialized Codex multi-agent config & SessionStart hook in {codex_dir}"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="kratos-pack",
        description="Organize context locally (+ free AI) before sending a prompt to Codex.",
    )
    parser.add_argument("task", nargs="?", help="Task description to pack for Codex")
    parser.add_argument("--repo", action="append", default=None, help="Target repository path (repeatable)")
    parser.add_argument("--no-ai", action="store_true", help="Skip free LLM and pack deterministically")
    parser.add_argument("--save", action="store_true", help="Save packed context to Obsidian vault")
    parser.add_argument("--spec", default=None, help="Generate Obsidian Specs/<harness>/<date>_<name>/{spec,plan,tasks}.md")
    parser.add_argument("--harness", default="codex", help="Harness folder for --spec (codex, claude, opencode)")
    parser.add_argument("--diagnose", action="store_true", help="Show observability stats & free AI diagnosis")
    parser.add_argument("--reindex-obsidian", action="store_true", help="Reindex Obsidian vault links, MOCs, and colors")
    parser.add_argument("--init-codex", action="store_true", help="Scaffold .codex/ multi-agent roles and SessionStart hook")
    parser.add_argument("--session-context", action="store_true", help="Print compact SessionStart context for Codex hooks")
    args = parser.parse_args(argv)

    if args.init_codex:
        target = args.repo[0] if args.repo else None
        print(init_codex_agents(target))
        return 0

    if args.session_context:
        target = args.repo[0] if args.repo else None
        print(session_context(target))
        return 0

    if args.reindex_obsidian:
        print(obsidian_reindex_graph())
        return 0

    if args.diagnose:
        print(ops_diagnose(use_free_ai=not args.no_ai))
        return 0

    if not args.task:
        parser.print_help()
        return 1

    if args.spec:
        print(
            generate_spec_bundle(
                args.task,
                repo_path=args.repo,
                spec_name=args.spec,
                use_free_ai=not args.no_ai,
                save_to_obsidian=args.save,
                harness=args.harness,
            )
        )
        return 0

    print(pack_prompt(args.task, repo_path=args.repo, use_free_ai=not args.no_ai, save_to_obsidian=args.save))
    return 0


if __name__ == "__main__":
    sys.exit(main())

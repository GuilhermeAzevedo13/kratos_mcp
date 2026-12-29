"""Free LLM offload with strict privacy/DLP redaction and TPM/RPM/RPD quota governance."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
from collections.abc import Callable
from pathlib import Path

import httpx

from kratos_mcp.config import LLM_TIMEOUT_SEC, MAX_OUTPUT_CHARS, PRIVACY_MODE, resolve_repo_root
from kratos_mcp.core.budget import estimate_tokens, truncate_text
from kratos_mcp.core.cache import ResponseCache
from kratos_mcp.core.privacy import (
    is_sensitive_path,
    is_unsafe_command,
    redact_text,
    sanitize_prompt_injection,
)
from kratos_mcp.core.quota import ProviderSpec, QuotaGovernor
from kratos_mcp.core.telemetry import OpTimer, log_op

_DEFAULT_SYSTEM = (
    "You are a concise code and log analyzer. Return only factual findings, "
    "exact file paths/line numbers when present, and bullet points. No filler."
)

_SAMPLING_PROFILES: dict[str, tuple[float, float, int]] = {
    "fast": (0.05, 0.85, 20),
    "coding": (0.10, 0.90, 32),
    "long_context": (0.10, 0.90, 32),
    "reasoning": (0.25, 0.95, 40),
    "general": (0.10, 0.90, 32),
}


def _sampling_for(task_type: str) -> tuple[float, float, int]:
    return _SAMPLING_PROFILES.get(task_type, _SAMPLING_PROFILES["general"])


def _call_provider(
    spec: ProviderSpec,
    prompt: str,
    system_prompt: str,
    task_type: str = "general",
) -> tuple[str, dict[str, str]]:
    api_key = os.getenv(spec.env_key, "").strip() if spec.env_key else ""
    model_name = spec.active_model
    temp, top_p, top_k = _sampling_for(task_type)
    max_out = 2048 if task_type == "reasoning" else 1024
    req_timeout = min(LLM_TIMEOUT_SEC, 12)

    if spec.kind == "gemini":
        url = f"{spec.base_url}/models/{model_name}:generateContent?key={api_key}"
        payload = {
            "systemInstruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {
                "temperature": temp,
                "topP": top_p,
                "topK": top_k,
                "maxOutputTokens": max_out,
            },
        }
        with httpx.Client(timeout=req_timeout) as client:
            resp = client.post(url, json=payload)
            resp.raise_for_status()
            data = resp.json()
        parts = data["candidates"][0]["content"].get("parts") or []
        text = "".join(p.get("text", "") for p in parts if isinstance(p, dict)).strip()
        if not text:
            raise ValueError("empty gemini content")
        return text, dict(resp.headers)

    base_url = spec.base_url
    if spec.kind == "cloudflare":
        account_id = os.getenv(spec.extra_env_key or "", "").strip()
        base_url = base_url.format(account_id=account_id)

    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    payload = {
        "model": model_name,
        "temperature": temp,
        "top_p": top_p,
        "max_tokens": max_out,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt},
        ],
    }
    with httpx.Client(timeout=LLM_TIMEOUT_SEC) as client:
        resp = client.post(f"{base_url}/chat/completions", headers=headers, json=payload)
        resp.raise_for_status()
        data = resp.json()
    msg = data["choices"][0]["message"]
    text = (msg.get("content") or msg.get("reasoning_content") or "").strip()
    if not text:
        raise ValueError("empty model content")
    return text, dict(resp.headers)


def call_free_llm(
    prompt: str,
    *,
    allow_training: bool = False,
    system_prompt: str | None = None,
    governor: QuotaGovernor | None = None,
    task_type: str = "general",
    max_wall_sec: float = 35.0,
) -> tuple[str | None, str]:
    """Call an eligible free LLM respecting quota, task_type fit & privacy."""
    gov = governor or QuotaGovernor()
    sys_msg = system_prompt or _DEFAULT_SYSTEM
    est_tokens = estimate_tokens(prompt) + estimate_tokens(sys_msg) + 512

    effective_allow_training = allow_training and (PRIVACY_MODE != "strict" or allow_training)

    tried: set[str] = set()
    last_err = "none"
    started = time.monotonic()
    for _ in range(10):
        if time.monotonic() - started > max_wall_sec:
            break
        spec = gov.pick_provider(
            est_tokens,
            allow_training=effective_allow_training,
            exclude=tried,
            task_type=task_type,
        )
        if spec is None:
            break
        tried.add(spec.name)
        call_timer = OpTimer()
        try:
            text, resp_headers = _call_provider(spec, prompt, sys_msg, task_type=task_type)
            gov.update_from_headers(spec.name, resp_headers)
            gov.record_usage(spec.name, est_tokens + estimate_tokens(text))
            return text, spec.name
        except httpx.HTTPStatusError as exc:
            gov.update_from_headers(spec.name, dict(exc.response.headers))
            code = exc.response.status_code
            last_err = f"{spec.name}:http_{code}"
            log_op(repo="free_llm", tool="call_free_llm", status="error", duration_ms=call_timer.elapsed_ms(), provider=spec.name, error=f"http_{code}")
            if code in (429, 503):
                gov.mark_rate_limited(spec.name, cooldown_sec=65)
                continue
            if code in (400, 401, 402, 403, 404, 410):
                gov.mark_rate_limited(spec.name, cooldown_sec=3600)
                continue
            return None, last_err
        except (httpx.HTTPError, KeyError, IndexError, ValueError, TypeError, AttributeError) as exc:
            log_op(repo="free_llm", tool="call_free_llm", status="error", duration_ms=call_timer.elapsed_ms(), provider=spec.name, error=f"{type(exc).__name__}: {str(exc)[:120]}")
            gov.mark_rate_limited(spec.name, cooldown_sec=600)
            continue

    return None, last_err


def _split_into_chunks(text: str, chunk_chars: int = 18_000, max_chunks: int = 5) -> list[str]:
    """Split large text at newline boundaries into bounded chunks."""
    if len(text) <= chunk_chars:
        return [text]
    chunks: list[str] = []
    start = 0
    while start < len(text) and len(chunks) < max_chunks:
        end = min(len(text), start + chunk_chars)
        if end < len(text):
            nl = text.rfind("\n", start, end)
            if nl > start + chunk_chars // 2:
                end = nl + 1
        chunks.append(text[start:end])
        start = end
    return chunks


def _map_reduce_free_llm(
    text: str,
    build_prompt: Callable[[str, int, int], str],
    *,
    allow_training: bool,
    task_type: str,
    merge_instruction: str,
) -> tuple[str | None, str]:
    """Summarize large text via Divide & Conquer (chunk map -> final merge) without dropping parts."""
    single_limit = 55_000 if task_type == "long_context" else 20_000
    if len(text) <= single_limit:
        return call_free_llm(build_prompt(text, 1, 1), allow_training=allow_training, task_type=task_type)

    chunks = _split_into_chunks(text, chunk_chars=18_000, max_chunks=5)
    partials: list[str] = []
    providers: list[str] = []
    total = len(chunks)

    for idx, ch in enumerate(chunks, start=1):
        part, prov = call_free_llm(
            build_prompt(ch, idx, total),
            allow_training=allow_training,
            task_type=task_type,
        )
        if part:
            partials.append(f"[Part {idx}/{total}]\n{part}")
            providers.append(prov)

    if not partials:
        return None, "none"
    if len(partials) == 1:
        return partials[0], providers[0]

    merged_input = "\n\n".join(partials)
    merged, m_prov = call_free_llm(
        f"{merge_instruction}\n\nPartial summaries:\n{merged_input[:20_000]}",
        allow_training=allow_training,
        task_type=task_type,
    )
    if merged:
        return merged, f"map_reduce({m_prov})"
    return merged_input, f"map({providers[0]})"


def _local_fallback_summary(text: str, max_chars: int = 2500) -> str:
    lines = [ln for ln in text.splitlines() if ln.strip()]
    head = "\n".join(lines[:25])
    tail = "\n".join(lines[-15:]) if len(lines) > 40 else ""
    combined = f"[Local fallback - no free LLM available/within quota]\n{head}"
    if tail:
        combined += f"\n...\n{tail}"
    out, _ = truncate_text(combined, max_chars=max_chars)
    return out


def llm_summarize(
    source_or_text: str,
    instruction: str = "Summarize concisely with exact file/line references.",
    repo_path: str | None = None,
    allow_training: bool = False,
    task_type: str = "auto",
) -> str:
    """Sanitize and summarize a large file or text using free LLMs before returning to Codex."""
    timer = OpTimer()
    root = resolve_repo_root(repo_path)

    candidate = Path(source_or_text).expanduser()
    if not candidate.is_absolute():
        candidate = root / candidate

    is_file_input = candidate.is_file()
    if is_file_input:
        if is_sensitive_path(candidate):
            log_op(repo=root.name, tool="llm_summarize", status="error", duration_ms=timer.elapsed_ms(), error="blocked sensitive path")
            return "[BLOCKED: sensitive file cannot be sent to external LLMs]"
        raw_text = candidate.read_text(encoding="utf-8", errors="ignore")[:120_000]
    else:
        raw_text = source_or_text[:120_000]

    clean_text, redactions = redact_text(raw_text)
    clean_text, inj_count = sanitize_prompt_injection(clean_text)
    redactions += inj_count
    resolved_task = task_type
    if resolved_task == "auto":
        if len(clean_text) > 60_000:
            resolved_task = "long_context"
        elif is_file_input:
            resolved_task = "coding"
        else:
            resolved_task = "fast"

    # Cap total read at 90k chars (up to 5 chunks via Map-Reduce)
    bounded_text, was_cut = truncate_text(clean_text, max_chars=90_000)

    cache = ResponseCache()
    cache_key = f"sum:{instruction}:{bounded_text}"
    cached = cache.get(cache_key)
    if cached is not None:
        out, _ = truncate_text(f"[provider=cache redactions={redactions}]\n{cached}", max_chars=MAX_OUTPUT_CHARS)
        log_op(
            repo=root.name,
            tool="llm_summarize",
            status="ok",
            duration_ms=timer.elapsed_ms(),
            provider="cache",
            raw_chars=len(raw_text),
            returned_chars=len(out),
            redactions=redactions,
        )
        return out

    effective_allow_training = allow_training or (PRIVACY_MODE != "strict")
    result, provider = _map_reduce_free_llm(
        bounded_text,
        lambda ch, i, n: f"Instruction: {instruction}\n(Part {i}/{n})\n\nContent:\n{ch}",
        allow_training=effective_allow_training,
        task_type=resolved_task,
        merge_instruction=f"Merge these partial findings for '{instruction}' into one concise summary without dropping any file/line reference.",
    )
    if result is None:
        result = _local_fallback_summary(bounded_text)
        status = "fallback"
    else:
        cache.set(cache_key, result)
        status = "truncated" if was_cut else "ok"

    out, _ = truncate_text(f"[provider={provider} redactions={redactions}]\n{result}", max_chars=4000)
    log_op(
        repo=root.name,
        tool="llm_summarize",
        status=status,
        duration_ms=timer.elapsed_ms(),
        provider=provider,
        raw_chars=len(raw_text),
        returned_chars=len(out),
        redactions=redactions,
    )
    return out


def run_check(
    cmd: str,
    repo_path: str | None = None,
    timeout_sec: int = 120,
) -> str:
    """Run lint, build, or test locally and return a free-LLM summary (PASS or exact file:line errors)."""
    timer = OpTimer()
    root = resolve_repo_root(repo_path)
    timeout_sec = max(5, min(timeout_sec, 300))

    unsafe_reason = is_unsafe_command(cmd)
    if unsafe_reason:
        msg = f"[BLOCKED: unsafe command ({unsafe_reason})]"
        log_op(repo=root.name, tool="run_check", status="error", duration_ms=timer.elapsed_ms(), error=unsafe_reason)
        return msg

    try:
        proc = subprocess.run(
            cmd,
            shell=True,
            cwd=str(root),
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            check=False,
        )
        raw_out = (proc.stdout or "") + ("\n" + proc.stderr if proc.stderr else "")
        exit_code = proc.returncode
    except subprocess.TimeoutExpired:
        msg = f"FAIL (timeout after {timeout_sec}s): {cmd}"
        log_op(repo=root.name, tool="run_check", status="error", duration_ms=timer.elapsed_ms(), error="timeout")
        return msg
    except OSError as exc:
        msg = f"FAIL (exec error): {exc}"
        log_op(repo=root.name, tool="run_check", status="error", duration_ms=timer.elapsed_ms(), error=str(exc))
        return msg

    clean_out, redactions = redact_text(raw_out.strip())
    clean_out, inj_count = sanitize_prompt_injection(clean_out)
    redactions += inj_count
    provider = "local"

    if exit_code == 0 and len(clean_out) <= 600:
        tail = "\n".join(clean_out.splitlines()[-8:])
        out = f"PASS (exit=0)\n{tail}".strip()
    else:
        bounded_out, _ = truncate_text(clean_out, max_chars=90_000)
        cache = ResponseCache()
        cache_key = f"chk:{cmd}:{exit_code}:{bounded_out}"
        cached = cache.get(cache_key)
        if cached is not None:
            provider = "cache"
            out = f"{'PASS' if exit_code == 0 else 'FAIL'} (exit={exit_code}, via=cache)\n{cached}"
        else:
            summary, provider = _map_reduce_free_llm(
                bounded_out,
                lambda ch, i, n: (
                    f"Command `{cmd}` exited with code {exit_code} (Part {i}/{n}). "
                    "Summarize in max 10 concise bullet points: overall PASS/FAIL, exact `file:line: error` items, "
                    "test counts if present, and a 1-2 line `Fix hint:` (Reflexion). No filler.\n\n"
                    f"Output:\n{ch}"
                ),
                allow_training=False,
                task_type="coding",
                merge_instruction=(
                    f"Merge these partial check outputs for `{cmd}` (exit={exit_code}) into max 10 bullet points, "
                    "preserving EVERY `file:line: error`, test count, and a 1-2 line `Fix hint:`."
                ),
            )
            if summary:
                cache.set(cache_key, summary)
                out = f"{'PASS' if exit_code == 0 else 'FAIL'} (exit={exit_code}, via={provider})\n{summary}"
            else:
                tail = "\n".join(clean_out.splitlines()[-25:])
                out = f"{'PASS' if exit_code == 0 else 'FAIL'} (exit={exit_code}, local_tail)\n{tail}"

    out, _ = truncate_text(out, max_chars=MAX_OUTPUT_CHARS)
    log_op(
        repo=root.name,
        tool="run_check",
        status="ok" if exit_code == 0 else "error",
        duration_ms=timer.elapsed_ms(),
        provider=provider,
        raw_chars=len(raw_out),
        returned_chars=len(out),
        redactions=redactions,
        error=None if exit_code == 0 else f"exit={exit_code}",
    )
    return out


def detect_stack_checks(root: Path, include_audit: bool = False) -> list[tuple[str, str]]:
    """Detect build/typecheck/lint/test commands for Node or Python repos."""
    checks: list[tuple[str, str]] = []
    pkg_json = root / "package.json"
    if pkg_json.is_file():
        try:
            scripts = json.loads(pkg_json.read_text(encoding="utf-8", errors="ignore")).get("scripts") or {}
        except (OSError, json.JSONDecodeError):
            scripts = {}
        pm = "pnpm" if (root / "pnpm-lock.yaml").is_file() else (
            "yarn" if (root / "yarn.lock").is_file() else (
                "bun" if (root / "bun.lockb").is_file() else "npm"
            )
        )
        for stage in ("typecheck", "lint", "build", "test"):
            if stage in scripts:
                checks.append((stage, f"{pm} run {stage}"))
        if include_audit:
            checks.append(("audit", f"{pm} audit --audit-level=high"))

    if (root / "pyproject.toml").is_file() or (root / "pytest.ini").is_file():
        if (root / "uv.lock").is_file() and shutil.which("uv"):
            checks.append(("pytest", "uv run pytest -q"))
        else:
            checks.append(("pytest", "pytest -q"))

    return checks


def verification_loop(
    repo_path: str | None = None,
    include_audit: bool = False,
    timeout_sec: int = 120,
) -> str:
    """ECC-style pre-commit verification gate: run detected typecheck/lint/build/test + git diff --stat."""
    timer = OpTimer()
    root = resolve_repo_root(repo_path)
    checks = detect_stack_checks(root, include_audit=include_audit)
    results: list[str] = []
    failed = False

    if not checks:
        results.append("No package.json or pyproject.toml checks detected.")
    for label, cmd in checks:
        res = run_check(cmd, repo_path=str(root), timeout_sec=timeout_sec)
        first_line = res.splitlines()[0] if res else "FAIL"
        results.append(f"- **{label}** (`{cmd}`): {first_line}")
        if res.startswith("FAIL"):
            failed = True
            detail = "\n".join(res.splitlines()[1:8])
            if detail:
                results.append(detail)
            break

    if (root / ".git").exists():
        diff_stat = subprocess.run(
            ["git", "diff", "--stat"],
            cwd=str(root),
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        stat_txt = (diff_stat.stdout or "").strip()
        if stat_txt:
            results.append(f"\n### git diff --stat\n```\n{stat_txt}\n```")

    status_label = "FAIL" if failed else "PASS"
    out, _ = truncate_text(f"Verification Loop: **{status_label}** ({root.name})\n\n" + "\n".join(results), max_chars=MAX_OUTPUT_CHARS)
    log_op(
        repo=root.name,
        tool="verification_loop",
        status="error" if failed else "ok",
        duration_ms=timer.elapsed_ms(),
        returned_chars=len(out),
        error="verification_failed" if failed else None,
    )
    return out


def review_git_diff(
    repo_path: str | None = None,
    staged: bool = False,
    focus: str = "all",
) -> str:
    """Review uncommitted (or staged) git diff via Free LLM with DLP redaction, sorted by severity."""
    timer = OpTimer()
    root = resolve_repo_root(repo_path)
    cmd = ["git", "diff", "--cached"] if staged else ["git", "diff"]
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(root),
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return f"git diff failed: {exc}"

    raw_diff = (proc.stdout or "").strip()
    if not raw_diff:
        msg = f"No {'staged ' if staged else ''}changes to review in {root.name}."
        log_op(repo=root.name, tool="review_git_diff", status="empty", duration_ms=timer.elapsed_ms(), returned_chars=len(msg))
        return msg

    clean_diff, redactions = redact_text(raw_diff)
    clean_diff, inj_count = sanitize_prompt_injection(clean_diff)
    redactions += inj_count
    bounded_diff, truncated = truncate_text(clean_diff, max_chars=16_000)

    prompt = (
        f"Review this git diff for `{root.name}` (focus={focus}). "
        "Group findings by severity (`critical > high > medium > low`). "
        "Check: logic bugs, edge cases, error handling, security (injection, auth bypass, hardcoded secrets), "
        "and missing tests. Skip trivial style nitpicks. Max 15 concise bullet points.\n\n"
        f"```diff\n{bounded_diff}\n```"
    )
    review_sys = (
        "You are a senior code reviewer. Be concise, cite file paths and symbols from the diff, "
        "and lead with concrete bugs or security risks."
    )
    ai_review, provider = call_free_llm(
        prompt,
        allow_training=False,
        system_prompt=review_sys,
        task_type="reasoning",
    )
    if ai_review:
        out = f"<!-- review via {provider} | truncated={truncated} | redactions={redactions} -->\n{ai_review}"
    else:
        changed = [l[6:] for l in clean_diff.splitlines() if l.startswith("+++ b/")]
        provider = "local_fallback"
        out = (
            f"<!-- review via local_fallback | redactions={redactions} -->\n"
            f"Changed files ({len(changed)}):\n" + "\n".join(f"- {f}" for f in changed[:20])
        )

    out, _ = truncate_text(out, max_chars=MAX_OUTPUT_CHARS)
    log_op(
        repo=root.name,
        tool="review_git_diff",
        status="ok",
        duration_ms=timer.elapsed_ms(),
        provider=provider,
        raw_chars=len(raw_diff),
        returned_chars=len(out),
        redactions=redactions,
    )
    return out

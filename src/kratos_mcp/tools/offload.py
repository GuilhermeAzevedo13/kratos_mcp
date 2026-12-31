"""Free LLM offload with strict privacy/DLP redaction and TPM/RPM/RPD quota governance."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import time
from collections.abc import Callable
from pathlib import Path

import httpx

from kratos_mcp.config import LLM_TIMEOUT_SEC, MAX_OUTPUT_CHARS, PRIVACY_MODE, resolve_repo_root
from kratos_mcp.core.budget import estimate_tokens, truncate_text
from kratos_mcp.core.cache import ResponseCache
from kratos_mcp.core.local_models import get_local_registry, record_distill_sample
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
            if not text or not text.strip():
                raise ValueError("empty model content")
            gov.update_from_headers(spec.name, resp_headers)
            gov.record_usage(spec.name, est_tokens + estimate_tokens(text))
            return text, spec.name
        except httpx.HTTPStatusError as exc:
            gov.update_from_headers(spec.name, dict(exc.response.headers))
            code = exc.response.status_code
            last_err = f"{spec.name}:http_{code}"
            log_op(repo="free_llm", tool="call_free_llm", status="error", duration_ms=call_timer.elapsed_ms(), provider=spec.name, error=f"http_{code}")
            if code == 429:
                gov.mark_rate_limited(spec.name, cooldown_sec=65)
                continue
            if 500 <= code < 600:
                gov.mark_degraded(spec.name, cooldown_sec=180)
                continue
            if code in (400, 401, 402, 403, 404, 410):
                gov.mark_rate_limited(spec.name, cooldown_sec=3600)
                continue
            return None, last_err
        except (httpx.HTTPError, KeyError, IndexError, ValueError, TypeError, AttributeError) as exc:
            log_op(repo="free_llm", tool="call_free_llm", status="error", duration_ms=call_timer.elapsed_ms(), provider=spec.name, error=f"{type(exc).__name__}: {str(exc)[:120]}")
            if isinstance(exc, httpx.TimeoutException) or (isinstance(exc, ValueError) and str(exc).startswith("empty ")):
                gov.mark_degraded(spec.name, cooldown_sec=180)
            else:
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
    lines = [(i, ln) for i, ln in enumerate(text.splitlines()) if ln.strip()]
    reg = get_local_registry()
    scores: list[tuple[float, int]] = []
    salient = re.compile(r"Traceback|Error:|Exception|FAIL|AssertionError|error TS\d+|[A-Za-z0-9_./-]+\.[A-Za-z]{1,6}:\d+:", re.I)
    stack = re.compile(r'File ".*?", line \d+|^\s+at ')
    for pos, (idx, line) in enumerate(lines):
        score = 3.0 if salient.search(line) else 0.0
        if stack.search(line):
            score += 1.5
        if pos < 120 and reg.is_available("log_salience"):
            prediction = reg.predict_sequence("log_salience", line)
            if prediction:
                score += {"ERROR_CRITICAL": 4.0, "STACK_FRAME": 2.0, "NOISE": -1.0}.get(prediction[0], 0.0)
        scores.append((score, idx))
    selected = {idx for idx, _ in lines[:3]} | {idx for idx, _ in lines[-5:]}
    ranked = sorted(scores, key=lambda item: (-item[0], item[1]))
    top = [idx for score, idx in ranked if score > 0][:15]
    selected.update(top)
    error_indices = [idx for score, idx in ranked if score >= 3.0][:10]
    for idx in error_indices:
        selected.update(j for j, _ in lines if abs(j - idx) <= 1)
    line_map = dict(lines)
    combined = "[Local fallback - no free LLM available/within quota]\n" + "\n".join(line_map[i] for i in sorted(selected))
    out, _ = truncate_text(combined, max_chars=max_chars)
    return out


def llm_summarize(
    source_or_text: str,
    instruction: str = "Summarize concisely with exact file/line references.",
    repo_path: str | None = None,
    allow_training: bool = False,
    task_type: str = "auto",
    local_only: bool = False,
) -> str:
    """Sanitize and summarize a large file or text using free LLMs before returning to Codex."""
    timer = OpTimer()
    root = resolve_repo_root(repo_path)

    candidate = Path(source_or_text).expanduser()
    if not candidate.is_absolute():
        candidate = root / candidate

    is_file_input = candidate.is_file()
    if is_file_input:
        if is_sensitive_path(candidate) and not local_only:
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

    if local_only:
        summary = _local_fallback_summary(bounded_text, max_chars=4000)
        provider = "local_onnx" if get_local_registry().is_available("log_salience") else "local_extractive"
        out, _ = truncate_text(f"[provider={provider} redactions={redactions}]\n{summary}", max_chars=4000)
        log_op(repo=root.name, tool="llm_summarize", status="ok", duration_ms=timer.elapsed_ms(),
               provider=provider, raw_chars=len(raw_text), returned_chars=len(out), redactions=redactions)
        return out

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
                if exit_code != 0:
                    record_distill_sample("log_salience", bounded_out[:4000], summary)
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
        pm = "npm"
        for lock_name, candidate in (("pnpm-lock.yaml", "pnpm"), ("yarn.lock", "yarn"), ("bun.lockb", "bun"), ("bun.lock", "bun")):
            if (root / lock_name).is_file() and shutil.which(candidate):
                pm = candidate
                break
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


def _find_codex_binary() -> str | None:
    found = shutil.which("codex")
    if found:
        return found
    desktop_bin = Path("/usr/lib/chatgpt/resources/codex")
    return str(desktop_bin) if desktop_bin.is_file() else None


def _parse_codex_jsonl(raw_jsonl: str) -> tuple[dict[str, int], list[str]]:
    """Extract cumulative token usage and error messages from `codex exec --json` output."""
    usage = {"input_tokens": 0, "cached_input_tokens": 0, "output_tokens": 0}
    errors: list[str] = []
    for line in raw_jsonl.splitlines():
        s = line.strip()
        if not s.startswith("{"):
            continue
        try:
            ev = json.loads(s)
        except json.JSONDecodeError:
            continue
        if isinstance(ev.get("usage"), dict):
            u = ev["usage"]
            usage["input_tokens"] += int(u.get("input_tokens") or 0)
            usage["cached_input_tokens"] += int(u.get("cached_input_tokens") or 0)
            usage["output_tokens"] += int(u.get("output_tokens") or 0)
        if ev.get("type") in {"error", "turn.failed"} or ev.get("error"):
            err_val = ev.get("message") or ev.get("error") or s[:160]
            if isinstance(err_val, dict):
                err_val = err_val.get("message") or json.dumps(err_val)
            errors.append(str(err_val)[:180])
    return usage, errors


_CODEX_TASK_PROFILES: dict[str, tuple[str, str]] = {
    "trivial": ("gpt-5.6-luna", "low"),
    "explore": ("gpt-6-luna", "medium"),
    "tests": ("gpt-6-luna", "medium"),
    "implement": ("gpt-6-sol", "medium"),
    "architecture": ("gpt-6.2-sol", "high"),
    "security": ("gpt-6.2-sol", "high"),
    "critical": ("gpt-6.3-astra", "xhigh"),
}

_VALID_CODEX_EFFORTS = frozenset({"low", "medium", "high", "xhigh"})


def codex_exec(
    prompt: str,
    repo_path: str | None = None,
    model: str | None = None,
    effort: str | None = None,
    task_kind: str = "implement",
    sandbox: str = "workspace-write",
    timeout_sec: int = 120,
) -> str:
    """Run Codex non-interactively on a compact, surgical prompt with model/effort routing and ops.jsonl logging."""
    import tempfile

    timer = OpTimer()
    root = resolve_repo_root(repo_path)
    codex_bin = _find_codex_binary()
    if not codex_bin:
        msg = "FAIL: codex binary not found in PATH or /usr/lib/chatgpt/resources/codex"
        log_op(repo=root.name, tool="codex_exec", status="error", duration_ms=timer.elapsed_ms(), error="codex_binary_not_found")
        return msg

    if sandbox not in {"read-only", "workspace-write"}:
        msg = f"[BLOCKED: unsupported sandbox mode '{sandbox}'; allowed: read-only, workspace-write]"
        log_op(repo=root.name, tool="codex_exec", status="error", duration_ms=timer.elapsed_ms(), error="invalid_sandbox")
        return msg

    default_model, default_effort = _CODEX_TASK_PROFILES.get(task_kind, _CODEX_TASK_PROFILES["implement"])
    chosen_model = (model or "").strip() or default_model
    chosen_effort = (effort or "").strip().lower() or default_effort
    if chosen_effort not in _VALID_CODEX_EFFORTS:
        chosen_effort = default_effort

    clean_prompt, redactions = redact_text(prompt.strip())
    clean_prompt, inj = sanitize_prompt_injection(clean_prompt)
    redactions += inj
    if not clean_prompt:
        log_op(repo=root.name, tool="codex_exec", status="error", duration_ms=timer.elapsed_ms(), error="empty_prompt")
        return "FAIL: empty prompt"

    with tempfile.NamedTemporaryFile(prefix="kratos_codex_", suffix=".txt", delete=False) as tf:
        last_msg_path = Path(tf.name)

    cmd = [
        codex_bin,
        "exec",
        "-C",
        str(root),
        "-s",
        sandbox,
        "-m",
        chosen_model,
        "-c",
        f'model_reasoning_effort="{chosen_effort}"',
        "--json",
        "-o",
        str(last_msg_path),
        clean_prompt,
    ]

    exit_code = 1
    raw_stdout = ""
    raw_stderr = ""
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(root),
            capture_output=True,
            text=True,
            timeout=max(15, min(timeout_sec, 300)),
            check=False,
        )
        exit_code = proc.returncode
        raw_stdout = proc.stdout or ""
        raw_stderr = proc.stderr or ""
    except subprocess.TimeoutExpired:
        last_msg_path.unlink(missing_ok=True)
        msg = f"FAIL (timeout after {timeout_sec}s): codex exec"
        log_op(repo=root.name, tool="codex_exec", status="error", duration_ms=timer.elapsed_ms(), provider=f"{chosen_model}:{chosen_effort}", redactions=redactions, error="timeout")
        return msg
    except OSError as exc:
        last_msg_path.unlink(missing_ok=True)
        msg = f"FAIL (exec error): {exc}"
        log_op(repo=root.name, tool="codex_exec", status="error", duration_ms=timer.elapsed_ms(), provider=f"{chosen_model}:{chosen_effort}", redactions=redactions, error=str(exc)[:180])
        return msg

    last_msg = ""
    try:
        if last_msg_path.is_file():
            last_msg = last_msg_path.read_text(encoding="utf-8", errors="ignore").strip()
    finally:
        last_msg_path.unlink(missing_ok=True)

    usage, json_errors = _parse_codex_jsonl(raw_stdout)
    total_tok = usage["input_tokens"] + usage["output_tokens"]
    body = last_msg or "\n".join(raw_stderr.splitlines()[-15:]).strip() or "(no output)"
    clean_body, body_red = redact_text(body)
    redactions += body_red

    err_summary = "; ".join(json_errors) if json_errors else (f"exit={exit_code}" if exit_code != 0 else None)
    header = (
        f"<!-- codex_exec | model={chosen_model} ({chosen_effort}) | exit={exit_code} | "
        f"in={usage['input_tokens']} (cached={usage['cached_input_tokens']}) out={usage['output_tokens']} | "
        f"redactions={redactions} -->"
    )
    out, _ = truncate_text(f"{header}\n{clean_body}", max_chars=MAX_OUTPUT_CHARS)
    log_op(
        repo=root.name,
        tool="codex_exec",
        status="ok" if exit_code == 0 else "error",
        duration_ms=timer.elapsed_ms(),
        provider=f"{chosen_model}:{chosen_effort}",
        raw_chars=total_tok,
        returned_chars=len(out),
        redactions=redactions,
        error=err_summary[:180] if err_summary else None,
    )
    return out

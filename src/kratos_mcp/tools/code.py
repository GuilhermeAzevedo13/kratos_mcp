"""Token-saving code exploration tools (overview, search, outline, slice)."""

from __future__ import annotations

import ast
import fnmatch
import os
import re
import shutil
import subprocess
from pathlib import Path

from kratos_mcp.config import DEFAULT_IGNORE_DIRS, MAX_OUTPUT_CHARS, SLICE_MAX_LINES, resolve_repo_root
from kratos_mcp.core.budget import estimate_tokens, truncate_line, truncate_text
from kratos_mcp.core.privacy import is_sensitive_path
from kratos_mcp.core.ranking import bm25_rank
from kratos_mcp.core.telemetry import OpTimer, log_op

_OUTLINE_REGEX = re.compile(
    r"^\s*(?:export\s+(?:default\s+)?)?(?:async\s+)?"
    r"(?:function\s+([A-Za-z0-9_$]+)|"
    r"class\s+([A-Za-z0-9_$]+)|"
    r"(?:const|let|var)\s+([A-Za-z0-9_$]+)\s*=\s*(?:async\s*)?\([^)]*\)\s*=>|"
    r"(?:interface|type|enum)\s+([A-Za-z0-9_$]+)|"
    r"(?:fun|suspend\s+fun)\s+([A-Za-z0-9_$]+)|"
    r"(?:Future<[^>]+>|Widget|void|String|int|bool)\s+([A-Za-z0-9_$]+)\s*\()"
)


def _resolve_target_file(file_path: str, repo_root: Path) -> Path | None:
    p = Path(file_path).expanduser()
    if not p.is_absolute():
        p = repo_root / p
    resolved = p.resolve()
    try:
        resolved.relative_to(repo_root.resolve())
    except ValueError:
        return None
    return resolved


def repo_overview(repo_path: str | None = None, max_depth: int = 2) -> str:
    """Return a compact directory tree and graphify availability for any repository."""
    timer = OpTimer()
    root = resolve_repo_root(repo_path)
    lines: list[str] = [f"Repo: {root}"]
    has_graph = (root / "graphify-out" / "graph.json").is_file()
    lines.append(f"Graphify: {'available (graphify-out/graph.json)' if has_graph else 'not found'}")

    max_depth = max(1, min(max_depth, 4))
    dir_count = 0
    for current_root, dirs, files in os.walk(root):
        rel = Path(current_root).relative_to(root)
        depth = 0 if rel == Path(".") else len(rel.parts)
        dirs[:] = sorted(d for d in dirs if d not in DEFAULT_IGNORE_DIRS and not d.startswith("."))
        if depth > max_depth:
            dirs[:] = []
            continue
        visible_files = [f for f in files if not is_sensitive_path(f)]
        indent = "  " * depth
        label = "." if depth == 0 else rel.name
        lines.append(f"{indent}{label}/ ({len(visible_files)} files)")
        dir_count += 1
        if dir_count >= 80:
            lines.append("... [directory listing capped at 80 entries]")
            break

    out, truncated = truncate_text("\n".join(lines), max_chars=4000)
    log_op(
        repo=root.name,
        tool="repo_overview",
        status="truncated" if truncated else "ok",
        duration_ms=timer.elapsed_ms(),
        raw_chars=len(out),
        returned_chars=len(out),
    )
    return out


def code_search(
    query: str,
    repo_path: str | None = None,
    max_results: int = 20,
    file_glob: str | None = None,
    offset: int = 0,
    path_prefix: str | None = None,
    extension: str | None = None,
) -> str:
    """Search code across a repo with noise filtering, sensitive-file exclusion, and pagination."""
    timer = OpTimer()
    root = resolve_repo_root(repo_path)
    max_results = max(1, min(max_results, 50))
    offset = max(0, offset)
    collect_cap = max(5000, offset + max_results + 1)
    matches: list[str] = []
    prefix = path_prefix.replace("\\", "/").removeprefix("./").strip("/") if path_prefix else None
    suffix = ("." + extension.lstrip(".")).lower() if extension else None

    def matches_path(path: str) -> bool:
        normalized = path.replace("\\", "/")
        return (not prefix or normalized == prefix or normalized.startswith(prefix + "/")) and (
            not suffix or normalized.lower().endswith(suffix)
        )

    rg_bin = shutil.which("rg")
    if rg_bin:
        cmd = [rg_bin, "-n", "--no-heading", "--color", "never", "-m", "3", "--max-count", "3"]
        for d in DEFAULT_IGNORE_DIRS:
            cmd.extend(["--glob", f"!{d}/**"])
        if file_glob:
            cmd.extend(["--glob", file_glob])
        cmd.extend(["--", query, str(root)])
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=10, check=False)
        for line in proc.stdout.splitlines():
            rel_line = line.replace(str(root) + os.sep, "", 1)
            path_part = rel_line.split(":", 1)[0]
            if is_sensitive_path(path_part) or not matches_path(path_part):
                continue
            matches.append(truncate_line(rel_line))
            if len(matches) >= collect_cap:
                break
    else:
        try:
            pattern = re.compile(query, re.IGNORECASE)
        except re.error:
            pattern = re.compile(re.escape(query), re.IGNORECASE)

        for current_root, dirs, files in os.walk(root):
            dirs[:] = [d for d in dirs if d not in DEFAULT_IGNORE_DIRS]
            for fname in files:
                if file_glob and not fnmatch.fnmatch(fname, file_glob):
                    continue
                fpath = Path(current_root) / fname
                rel = fpath.relative_to(root)
                if is_sensitive_path(rel) or not matches_path(rel.as_posix()):
                    continue
                try:
                    if fpath.stat().st_size > 512_000:
                        continue
                    text = fpath.read_text(encoding="utf-8", errors="ignore")
                except OSError:
                    continue
                for idx, line in enumerate(text.splitlines(), start=1):
                    if pattern.search(line):
                        matches.append(truncate_line(f"{rel}:{idx}: {line.strip()}"))
                        if len(matches) >= collect_cap:
                            break
                if len(matches) >= collect_cap:
                    break
            if len(matches) >= collect_cap:
                break
    candidates = []
    for match in matches:
        parsed = re.match(r"^(.*?):\d+:(.*)$", match)
        path, symbol_line = parsed.groups() if parsed else ("", match)
        candidates.append({"display": match, "text": symbol_line, "boost_text": f"{path} {symbol_line}"})
    matches = [item["display"] for item in bm25_rank(query, candidates)]
    page = matches[offset : offset + max_results]
    has_more = len(matches) > offset + max_results

    if not page:
        msg = f"No matches for '{query}' in {root.name} (offset={offset})."
        log_op(
            repo=root.name,
            tool="code_search",
            status="empty",
            duration_ms=timer.elapsed_ms(),
            returned_chars=len(msg),
        )
        return msg

    body = "\n".join(page)
    if has_more:
        body += f"\n... [more matches available; call code_search with offset={offset + max_results}]"

    out, truncated = truncate_text(body, max_chars=6000)
    log_op(
        repo=root.name,
        tool="code_search",
        status="truncated" if truncated else "ok",
        duration_ms=timer.elapsed_ms(),
        raw_chars=len("\n".join(matches)),
        returned_chars=len(out),
    )
    return out


def code_outline(file_path: str, repo_path: str | None = None) -> str:
    """Return classes, functions, and symbols with line numbers without reading function bodies."""
    timer = OpTimer()
    root = resolve_repo_root(repo_path)
    target = _resolve_target_file(file_path, root)

    if target is None or is_sensitive_path(target):
        log_op(repo=root.name, tool="code_outline", status="error", duration_ms=timer.elapsed_ms(), error="blocked path")
        return "[BLOCKED: sensitive or out-of-repo path]"
    if not target.is_file():
        log_op(repo=root.name, tool="code_outline", status="error", duration_ms=timer.elapsed_ms(), error="file not found")
        return f"File not found: {target}"

    text = target.read_text(encoding="utf-8", errors="ignore")
    raw_chars = len(text)
    symbols: list[str] = [f"Outline: {target}"]

    if target.suffix == ".py":
        try:
            tree = ast.parse(text)
            for node in ast.walk(tree):
                if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                    kind = "class" if isinstance(node, ast.ClassDef) else "def"
                    symbols.append(f"L{node.lineno}: {kind} {node.name}")
        except SyntaxError:
            pass
    else:
        for idx, line in enumerate(text.splitlines(), start=1):
            m = _OUTLINE_REGEX.match(line)
            if m:
                symbols.append(f"L{idx}: {truncate_line(line.strip(), 120)}")

    if len(symbols) == 1:
        symbols.append("(no top-level symbols detected; use code_read_slice)")

    out, truncated = truncate_text("\n".join(symbols[:120]), max_chars=5000)
    log_op(
        repo=root.name,
        tool="code_outline",
        status="truncated" if truncated else "ok",
        duration_ms=timer.elapsed_ms(),
        raw_chars=raw_chars,
        returned_chars=len(out),
    )
    return out


def _detect_block_end(all_lines: list[str], start: int, max_lines: int) -> int:
    """Expand end_line to cover the full logical function/block when expand_block=True."""
    total = len(all_lines)
    limit = min(total, start + max_lines - 1)
    first = all_lines[start - 1]
    base_indent = len(first) - len(first.lstrip())

    brace_depth = first.count("{") - first.count("}")
    saw_brace = "{" in first

    for idx in range(start + 1, limit + 1):
        line = all_lines[idx - 1]
        stripped = line.strip()
        if not stripped:
            continue
        if saw_brace:
            brace_depth += line.count("{") - line.count("}")
            if brace_depth <= 0:
                return idx
        elif "{" in line:
            saw_brace = True
            brace_depth += line.count("{") - line.count("}")
        else:
            indent = len(line) - len(line.lstrip())
            if indent <= base_indent and not stripped.startswith(("#", "@", ")", "]", "}")):
                return idx - 1
    return limit


def code_read_slice(
    file_path: str,
    start_line: int = 1,
    end_line: int = 120,
    repo_path: str | None = None,
    expand_block: bool = False,
) -> str:
    """Read an exact line range (or full logical block with expand_block=True), capped at SLICE_MAX_LINES."""
    timer = OpTimer()
    root = resolve_repo_root(repo_path)
    target = _resolve_target_file(file_path, root)

    if target is None or is_sensitive_path(target):
        log_op(repo=root.name, tool="code_read_slice", status="error", duration_ms=timer.elapsed_ms(), error="blocked path")
        return "[BLOCKED: sensitive or out-of-repo path]"
    if not target.is_file():
        log_op(repo=root.name, tool="code_read_slice", status="error", duration_ms=timer.elapsed_ms(), error="file not found")
        return f"File not found: {target}"

    text = target.read_text(encoding="utf-8", errors="ignore")
    all_lines = text.splitlines()
    total_lines = len(all_lines)
    start = max(1, min(start_line, max(1, total_lines)))
    if expand_block and total_lines > 0:
        end = _detect_block_end(all_lines, start, SLICE_MAX_LINES)
    else:
        end = min(total_lines, max(start, min(end_line, start + SLICE_MAX_LINES - 1)))

    sliced = [f"L{i}: {truncate_line(all_lines[i - 1], 240)}" for i in range(start, end + 1)]
    header = f"File: {target} (lines {start}-{end} of {total_lines})"
    out, truncated = truncate_text(header + "\n" + "\n".join(sliced), max_chars=MAX_OUTPUT_CHARS)

    log_op(
        repo=root.name,
        tool="code_read_slice",
        status="truncated" if truncated else "ok",
        duration_ms=timer.elapsed_ms(),
        raw_chars=len(text),
        returned_chars=len(out),
    )
    return out


_CODE_EXTS = frozenset({".py", ".ts", ".tsx", ".js", ".jsx", ".go", ".dart", ".kt", ".java"})
_IMPORT_RE = re.compile(
    r"""(?:^\s*(?:import|from)\s+([A-Za-z0-9_./@-]+)|require\(['"]([^'"]+)['"]\)|from\s+['"]([^'"]+)['"])""",
    re.MULTILINE,
)
_LEGACY_RE = re.compile(r"\b(LEGACY|HACK|FIXME|DO NOT TOUCH|WORKAROUND|XXX)\b", re.IGNORECASE)


def _iter_source_files(root: Path, max_files: int = 400) -> list[Path]:
    found: list[Path] = []
    for current_root, dirs, files in os.walk(root):
        dirs[:] = sorted(d for d in dirs if d not in DEFAULT_IGNORE_DIRS and not d.startswith("."))
        for fname in sorted(files):
            p = Path(current_root) / fname
            if p.suffix.lower() in _CODE_EXTS and not is_sensitive_path(p):
                found.append(p)
                if len(found) >= max_files:
                    return found
    return found


def _extract_symbols_compact(path: Path, text: str, limit: int = 6) -> list[str]:
    syms: list[str] = []
    if path.suffix.lower() == ".py":
        try:
            tree = ast.parse(text)
            for node in ast.walk(tree):
                if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                    syms.append(f"{node.name}:{node.lineno}")
                    if len(syms) >= limit:
                        break
            return syms
        except SyntaxError:
            pass
    for idx, line in enumerate(text.splitlines(), start=1):
        m = _OUTLINE_REGEX.match(line)
        if m:
            name = next((g for g in m.groups() if g), None)
            if name:
                syms.append(f"{name}:{idx}")
                if len(syms) >= limit:
                    break
    return syms


def _build_dependency_graph(root: Path, files: list[Path]) -> tuple[dict[str, set[str]], dict[str, str], dict[str, int]]:
    rel_map = {f.relative_to(root).as_posix(): f for f in files}
    stem_index: dict[str, list[str]] = {}
    for rel in rel_map:
        stem = Path(rel).stem
        if stem not in {"index", "__init__", "main"}:
            stem_index.setdefault(stem, []).append(rel)

    edges: dict[str, set[str]] = {rel: set() for rel in rel_map}
    texts: dict[str, str] = {}
    line_counts: dict[str, int] = {}

    for rel, fpath in rel_map.items():
        text = fpath.read_text(encoding="utf-8", errors="ignore")
        texts[rel] = text
        line_counts[rel] = len(text.splitlines())
        for m in _IMPORT_RE.finditer(text):
            raw_imp = next((g for g in m.groups() if g), "")
            if not raw_imp:
                continue
            token = raw_imp.split("/")[-1].split(".")[-1]
            for target_rel in stem_index.get(token, []):
                if target_rel != rel:
                    edges[rel].add(target_rel)
    return edges, texts, line_counts


def repo_map(
    repo_path: str | None = None,
    token_budget: int = 2500,
    focus: str | None = None,
) -> str:
    """Zero-LLM PageRank repository map ranking core files & symbols within a token budget."""
    timer = OpTimer()
    root = resolve_repo_root(repo_path)
    files = _iter_source_files(root)
    if not files:
        msg = f"No source files found in {root}"
        log_op(repo=root.name, tool="repo_map", status="empty", duration_ms=timer.elapsed_ms(), returned_chars=len(msg))
        return msg

    edges, texts, line_counts = _build_dependency_graph(root, files)
    nodes = list(edges.keys())
    n = len(nodes)
    focus_terms = [t.strip().lower() for t in (focus or "").split(",") if t.strip()]

    # Personalized PageRank (d=0.85, 15 iterations)
    base_weights = {
        node: (10.0 if any(ft in node.lower() for ft in focus_terms) else 1.0)
        for node in nodes
    }
    w_sum = sum(base_weights.values()) or 1.0
    ranks = {node: base_weights[node] / w_sum for node in nodes}
    inbound: dict[str, list[str]] = {node: [] for node in nodes}
    for src, dsts in edges.items():
        for dst in dsts:
            inbound[dst].append(src)

    d = 0.85
    for _ in range(15):
        new_ranks: dict[str, float] = {}
        for node in nodes:
            in_sum = sum(ranks[src] / max(1, len(edges[src])) for src in inbound[node])
            new_ranks[node] = (1.0 - d) * (base_weights[node] / w_sum) + d * in_sum
        ranks = new_ranks

    ranked_nodes = sorted(nodes, key=lambda nd: (ranks[nd], line_counts[nd]), reverse=True)
    header = (
        f"# Repo Map: {root.name} (PageRank, 0 LLM tokens)\n"
        f"- Files: {n} | Internal edges: {sum(len(v) for v in edges.values())} | Budget: ~{token_budget} tok\n"
    )
    out_lines = [header]
    used_tokens = estimate_tokens(header)
    included = 0

    for node in ranked_nodes:
        syms = _extract_symbols_compact(root / node, texts[node])
        sym_str = f" | Symbols: {', '.join(syms)}" if syms else ""
        entry = f"- `{node}` ({line_counts[node]}L, rank={ranks[node]:.4f}){sym_str}"
        tok = estimate_tokens(entry)
        if used_tokens + tok > token_budget and included >= 5:
            break
        out_lines.append(entry)
        used_tokens += tok
        included += 1

    if included < n:
        out_lines.append(f"\n> _{n - included} lower-priority files omitted to fit {token_budget}-token budget._")

    out = "\n".join(out_lines)
    log_op(
        repo=root.name,
        tool="repo_map",
        status="ok",
        duration_ms=timer.elapsed_ms(),
        raw_chars=sum(len(t) for t in texts.values()),
        returned_chars=len(out),
    )
    return out


def detect_hotspots(repo_path: str | None = None, max_results: int = 20) -> str:
    """Detect legacy/high-risk hotspots (LEGACY/HACK markers, large files, deep nesting, high fan-in)."""
    timer = OpTimer()
    root = resolve_repo_root(repo_path)
    files = _iter_source_files(root)
    if not files:
        return f"No source files found in {root}"

    edges, texts, line_counts = _build_dependency_graph(root, files)
    fan_in: dict[str, int] = {node: 0 for node in edges}
    for dsts in edges.values():
        for dst in dsts:
            fan_in[dst] = fan_in.get(dst, 0) + 1

    hotspots: list[tuple[int, str, list[str]]] = []
    for node, text in texts.items():
        reasons: list[str] = []
        score = 0
        lines = line_counts[node]
        if lines > 400:
            reasons.append(f"{lines}L (large)")
            score += 2
        if fan_in.get(node, 0) >= 5:
            reasons.append(f"fan-in={fan_in[node]} (high coupling)")
            score += 2

        marker_hits: list[str] = []
        deep_nest = False
        for idx, line in enumerate(text.splitlines(), start=1):
            m = _LEGACY_RE.search(line)
            if m and len(marker_hits) < 3:
                marker_hits.append(f"{m.group(1).upper()}@L{idx}")
            if not deep_nest and (line.startswith(" " * 24) or line.startswith("\t" * 6)):
                deep_nest = True

        if marker_hits:
            reasons.append(", ".join(marker_hits))
            score += 3
        if deep_nest:
            reasons.append("deep-nesting")
            score += 1

        if score >= 2:
            hotspots.append((score, node, reasons))

    hotspots.sort(key=lambda item: (item[0], line_counts[item[1]]), reverse=True)
    if not hotspots:
        msg = f"No high-risk hotspots detected in {root.name}."
        log_op(repo=root.name, tool="detect_hotspots", status="empty", duration_ms=timer.elapsed_ms(), returned_chars=len(msg))
        return msg

    cap = max(1, min(max_results, 40))
    lines_out = [f"# Legacy & Risk Hotspots ({root.name}) — tread carefully before refactoring:"]
    for score, node, reasons in hotspots[:cap]:
        lines_out.append(f"- `{node}` [score={score}]: {'; '.join(reasons)}")
    out, truncated = truncate_text("\n".join(lines_out), max_chars=MAX_OUTPUT_CHARS)
    log_op(
        repo=root.name,
        tool="detect_hotspots",
        status="truncated" if truncated else "ok",
        duration_ms=timer.elapsed_ms(),
        returned_chars=len(out),
    )
    return out

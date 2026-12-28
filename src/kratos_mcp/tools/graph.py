"""Universal Graphify tools working on any repo with graphify-out/graph.json."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from collections import deque
from pathlib import Path

from kratos_mcp.config import GRAPH_DEFAULT_BUDGET, resolve_repo_root
from kratos_mcp.core.budget import truncate_text
from kratos_mcp.core.telemetry import OpTimer, log_op


def _graph_paths(repo_root: Path) -> tuple[Path, Path]:
    out_dir = repo_root / "graphify-out"
    return out_dir / "graph.json", out_dir / "GRAPH_REPORT.md"


def graph_summary(repo_path: str | None = None) -> str:
    """Return a compact summary of the repository's knowledge graph (god nodes & stats)."""
    timer = OpTimer()
    root = resolve_repo_root(repo_path)
    graph_json, report_md = _graph_paths(root)

    if not graph_json.is_file():
        msg = f"No graphify-out/graph.json in {root}. Use repo_overview/code_search or run `graphify {root}`."
        log_op(repo=root.name, tool="graph_summary", status="empty", duration_ms=timer.elapsed_ms(), returned_chars=len(msg))
        return msg

    raw_size = graph_json.stat().st_size
    if report_md.is_file():
        report_text = report_md.read_text(encoding="utf-8", errors="ignore")
        head = "\n".join(report_text.splitlines()[:70])
        out, truncated = truncate_text(f"Repo: {root.name} (graph.json {raw_size // 1024}KB)\n{head}", max_chars=4000)
        log_op(
            repo=root.name,
            tool="graph_summary",
            status="truncated" if truncated else "ok",
            duration_ms=timer.elapsed_ms(),
            raw_chars=raw_size,
            returned_chars=len(out),
        )
        return out

    data = json.loads(graph_json.read_text(encoding="utf-8", errors="ignore"))
    nodes = data.get("nodes", [])
    edges = data.get("links", data.get("edges", []))
    out = f"Repo: {root.name} | nodes={len(nodes)} | edges={len(edges)} | graph.json={raw_size // 1024}KB"
    log_op(repo=root.name, tool="graph_summary", status="ok", duration_ms=timer.elapsed_ms(), raw_chars=raw_size, returned_chars=len(out))
    return out


def _local_graph_bfs(graph_json: Path, question: str, budget_tokens: int) -> str:
    """Fast local BFS over graph.json when graphify CLI query is unavailable."""
    data = json.loads(graph_json.read_text(encoding="utf-8", errors="ignore"))
    nodes = {n.get("id"): n for n in data.get("nodes", []) if "id" in n}
    edges = data.get("links", data.get("edges", []))

    terms = [t.lower() for t in re.findall(r"[A-Za-z0-9_]{3,}", question)]
    adj: dict[str, list[tuple[str, str]]] = {}
    for e in edges:
        src, dst = e.get("source"), e.get("target")
        rel = e.get("relation", e.get("label", "relates"))
        if src in nodes and dst in nodes:
            adj.setdefault(src, []).append((dst, rel))
            adj.setdefault(dst, []).append((src, rel))

    scored: list[tuple[int, str]] = []
    for nid, n in nodes.items():
        hay = f"{nid} {n.get('label', '')} {n.get('source_file', '')}".lower()
        score = sum(1 for t in terms if t in hay)
        if score > 0:
            scored.append((score, nid))
    scored.sort(reverse=True)

    if not scored:
        return f"No matching graph nodes for '{question}'."

    visited: set[str] = set()
    queue: deque[tuple[str, int]] = deque((nid, 0) for _, nid in scored[:5])
    lines: list[str] = []
    max_chars = max(800, budget_tokens * 4)

    while queue and len("\n".join(lines)) < max_chars:
        nid, depth = queue.popleft()
        if nid in visited or depth > 2:
            continue
        visited.add(nid)
        n = nodes[nid]
        label = n.get("label", nid)
        src_file = n.get("source_file", "")
        lines.append(f"- [{n.get('type', 'node')}] {label}" + (f" ({src_file})" if src_file else ""))
        for nbr, rel in adj.get(nid, [])[:6]:
            lines.append(f"  --{rel}--> {nodes[nbr].get('label', nbr)}")
            if nbr not in visited:
                queue.append((nbr, depth + 1))

    out, _ = truncate_text("\n".join(lines), max_chars=max_chars)
    return out


def graph_query(
    question: str,
    repo_path: str | None = None,
    budget: int = GRAPH_DEFAULT_BUDGET,
    mode: str = "bfs",
) -> str:
    """Query the repo's knowledge graph with a strict token budget."""
    timer = OpTimer()
    root = resolve_repo_root(repo_path)
    graph_json, _ = _graph_paths(root)
    budget = max(200, min(budget, 2500))

    if not graph_json.is_file():
        msg = f"No graphify-out/graph.json in {root}."
        log_op(repo=root.name, tool="graph_query", status="empty", duration_ms=timer.elapsed_ms(), returned_chars=len(msg))
        return msg

    raw_size = graph_json.stat().st_size
    graphify_bin = shutil.which("graphify")
    out = ""
    if graphify_bin:
        cmd = [graphify_bin, "query", question, "--graph", str(graph_json), "--budget", str(budget)]
        if mode.lower() == "dfs":
            cmd.append("--dfs")
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=15, check=False)
            if proc.returncode == 0 and proc.stdout.strip():
                out = proc.stdout.strip()
        except (OSError, subprocess.SubprocessError):
            out = ""

    if not out:
        out = _local_graph_bfs(graph_json, question, budget)

    out, truncated = truncate_text(out, max_chars=budget * 4)
    log_op(
        repo=root.name,
        tool="graph_query",
        status="truncated" if truncated else "ok",
        duration_ms=timer.elapsed_ms(),
        raw_chars=raw_size,
        returned_chars=len(out),
    )
    return out

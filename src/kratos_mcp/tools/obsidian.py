"""Obsidian vault tools for external long-term project memory."""

from __future__ import annotations

from datetime import datetime
import hashlib
import json
import re
from pathlib import Path

from kratos_mcp.config import OBSIDIAN_VAULT, STATE_DIR, resolve_repo_root
from kratos_mcp.core.budget import truncate_line, truncate_text
from kratos_mcp.core.privacy import is_sensitive_path, redact_text
from kratos_mcp.core.ranking import bm25_rank, tokenize_terms
from kratos_mcp.core.telemetry import OpTimer, log_op


def _safe_vault_path(note_path: str) -> Path | None:
    vault = OBSIDIAN_VAULT.resolve()
    rel = Path(note_path)
    if rel.is_absolute():
        target = rel.resolve()
    else:
        target = (vault / rel).resolve()
    try:
        target.relative_to(vault)
    except ValueError:
        return None
    return target


def obsidian_search(
    query: str,
    scope: str | None = None,
    max_results: int = 10,
    folder: str | None = None,
    tag: str | None = None,
    modified_after: str | None = None,
) -> str:
    """Search markdown notes in the Obsidian vault, returning only paths and short snippets."""
    timer = OpTimer()
    vault = OBSIDIAN_VAULT.resolve()
    if not vault.is_dir():
        msg = f"Obsidian vault not found at {vault}"
        log_op(repo="obsidian", tool="obsidian_search", status="error", duration_ms=timer.elapsed_ms(), error=msg)
        return msg

    search_root = (vault / scope).resolve() if scope else vault
    if not search_root.is_dir():
        search_root = vault

    try:
        pattern = re.compile(query, re.IGNORECASE)
    except re.error:
        pattern = re.compile(re.escape(query), re.IGNORECASE)

    candidates: list[dict] = []
    max_results = max(1, min(max_results, 30))
    folder_prefix = folder.strip("/ ") if folder else None
    wanted_tag = tag.lstrip("#").lower() if tag else None
    after = datetime.strptime(modified_after, "%Y-%m-%d").timestamp() if modified_after else None

    md_files = sorted(
        (m for m in search_root.rglob("*.md") if ".obsidian" not in m.parts and not is_sensitive_path(m)),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )

    for md in md_files:
        rel = md.relative_to(vault)
        rel_str = rel.as_posix()
        if folder_prefix and not (rel_str == folder_prefix or rel_str.startswith(folder_prefix + "/")):
            continue
        if after is not None and md.stat().st_mtime <= after:
            continue
        path_match = bool(pattern.search(str(rel)))
        try:
            text = md.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        lines = text.splitlines()
        headings = " ".join(line for line in lines if line.lstrip().startswith("#"))
        frontmatter = ""
        if lines and lines[0].strip() == "---":
            end = next((idx for idx, line in enumerate(lines[1:], 1) if line.strip() == "---"), 0)
            if end:
                frontmatter = " ".join(lines[1:end])
                if wanted_tag:
                    tag_lines = lines[1:end]
                    tags: list[str] = []
                    for pos, raw in enumerate(tag_lines):
                        match = re.match(r"^tags:\s*(.*)$", raw)
                        if not match:
                            continue
                        value = match.group(1).strip()
                        if value.startswith("["):
                            tags = [part.strip(" '\"#") for part in value.strip("[]").split(",")]
                        elif value:
                            tags = [value.strip(" '\"#")]
                        else:
                            for next_line in tag_lines[pos + 1:]:
                                item = re.match(r"^\s+-\s+(.+)$", next_line)
                                if not item:
                                    break
                                tags.append(item.group(1).strip(" '\"#"))
                        break
                    if wanted_tag not in (item.lower() for item in tags):
                        continue
        if wanted_tag and not frontmatter:
            continue
        boost_text = f"{rel} {headings} {frontmatter}"
        title_links = f"{md.stem} {rel} " + " ".join(re.findall(r"\[\[([^\]]+)\]\]", text))
        if path_match:
            candidates.append({"display": f"{rel}: [title match]", "text": str(rel), "boost_text": boost_text, "title_links": title_links})
        for idx, line in enumerate(lines, start=1):
            if pattern.search(line):
                candidates.append({"display": truncate_line(f"{rel}:{idx}: {line.strip()}", 160), "text": line, "boost_text": boost_text, "title_links": title_links})

    if not candidates:
        msg = f"No Obsidian notes matching '{query}'."
        log_op(repo="obsidian", tool="obsidian_search", status="empty", duration_ms=timer.elapsed_ms(), returned_chars=len(msg))
        return msg

    bm25_order = bm25_rank(query, candidates)
    ranks = {id(item): 1 / (60 + rank) for rank, item in enumerate(bm25_order, 1)}
    terms = set(tokenize_terms(query))
    title_order = sorted(
        (item for item in candidates if terms & set(tokenize_terms(item["title_links"]))),
        key=lambda item: -len(terms & set(tokenize_terms(item["title_links"]))),
    )
    for rank, item in enumerate(title_order, 1):
        ranks[id(item)] += 1 / (60 + rank)
    results = [item["display"] for item in sorted(bm25_order, key=lambda item: -ranks[id(item)])[:max_results]]
    out, truncated = truncate_text("\n".join(results), max_chars=4000)
    log_op(repo="obsidian", tool="obsidian_search", status="truncated" if truncated else "ok", duration_ms=timer.elapsed_ms(), returned_chars=len(out))
    return out


def obsidian_read_section(note_path: str, heading: str | None = None) -> str:
    """Read a specific heading section (or top 80 lines) from an Obsidian note."""
    timer = OpTimer()
    target = _safe_vault_path(note_path)
    if target is None or is_sensitive_path(note_path):
        log_op(repo="obsidian", tool="obsidian_read_section", status="error", duration_ms=timer.elapsed_ms(), error="invalid or sensitive path")
        return "[BLOCKED: invalid note path]"
    if not target.is_file():
        log_op(repo="obsidian", tool="obsidian_read_section", status="empty", duration_ms=timer.elapsed_ms(), error="not found")
        return f"Note not found: {note_path}"

    text = target.read_text(encoding="utf-8", errors="ignore")
    lines = text.splitlines()
    if not heading:
        out, truncated = truncate_text("\n".join(lines[:80]), max_chars=4000)
        log_op(repo="obsidian", tool="obsidian_read_section", status="truncated" if truncated else "ok", duration_ms=timer.elapsed_ms(), raw_chars=len(text), returned_chars=len(out))
        return out

    target_h = heading.strip().lstrip("#").strip().lower()
    in_section = False
    section_level = 0
    captured: list[str] = []

    for line in lines:
        m = re.match(r"^(#{1,6})\s+(.*)$", line)
        if m:
            lvl = len(m.group(1))
            title = m.group(2).strip().lower()
            if in_section and lvl <= section_level:
                break
            if not in_section and title == target_h:
                in_section = True
                section_level = lvl
                captured.append(line)
                continue
        elif in_section:
            captured.append(line)

    if not captured:
        msg = f"Heading '{heading}' not found in {note_path}."
        log_op(repo="obsidian", tool="obsidian_read_section", status="empty", duration_ms=timer.elapsed_ms(), raw_chars=len(text), returned_chars=len(msg))
        return msg

    out, truncated = truncate_text("\n".join(captured), max_chars=4000)
    log_op(repo="obsidian", tool="obsidian_read_section", status="truncated" if truncated else "ok", duration_ms=timer.elapsed_ms(), raw_chars=len(text), returned_chars=len(out))
    return out


_NOTE_STOPWORDS = frozenset({
    "para", "como", "mais", "sobre", "entre", "isso", "esse", "esta", "este",
    "pelo", "pela", "pelos", "pelas", "quando", "onde", "qual", "quais",
    "with", "from", "that", "this", "have", "will", "your", "into", "only",
    "none", "true", "false", "null", "spec", "plan", "tasks", "notes",
    "related", "context", "repo", "repos", "date", "harness", "codex",
    "claude", "opencode", "created", "updated", "section", "existing",
})


_SYNONYM_GROUPS: tuple[tuple[str, ...], ...] = (
    ("autenticacao", "auth", "login", "rbac", "permissao", "permissoes", "permission", "permissions"),
    ("paginacao", "paginado", "pagination", "page", "cursor", "offset"),
    ("relatorio", "relatorios", "report", "reports"),
    ("usuario", "usuarios", "user", "users"),
    ("banco", "database", "azure", "sql", "postgres", "query"),
    ("erro", "erros", "error", "errors", "falha", "bug", "troubleshooting"),
    ("busca", "buscar", "pesquisa", "search", "filtro", "filtros", "filter", "filters"),
    ("exportacao", "exportar", "export", "csv", "json"),
    ("agente", "agentes", "agent", "agents", "subagent"),
    ("grafo", "graph", "wikilink", "conexao", "conexoes"),
    ("arquitetura", "architecture", "service", "controller", "repository", "servico", "repositorio"),
    ("auditoria", "audit", "log", "logs"),
)

_SYNONYM_MAP: dict[str, str] = {
    term: group[0]
    for group in _SYNONYM_GROUPS
    for term in group
}


def _extract_note_tokens(text: str) -> set[str]:
    raw = set(re.findall(r"[a-zA-Z0-9_-]{4,}", text.lower()))
    tokens: set[str] = set()
    for t in raw:
        if t in _NOTE_STOPWORDS or t.isdigit():
            continue
        tokens.add(_SYNONYM_MAP.get(t, t))
    return tokens


def find_related_notes(
    query_text: str,
    exclude_path: Path | None = None,
    vault_dir: Path | None = None,
    max_links: int = 5,
) -> list[tuple[str, str]]:
    """Find related markdown notes in the Obsidian vault by weighted token overlap."""
    vault = (vault_dir or OBSIDIAN_VAULT).resolve()
    if not vault.is_dir():
        return []

    query_tokens = _extract_note_tokens(query_text)
    if not query_tokens:
        return []

    excl = exclude_path.resolve() if exclude_path else None
    scored: list[tuple[int, float, str, str]] = []

    for md in vault.rglob("*.md"):
        if ".obsidian" in md.parts or is_sensitive_path(md):
            continue
        resolved = md.resolve()
        if excl is not None and resolved == excl:
            continue
        try:
            text = md.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue

        rel = md.relative_to(vault)
        header_text = f"{rel.as_posix()} " + " ".join(
            re.findall(r"^#{1,6}\s+(.*)$", text, flags=re.MULTILINE)
        )
        header_tokens = _extract_note_tokens(header_text)
        body_tokens = _extract_note_tokens(text[:6000])

        score = (2 * len(query_tokens & header_tokens)) + len(query_tokens & body_tokens)
        if score < 2:
            continue

        link_target = rel.with_suffix("").as_posix()
        display = f"{md.parent.name}/{md.stem}" if md.stem in {"spec", "plan", "tasks"} else md.stem
        try:
            mtime = md.stat().st_mtime
        except OSError:
            mtime = 0.0
        scored.append((score, mtime, link_target, display))

    scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
    return [(target, display) for _, _, target, display in scored[:max_links]]


def format_related_notes_section(links: list[tuple[str, str]], existing_text: str = "") -> str:
    """Build a deduplicated Related Notes markdown list preserving any existing wikilinks."""
    seen_targets: set[str] = set()
    lines: list[str] = []

    if existing_text:
        m = re.search(r"(?ms)^##\s+Related Notes\s*\n(.*?)(?=^#{1,2}\s+|\Z)", existing_text)
        if m:
            for line in m.group(1).splitlines():
                stripped = line.strip()
                if "[[" in stripped and "]]" in stripped:
                    target_m = re.search(r"\[\[([^|\]]+)", stripped)
                    if target_m:
                        seen_targets.add(target_m.group(1).strip())
                    lines.append(stripped if stripped.startswith("-") else f"- {stripped}")

    for target, display in links:
        if target in seen_targets:
            continue
        seen_targets.add(target)
        lines.append(f"- [[{target}|{display}]]")

    return "\n".join(lines)


def _slugify_topic(text: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9_-]+", "-", text.strip().lower()).strip("-")
    return slug[:48] or "topic"


def _is_off_topic_section(
    existing_text: str,
    note_stem: str,
    clean_heading: str,
    content: str,
    tags: str | None,
) -> bool:
    """Return True when adding a new ## heading whose topic has <2 shared tokens with the existing note."""
    if clean_heading.lower() == "related notes":
        return False
    existing_headings = [
        h.strip().lower()
        for h in re.findall(r"^##\s+(.*)$", existing_text, flags=re.MULTILINE)
        if h.strip().lower() != "related notes"
    ]
    if not existing_headings or clean_heading.lower() in existing_headings:
        return False

    body_wo_related = re.sub(
        r"(?ms)^##\s+Related Notes\s*\n.*?(?=^#{1,2}\s+|\Z)",
        "",
        existing_text,
    )
    stem_tokens = _extract_note_tokens(note_stem)
    existing_tokens = _extract_note_tokens(body_wo_related) - stem_tokens
    new_tokens = _extract_note_tokens(f"{clean_heading} {tags or ''} {content[:1500]}") - stem_tokens
    if not existing_tokens or not new_tokens:
        return False
    return len(existing_tokens & new_tokens) < 2


def _find_best_fitting_note(
    clean_heading: str,
    content: str,
    tags: str | None,
    scope_dir: Path,
    exclude_path: Path,
    vault_dir: Path | None = None,
) -> Path | None:
    """Scan existing notes in scope_dir (or vault) to find where this topic already fits."""
    vault = (vault_dir or OBSIDIAN_VAULT).resolve()
    if not vault.is_dir() or not scope_dir.is_dir():
        return None
    search_root = scope_dir
    excl = exclude_path.resolve()
    query_tokens = _extract_note_tokens(f"{clean_heading} {tags or ''} {content[:1500]}")
    best_path: Path | None = None
    best_score = 0

    for md in search_root.rglob("*.md"):
        if ".obsidian" in md.parts or is_sensitive_path(md):
            continue
        if md.resolve() == excl:
            continue
        try:
            text = md.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        headings = [
            h.strip().lower()
            for h in re.findall(r"^##\s+(.*)$", text, flags=re.MULTILINE)
            if h.strip().lower() != "related notes"
        ]
        if clean_heading.lower() in headings:
            return md.resolve()
        body_wo_related = re.sub(
            r"(?ms)^##\s+Related Notes\s*\n.*?(?=^#{1,2}\s+|\Z)",
            "",
            text,
        )
        note_tokens = _extract_note_tokens(f"{md.stem} " + " ".join(headings) + " " + body_wo_related[:1500])
        overlap = len(query_tokens & note_tokens)
        if overlap >= 3 and overlap > best_score:
            best_score = overlap
            best_path = md.resolve()
    return best_path


def obsidian_link_graph(
    target_path: Path,
    query_text: str,
    vault_dir: Path | None = None,
    extra_links: list[tuple[str, str]] | None = None,
    bidirectional: bool = True,
) -> list[tuple[str, str]]:
    """Centralized pipeline: find related notes, update target's ## Related Notes, and add backlinks."""
    vault = (vault_dir or OBSIDIAN_VAULT).resolve()
    target = target_path.resolve()
    if not target.is_file():
        return []

    related = find_related_notes(query_text, exclude_path=target, vault_dir=vault)
    combined: list[tuple[str, str]] = list(extra_links or [])
    seen = {t for t, _ in combined}
    for pair in related:
        if pair[0] not in seen:
            combined.append(pair)
            seen.add(pair[0])

    if not combined:
        return []

    target_text = target.read_text(encoding="utf-8", errors="ignore")
    rel_body = format_related_notes_section(combined, existing_text=target_text)
    if rel_body:
        target.write_text(
            _upsert_section(target_text, "Related Notes", f"## Related Notes\n\n{rel_body}\n"),
            encoding="utf-8",
        )

    if bidirectional:
        target_rel = target.relative_to(vault).with_suffix("").as_posix()
        target_disp = f"{target.parent.name}/{target.stem}" if target.stem in {"spec", "plan", "tasks"} else target.stem
        for rel_no_ext, _ in combined:
            peer = (vault / f"{rel_no_ext}.md").resolve()
            if not peer.is_file() or peer == target:
                continue
            try:
                peer.relative_to(vault)
            except ValueError:
                continue
            peer_text = peer.read_text(encoding="utf-8", errors="ignore")
            peer_body = format_related_notes_section([(target_rel, target_disp)], existing_text=peer_text)
            if peer_body:
                peer.write_text(
                    _upsert_section(peer_text, "Related Notes", f"## Related Notes\n\n{peer_body}\n"),
                    encoding="utf-8",
                )

    _sync_graph_colors(vault, [target.relative_to(vault).as_posix()])
    return combined


_CORE_COLOR_GROUPS: list[tuple[str, int]] = [
    ("tag:#hub", int("06b6d4", 16)),           # Cyan: hub / MOC notes
    ("tag:#fix", int("ef4444", 16)),           # Red: troubleshooting / lessons learned
    ("tag:#topic", int("f59e0b", 16)),         # Amber: atomic decentralized notes
    ("path:Archive", int("64748b", 16)),       # Slate: archived historical notes
    ("path:Troubleshooting", int("ef4444", 16)),
    ("path:Specs", int("a855f7", 16)),         # Purple: specs, plans, tasks
    ("path:Appis", int("3b82f6", 16)),         # Blue: Appis repos
    ("path:Projects", int("10b981", 16)),      # Emerald: personal/MCP projects
]

_EXTENDED_COLOR_PALETTE: list[int] = [
    int("f43f5e", 16),  # Rose
    int("6366f1", 16),  # Indigo
    int("14b8a6", 16),  # Teal
    int("f97316", 16),  # Orange
    int("ec4899", 16),  # Pink
    int("84cc16", 16),  # Lime
    int("0ea5e9", 16),  # Sky
    int("8b5cf6", 16),  # Violet
]


def _sync_graph_colors(vault: Path, rel_paths: list[str] | None = None) -> None:
    """Ensure .obsidian/graph.json has best-practice role/folder colorGroups, auto-assigning colors to new folders."""
    obsidian_dir = vault / ".obsidian"
    if not obsidian_dir.is_dir():
        return
    graph_path = obsidian_dir / "graph.json"
    try:
        cfg = json.loads(graph_path.read_text(encoding="utf-8")) if graph_path.is_file() else {}
    except (OSError, json.JSONDecodeError):
        cfg = {}

    groups: list[dict] = list(cfg.get("colorGroups") or [])
    existing_queries = {g.get("query") for g in groups if isinstance(g, dict)}
    used_rgbs = {
        (g.get("color") or {}).get("rgb")
        for g in groups
        if isinstance(g, dict) and isinstance(g.get("color"), dict)
    }

    changed = False
    # Prepend/ensure core best-practice groups (hub/topic roles before broad folder paths)
    core_to_add = [
        {"query": q, "color": {"a": 1, "rgb": rgb}}
        for q, rgb in _CORE_COLOR_GROUPS
        if q not in existing_queries
    ]
    if core_to_add:
        groups = core_to_add + groups
        for item in core_to_add:
            existing_queries.add(item["query"])
            used_rgbs.add(item["color"]["rgb"])
        changed = True

    # Auto-assign deterministic colors to any new top-level folders
    candidates = list(rel_paths or [])
    for item in vault.iterdir():
        if item.is_dir() and not item.name.startswith("."):
            candidates.append(f"{item.name}/")

    for rel in candidates:
        parts = Path(rel).parts
        if len(parts) < 2 and not rel.endswith("/"):
            continue
        top_folder = parts[0]
        if not top_folder or top_folder.startswith("."):
            continue
        query = f"path:{top_folder}"
        if query in existing_queries:
            continue
        available = [c for c in _EXTENDED_COLOR_PALETTE if c not in used_rgbs]
        palette = available or _EXTENDED_COLOR_PALETTE
        rgb = palette[sum(ord(ch) for ch in top_folder) % len(palette)]
        groups.append({"query": query, "color": {"a": 1, "rgb": rgb}})
        existing_queries.add(query)
        used_rgbs.add(rgb)
        changed = True

    if changed or cfg.get("collapse-color-groups") is not False:
        cfg["collapse-color-groups"] = False
        cfg["colorGroups"] = groups
        graph_path.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")


def _infer_tags(rel_path: str, extra_tags: str | None = None, role_tag: str | None = None) -> list[str]:
    tags: list[str] = []
    parts = Path(rel_path).parts
    if len(parts) >= 2:
        top = _slugify_topic(parts[0])
        if top == "specs":
            tags.append("spec")
        elif top == "projects":
            tags.append("project")
        elif top == "troubleshooting":
            tags.append("fix")
        elif top and top != "topic":
            tags.append(top)
    if role_tag:
        tags.append(role_tag)
    if extra_tags:
        m = re.search(r"keywords=([^|\n]+)", extra_tags)
        if m:
            for kw in m.group(1).split(","):
                clean_kw = _slugify_topic(kw)
                if clean_kw and clean_kw != "topic" and clean_kw not in tags:
                    tags.append(clean_kw)
    return list(dict.fromkeys(tags))


def _extract_repo_from_tags(extra_tags: str | None) -> str | None:
    if not extra_tags:
        return None
    m = re.search(r"repos?=([^|\n]+)", extra_tags)
    return m.group(1).strip() if m else None


def _ensure_frontmatter(
    text: str,
    new_tags: list[str],
    *,
    repo: str | None = None,
    aliases: list[str] | None = None,
    status: str = "active",
) -> str:
    if not new_tags and not repo and not aliases:
        return text
    today = datetime.now().strftime("%Y-%m-%d")
    fm_match = re.match(r"^---\n(.*?)\n---\n?", text, flags=re.DOTALL)
    existing_tags: list[str] = []
    existing_aliases: list[str] = []
    existing_status = status
    existing_repo = repo
    other_lines: list[str] = []

    if fm_match:
        fm_body = fm_match.group(1)
        rest = text[fm_match.end():]
        tags_m = re.search(r"(?ms)^tags:\s*\n((?:\s*-\s*[^\n]+\n?)*)", fm_body)
        if tags_m:
            existing_tags = re.findall(r"^\s*-\s*([^\s#]+)", tags_m.group(1), flags=re.MULTILINE)
        aliases_m = re.search(r"(?ms)^aliases:\s*\n((?:\s*-\s*[^\n]+\n?)*)", fm_body)
        if aliases_m:
            existing_aliases = [a.strip() for a in re.findall(r"^\s*-\s*(.+)$", aliases_m.group(1), flags=re.MULTILINE)]
        st_m = re.search(r"^status:\s*(.+)$", fm_body, flags=re.MULTILINE)
        if st_m:
            existing_status = st_m.group(1).strip()
        rp_m = re.search(r"^repo:\s*(.+)$", fm_body, flags=re.MULTILINE)
        if rp_m and not existing_repo:
            existing_repo = rp_m.group(1).strip()

        cleaned = re.sub(r"(?ms)^(?:tags|aliases):\s*\n(?:\s*-\s*[^\n]+\n?)*", "", fm_body)
        for line in cleaned.splitlines():
            if not re.match(r"^(?:status|updated_at|repo):", line.strip()):
                if line.strip():
                    other_lines.append(line)
    else:
        rest = text

    merged_tags = list(dict.fromkeys(existing_tags + new_tags))
    merged_aliases = list(dict.fromkeys(existing_aliases + (aliases or [])))
    fm_lines = list(other_lines)
    fm_lines.append(f"status: {existing_status}")
    fm_lines.append(f"updated_at: {today}")
    if existing_repo:
        fm_lines.append(f"repo: {existing_repo}")
    if merged_aliases:
        fm_lines.append("aliases:")
        fm_lines.extend(f"  - {a}" for a in merged_aliases)
    if merged_tags:
        fm_lines.append("tags:")
        fm_lines.extend(f"  - {t}" for t in merged_tags)

    return "---\n" + "\n".join(fm_lines) + "\n---\n\n" + rest.lstrip("\n")


def _prune_broken_wikilinks(text: str, vault: Path) -> tuple[str, int]:
    """Remove broken [[target|...]] entries inside ## Related Notes when the target file no longer exists."""
    m = re.search(r"(?ms)^##\s+Related Notes\s*\n(.*?)(?=^#{1,2}\s+|\Z)", text)
    if not m:
        return text, 0
    pruned = 0
    kept_lines: list[str] = []
    for line in m.group(1).splitlines():
        target_m = re.search(r"\[\[([^|\]]+)", line)
        if target_m:
            rel_no_ext = target_m.group(1).strip()
            candidate = (vault / f"{rel_no_ext}.md").resolve()
            if not candidate.is_file():
                pruned += 1
                continue
        kept_lines.append(line)
    if pruned == 0:
        return text, 0
    body = "\n".join(l for l in kept_lines if l.strip())
    if body:
        return _upsert_section(text, "Related Notes", f"## Related Notes\n\n{body}\n"), pruned
    # Remove empty Related Notes section
    updated = text[:m.start()] + text[m.end():]
    return updated.rstrip() + "\n", pruned


def _maybe_update_folder_moc(vault: Path, folder: Path) -> Path | None:
    """Create or update <Folder>/_Index.md when a top-level non-Specs/Archive folder has >=5 notes."""
    try:
        rel_folder = folder.resolve().relative_to(vault.resolve())
    except ValueError:
        return None
    if len(rel_folder.parts) != 1:
        return None
    top_name = rel_folder.parts[0]
    if top_name.startswith(".") or top_name.lower() in {"specs", "archive"}:
        return None

    notes = sorted(
        m for m in folder.rglob("*.md")
        if ".obsidian" not in m.parts and m.name != "_Index.md" and not is_sensitive_path(m)
    )
    if len(notes) < 5:
        return None

    moc_path = (folder / "_Index.md").resolve()
    links = "\n".join(
        f"- [[{n.relative_to(vault).with_suffix('').as_posix()}|{n.stem}]]"
        for n in notes
    )
    body = f"# {top_name} — Index (MOC)\n\n## Notes ({len(notes)})\n\n{links}\n"
    body = _ensure_frontmatter(body, _infer_tags(f"{top_name}/_Index.md", role_tag="hub"))
    moc_path.write_text(body, encoding="utf-8")
    return moc_path


def _compact_long_note(target: Path, vault: Path, max_lines: int = 300) -> Path | None:
    """Archive older ## sections when a note exceeds max_lines, keeping the 2 most recent sections."""
    text = target.read_text(encoding="utf-8", errors="ignore")
    lines = text.splitlines()
    if len(lines) <= max_lines:
        return None

    fm_match = re.match(r"^---\n.*?\n---\n?", text, flags=re.DOTALL)
    fm_prefix = fm_match.group(0) if fm_match else ""
    body = text[fm_match.end():] if fm_match else text

    rel_sec_m = re.search(r"(?ms)^##\s+Related Notes\s*\n.*?(?=^#{1,2}\s+|\Z)", body)
    rel_block = rel_sec_m.group(0).strip() if rel_sec_m else ""
    body_wo_rel = (body[:rel_sec_m.start()] + body[rel_sec_m.end():]) if rel_sec_m else body

    parts = re.split(r"(?m)(?=^##\s+)", body_wo_rel.strip())
    header_part = parts[0].strip() if parts and not parts[0].startswith("## ") else f"# {target.stem}"
    sections = [p.strip() for p in parts if p.startswith("## ")]
    if len(sections) < 4:
        return None

    archived_sections = sections[:-2]
    kept_sections = sections[-2:]

    archive_path = (vault / "Archive" / f"{target.stem}-archive.md").resolve()
    archive_path.parent.mkdir(parents=True, exist_ok=True)
    archive_existing = archive_path.read_text(encoding="utf-8", errors="ignore") if archive_path.is_file() else f"# {target.stem} (Archive)\n"
    archive_text = archive_existing.rstrip() + "\n\n" + "\n\n".join(archived_sections) + "\n"
    archive_text = _ensure_frontmatter(archive_text, ["archive"], status="archived")
    archive_path.write_text(archive_text, encoding="utf-8")

    arch_rel = archive_path.relative_to(vault).with_suffix("").as_posix()
    new_active = f"{fm_prefix}{header_part}\n\n" + "\n\n".join(kept_sections) + "\n"
    if rel_block:
        new_active += f"\n{rel_block}\n"
    new_active = _upsert_section(
        new_active,
        "Related Notes",
        f"## Related Notes\n\n{format_related_notes_section([(arch_rel, f'{target.stem} (Archive)')], existing_text=new_active)}\n",
    )
    target.write_text(new_active, encoding="utf-8")
    return archive_path


def _upsert_section(existing: str, clean_heading: str, new_block: str) -> str:
    lines = existing.splitlines()
    out_lines: list[str] = []
    replaced = False
    skipping = False
    target_level = 2

    for line in lines:
        m = re.match(r"^(#{1,6})\s+(.*)$", line)
        if m:
            lvl = len(m.group(1))
            title = m.group(2).strip().lower()
            if skipping and lvl <= target_level:
                skipping = False
            if not replaced and title == clean_heading.lower():
                out_lines.append(new_block.rstrip())
                replaced = True
                skipping = True
                target_level = lvl
                continue
        if not skipping:
            out_lines.append(line)

    if not replaced:
        if out_lines and out_lines[-1].strip():
            out_lines.append("")
        out_lines.append(new_block.rstrip())

    return "\n".join(out_lines) + "\n"


def obsidian_upsert_note(
    note_path: str,
    heading: str,
    content: str,
    tags: str | None = None,
) -> str:
    """Create or update a ## heading section in an Obsidian note with optional contextual tags and related wikilinks."""
    timer = OpTimer()
    if not note_path.endswith(".md"):
        note_path = f"{note_path}.md"
    target = _safe_vault_path(note_path)
    if target is None or is_sensitive_path(note_path):
        log_op(repo="obsidian", tool="obsidian_upsert_note", status="error", duration_ms=timer.elapsed_ms(), error="invalid or sensitive path")
        return "[BLOCKED: invalid note path]"

    target.parent.mkdir(parents=True, exist_ok=True)
    clean_heading = heading.strip().lstrip("#").strip()
    ctx_line = f"> Context: {tags.strip()}\n\n" if tags and tags.strip() else ""
    new_block = f"## {clean_heading}\n\n{ctx_line}{content.strip()}\n"

    vault = OBSIDIAN_VAULT.resolve()
    is_new = not target.is_file()
    existing = "" if is_new else target.read_text(encoding="utf-8", errors="ignore")

    if not is_new and _is_off_topic_section(existing, target.stem, clean_heading, content, tags):
        sub_scope = target.parent / target.stem
        existing_fit = _find_best_fitting_note(
            clean_heading, content, tags, scope_dir=sub_scope, exclude_path=target, vault_dir=vault
        )
        split_target = existing_fit or (sub_scope / f"{_slugify_topic(clean_heading)}.md").resolve()
        split_target.parent.mkdir(parents=True, exist_ok=True)
        split_rel_md = split_target.relative_to(vault).as_posix()
        hub_rel_no_ext = target.relative_to(vault).with_suffix("").as_posix()

        split_is_new = not split_target.is_file()
        split_existing = "" if split_is_new else split_target.read_text(encoding="utf-8", errors="ignore")
        split_updated = (
            f"# {clean_heading}\n\n{new_block}"
            if split_is_new
            else _upsert_section(split_existing, clean_heading, new_block)
        )
        split_updated = _ensure_frontmatter(
            split_updated,
            _infer_tags(split_rel_md, tags, role_tag="topic"),
            repo=_extract_repo_from_tags(tags),
        )
        split_target.write_text(split_updated, encoding="utf-8")
        _compact_long_note(split_target, vault)

        linked = obsidian_link_graph(
            split_target,
            f"{clean_heading} {tags or ''} {content[:2000]}",
            vault_dir=vault,
            extra_links=[(hub_rel_no_ext, target.stem)],
            bidirectional=True,
        )
        _maybe_update_folder_moc(vault, target.parent)
        peer_count = max(0, len(linked) - 1)
        verb = "Routed" if existing_fit else "Decentralized"
        msg = (
            f"{verb} off-topic section '## {clean_heading}' to {split_rel_md} "
            f"(linked to {note_path} and {peer_count} related notes)."
        )
        log_op(repo="obsidian", tool="obsidian_upsert_note", status="ok", duration_ms=timer.elapsed_ms(), returned_chars=len(msg))
        return msg

    updated = f"# {target.stem}\n\n{new_block}" if is_new else _upsert_section(existing, clean_heading, new_block)
    rel_md = target.relative_to(vault).as_posix()
    if clean_heading.lower() != "related notes":
        updated = _ensure_frontmatter(
            updated,
            _infer_tags(rel_md, tags),
            repo=_extract_repo_from_tags(tags),
        )
    target.write_text(updated, encoding="utf-8")
    _compact_long_note(target, vault)
    _sync_graph_colors(vault, [rel_md])

    linked: list[tuple[str, str]] = []
    if clean_heading.lower() != "related notes":
        linked = obsidian_link_graph(
            target,
            f"{target.stem} {clean_heading} {tags or ''} {content[:2000]}",
            vault_dir=vault,
            bidirectional=True,
        )
        _maybe_update_folder_moc(vault, target.parent)

    action = "Created" if is_new else "Updated"
    link_suffix = f" (linked {len(linked)} related notes)" if linked else ""
    msg = (
        f"{action} {note_path} with section '## {clean_heading}'{link_suffix}."
        if is_new
        else f"{action} '{clean_heading}' in {note_path}{link_suffix}."
    )
    log_op(repo="obsidian", tool="obsidian_upsert_note", status="ok", duration_ms=timer.elapsed_ms(), returned_chars=len(msg))
    return msg


def obsidian_reindex_graph(
    vault_dir: Path | None = None,
    prune_broken: bool = True,
    build_mocs: bool = True,
    incremental: bool = True,
) -> str:
    """Reindex changed notes (or the entire vault), links, frontmatter, and MOCs."""
    timer = OpTimer()
    vault = (vault_dir or OBSIDIAN_VAULT).resolve()
    if not vault.is_dir():
        msg = f"Obsidian vault not found at {vault}"
        log_op(repo="obsidian", tool="obsidian_reindex_graph", status="error", duration_ms=timer.elapsed_ms(), error=msg)
        return msg

    notes = sorted(
        m for m in vault.rglob("*.md")
        if ".obsidian" not in m.parts and not is_sensitive_path(m)
    )
    state_path = STATE_DIR / "obsidian_index_state.json"
    try:
        state = json.loads(state_path.read_text(encoding="utf-8")) if state_path.is_file() else {}
        if not isinstance(state, dict):
            state = {}
    except (OSError, json.JSONDecodeError):
        state = {}
    vault_key = str(vault)
    previous = state.get(vault_key, {}) if incremental else {}
    if not isinstance(previous, dict):
        previous = {}
    initial_hashes: dict[str, str] = {}
    for md in notes:
        try:
            initial_hashes[md.relative_to(vault).as_posix()] = hashlib.sha256(md.read_bytes()).hexdigest()
        except OSError:
            continue
    # Deleted files can leave broken links in otherwise unchanged notes.
    if set(previous) - set(initial_hashes):
        previous = {}
    changed = {rel for rel, digest in initial_hashes.items() if previous.get(rel) != digest}
    skipped_notes = len(initial_hashes) - len(changed)
    pruned_total = 0
    compacted_total = 0
    mocs_updated = 0

    for md in notes:
        rel = md.relative_to(vault).as_posix()
        if rel not in changed:
            continue
        role = (
            "hub"
            if (md.parent / md.stem).is_dir() or md.name == "_Index.md"
            else ("topic" if md.parent.parent != vault and not rel.lower().startswith(("specs/", "archive/")) else None)
        )
        if not md.is_file():
            continue
        try:
            text = md.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        if prune_broken:
            text, pruned = _prune_broken_wikilinks(text, vault)
            pruned_total += pruned
        text = _ensure_frontmatter(text, _infer_tags(rel, role_tag=role))
        if text != md.read_text(encoding="utf-8", errors="ignore"):
            md.write_text(text, encoding="utf-8")
        if _compact_long_note(md, vault):
            compacted_total += 1

    # Re-scan after possible compaction archive creation
    all_notes = sorted(
        m for m in vault.rglob("*.md")
        if ".obsidian" not in m.parts and not is_sensitive_path(m)
    )
    for md in all_notes:
        if md.name == "_Index.md":
            continue
        rel = md.relative_to(vault).as_posix()
        if incremental and rel not in changed and rel in initial_hashes:
            continue
        if not md.is_file():
            continue
        try:
            text = md.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        obsidian_link_graph(md, f"{md.stem} {rel} {text[:1500]}", vault_dir=vault, bidirectional=True)

    if build_mocs and (changed or not incremental):
        for item in sorted(vault.iterdir()):
            if item.is_dir() and _maybe_update_folder_moc(vault, item):
                mocs_updated += 1

    _sync_graph_colors(vault)

    orphans = 0
    final_notes = sorted(
        m for m in vault.rglob("*.md")
        if ".obsidian" not in m.parts and not is_sensitive_path(m)
    )
    final_hashes: dict[str, str] = {}
    for md in final_notes:
        rel = md.relative_to(vault).as_posix()
        try:
            content = md.read_bytes()
        except OSError:
            continue
        final_hashes[rel] = hashlib.sha256(content).hexdigest()
        if b"[[" not in content:
            orphans += 1

    state[vault_key] = final_hashes
    state_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = state_path.with_suffix(".tmp")
    temp_path.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
    temp_path.replace(state_path)

    msg = (
        f"Reindexed {len(final_notes)} notes | pruned {pruned_total} broken links | "
        f"compacted {compacted_total} long notes | updated {mocs_updated} MOCs | orphans: {orphans} | "
        f"updated_notes: {len(changed)} | skipped_notes: {skipped_notes}."
    )
    log_op(repo="obsidian", tool="obsidian_reindex_graph", status="ok", duration_ms=timer.elapsed_ms(), returned_chars=len(msg))
    return msg


def obsidian_capture_idea(
    title: str,
    summary: str,
    problem_or_opportunity: str | None = None,
    next_steps: list[str] | None = None,
    raw_transcript: str | None = None,
    project: str | None = None,
    origin: str = "voice",
    status: str = "seed",
    tags: list[str] | None = None,
    reindex_graph: bool = True,
) -> str:
    """Capture a redacted idea and connect it to the vault graph."""
    timer = OpTimer()
    if not title or not title.strip() or not summary or not summary.strip():
        raise ValueError("title and summary must be non-empty")
    if origin not in {"voice", "text"}:
        raise ValueError("origin must be voice or text")
    if status not in {"seed", "validated", "in-progress", "archived"}:
        raise ValueError("invalid idea status")

    clean_title = redact_text(title.strip())[0]
    clean_summary = redact_text(summary.strip())[0]
    clean_problem = redact_text(problem_or_opportunity.strip())[0] if problem_or_opportunity else None
    clean_steps = [redact_text(step.strip())[0] for step in (next_steps or []) if step.strip()]
    clean_transcript = redact_text(raw_transcript.strip())[0] if raw_transcript else None
    clean_project = redact_text(project.strip())[0] if project and project.strip() else None
    today = datetime.now().strftime("%Y-%m-%d")
    rel_path = f"Ideas/{today}-{_slugify_topic(clean_title)}.md"
    target = _safe_vault_path(rel_path)
    moc = _safe_vault_path("Ideas/_MOC_Ideas.md")
    if target is None or moc is None or is_sensitive_path(target) or is_sensitive_path(moc):
        log_op(repo="obsidian", tool="obsidian_capture_idea", status="error", duration_ms=timer.elapsed_ms(), error="invalid or sensitive path")
        return "[BLOCKED: invalid note path]"

    idea_tags = ["idea", f"origin/{origin}"]
    if clean_project:
        idea_tags.append("project")
    for tag in tags or []:
        normalized = "/".join(_slugify_topic(part) for part in tag.split("/") if part.strip())
        if normalized and normalized != "topic":
            idea_tags.append(normalized)
    idea_tags = list(dict.fromkeys(idea_tags))
    fm = ["---", "type: idea", f"status: {status}", f"origin: {origin}"]
    if clean_project:
        fm.append(f"project: {json.dumps(clean_project, ensure_ascii=False)}")
    fm.extend([f"created_at: {today}", "tags:", *(f"  - {tag}" for tag in idea_tags), "---"])
    sections = ["\n".join(fm), f"# {clean_title}", f"## Ideia Central\n\n{clean_summary}"]
    if clean_problem:
        sections.append(f"## Problema / Oportunidade\n\n{clean_problem}")
    if clean_steps:
        sections.append("## Próximos Passos\n\n" + "\n".join(f"- [ ] {step}" for step in clean_steps))
    if clean_transcript:
        sections.append(f"## Transcrição Original\n\n{clean_transcript}")

    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("\n\n".join(sections) + "\n", encoding="utf-8")
    seed_text = " ".join([clean_title, clean_summary, clean_problem or "", clean_project or ""])
    linked = obsidian_link_graph(target, seed_text)
    entry = f"- [[{target.relative_to(OBSIDIAN_VAULT.resolve()).with_suffix('').as_posix()}|{clean_title}]] ({status}, {origin})"
    existing = moc.read_text(encoding="utf-8") if moc.is_file() else "# Ideias\n"
    if entry not in existing:
        moc.write_text(existing.rstrip() + "\n\n" + entry + "\n", encoding="utf-8")
    if reindex_graph:
        obsidian_reindex_graph()
    msg = f"Captured {rel_path} (linked {len(linked)} related notes)."
    log_op(repo="obsidian", tool="obsidian_capture_idea", status="ok", duration_ms=timer.elapsed_ms(), returned_chars=len(msg))
    return msg


def record_lesson(
    title: str,
    stack_tag: str,
    cause: str,
    action: str,
    repo_path: str | None = None,
) -> str:
    """Record a structured root-cause lesson in Obsidian Troubleshooting/ (tag:#fix) linked to the repo."""
    slug = _slugify_topic(title)
    repo_name = resolve_repo_root(repo_path).name if repo_path else "general"
    clean_tag = _slugify_topic(stack_tag)
    body = (
        f"- **Stack:** `{stack_tag}`\n"
        f"- **Repo:** `{repo_name}`\n"
        f"- **Root Cause:** {cause.strip()}\n"
        f"- **Action / Fix:** {action.strip()}"
    )
    return obsidian_upsert_note(
        f"Troubleshooting/{slug}.md",
        title.strip(),
        body,
        tags=f"repo={repo_name} | keywords=fix,troubleshooting,{clean_tag},{slug}",
    )

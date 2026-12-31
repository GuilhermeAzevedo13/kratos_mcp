#!/usr/bin/env python3
"""Build privacy-redacted training datasets from local Kratos sources."""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

from kratos_mcp.config import CODEX_SESSIONS_DIR, LOG_DIR, OBSIDIAN_VAULT, STATE_DIR
from kratos_mcp.core.privacy import is_sensitive_path, redact_text

DEFAULT_BUFFER = STATE_DIR / "distill_buffer.jsonl"
OUT_FILES = ("router.jsonl", "issues.jsonl", "retriever_pairs.jsonl", "ner_guard.jsonl", "log_salience.jsonl")
EDIT_INTENT = re.compile(r"\b(?:code[ -]?edit|implement\w*|fix\w*|debug\w*|refactor\w*|test\w*|creat\w*|deploy\w*|modif\w*|writ\w*|build\w*)\b", re.I)
NER_HINT = re.compile(r"(?i)\b[a-z0-9_./-]+\.(?:py|js|ts|md|json|toml)\b|\bhttps?://[^\s)\]>]+|\b(?:[A-Za-z_]\w*\.)+[A-Za-z_]\w*\b|\[REDACTED[^]]*\]")


def clean(value: Any) -> str:
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False) if value is not None else ""
    return redact_text(text)[0]


def read_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    if not path.is_file() or is_sensitive_path(path):
        return ()
    def rows() -> Iterable[dict[str, Any]]:
        try:
            with path.open(encoding="utf-8", errors="replace") as stream:
                for line in stream:
                    try:
                        value = json.loads(line)
                        if isinstance(value, dict):
                            yield value
                    except json.JSONDecodeError:
                        continue
        except OSError:
            return
    return rows()


def nested_text(value: Any) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        return "\n".join(filter(None, (nested_text(item) for item in value)))
    if isinstance(value, dict):
        for key in ("text", "content", "message"):
            if key in value:
                return nested_text(value[key])
        return ""
    return ""


def session_rows(codex_dir: Path, out: dict[str, list[dict[str, Any]]], counts: Counter[str]) -> None:
    if not codex_dir.is_dir():
        return
    for path in sorted(codex_dir.rglob("*.jsonl")):
        if is_sensitive_path(path):
            continue
        for row in read_jsonl(path):
            payload = row.get("payload", row)
            if not isinstance(payload, dict):
                continue
            kind = str(row.get("type", payload.get("type", ""))).lower()
            role = str(payload.get("role", payload.get("speaker", ""))).lower()
            if role != "user" and "user" not in kind:
                continue
            raw = nested_text(payload.get("content", payload.get("message", payload.get("text", ""))))
            text = clean(raw[:1500]).strip()
            if len(text) < 10:
                continue
            if text:
                label = "FREE_AI" if len(text) < 140 and not EDIT_INTENT.search(text) and "```" not in text else "CODEX"
                out["router.jsonl"].append({"text": text, "label": label, "source": path.name})
                counts["session_user_messages"] += 1
                counts["session_tokens_estimate"] += len(text.split())
                counts["session_referenced_files"] += len(re.findall(r"(?:[A-Za-z]:)?[/\\][\w./\\-]+|\b[\w.-]+\.(?:py|js|ts|md|json|toml)\b", text))


def note_sections(text: str) -> list[tuple[str, str]]:
    lines = text.splitlines()
    sections: list[tuple[str, str]] = []
    heading = Path("note").stem
    body: list[str] = []
    for line in lines:
        match = re.match(r"^#{1,6}\s+(.+?)\s*#*\s*$", line)
        if match:
            if body:
                sections.append((heading, "\n".join(body).strip()))
            heading, body = match.group(1), []
        elif line.startswith("> Context:"):
            if body:
                sections.append((heading, "\n".join(body).strip()))
            heading, body = line[len("> Context:"):].strip(), []
        else:
            body.append(line)
    if body:
        sections.append((heading, "\n".join(body).strip()))
    return [(h, b) for h, b in sections if b]


def lexical_score(query: str, text: str) -> float:
    terms = set(re.findall(r"\w+", query.lower()))
    words = re.findall(r"\w+", text.lower())
    return sum(words.count(term) for term in terms) / max(1, len(words) ** 0.5)


def dedupe_rows(rows: list[dict[str, Any]], *, spans: bool = False) -> list[dict[str, Any]]:
    seen: set[Any] = set()
    unique = []
    for row in rows:
        key = (row["text"], json.dumps(row["spans"], sort_keys=True)) if spans else row["text"]
        if key not in seen:
            seen.add(key)
            unique.append(row)
    return unique


def mine(args: argparse.Namespace) -> tuple[dict[str, list[dict[str, Any]]], Counter[str]]:
    datasets = {name: [] for name in OUT_FILES}
    counts: Counter[str] = Counter()
    notes: list[tuple[Path, str]] = []
    if args.vault.is_dir():
        for path in sorted(args.vault.rglob("*.md")):
            if ".obsidian" in path.parts or is_sensitive_path(path):
                continue
            try:
                notes.append((path, path.read_text(encoding="utf-8", errors="replace")))
            except OSError:
                continue
    clean_notes = [(path, clean(text)) for path, text in notes]
    note_tokens = [
        (path, Counter(re.findall(r"\w+", text[:1200].lower())), text[:600])
        for path, text in clean_notes if text.strip()
    ]
    note_spans: Counter[Path] = Counter()
    negative_candidates: list[str] = []
    for path, text in clean_notes:
        negative_candidates.extend(line.strip() for line in text.splitlines() if line.strip() and not NER_HINT.search(line))
        rel = str(path.relative_to(args.vault))
        sections = note_sections(text)
        for heading, body in sections:
            if rel.startswith(("Troubleshooting/", "Projects/")):
                priority = "P0" if re.search(r"(?i)critical|fatal|security", body) else "P1" if re.search(r"(?i)error|bug|failure", body) else "P2"
                kind = "bug" if re.search(r"(?i)bug|error|fix|failure", body) else "feature" if re.search(r"(?i)feature|add|support", body) else "refactor"
                datasets["issues.jsonl"].append({"text": heading + "\n" + body, "priority": priority, "kind": kind})
        for heading, body in sections:
            query = heading
            links = re.findall(r"\[\[([^]|#]+)", body)
            if links:
                query += " " + " ".join(Path(link).stem for link in links)
            query_tokens = Counter(re.findall(r"\w+", query.lower()))
            candidates = []
            for other_path, other_tokens, other_body in note_tokens[:40]:
                if other_path == path:
                    continue
                overlap = sum(count * other_tokens.get(token, 0) for token, count in query_tokens.items())
                candidates.append((overlap, other_path, other_body))
            positive_overlap = max((score for score, _, _ in candidates), default=0)
            negative = next((body for score, _, body in sorted(candidates, key=lambda item: (-item[0], str(item[1]))) if score > 0), "")
            if not negative and candidates:
                negative = candidates[0][2]
            if body.strip():
                datasets["retriever_pairs.jsonl"].append({"query": query, "positive": body, "negative": negative, "source": rel})
        for match in re.finditer(r"(?i)(?:\b[a-z0-9_./-]+\.(?:py|js|ts|md|json|toml)\b)", text):
            if note_spans[path] < 5:
                _span(datasets["ner_guard.jsonl"], text, "FILE_HINT", match.start(), match.end()); note_spans[path] += 1
        for match in re.finditer(r"\bhttps?://[^\s)\]>]+", text):
            if note_spans[path] < 5:
                _span(datasets["ner_guard.jsonl"], text, "ENDPOINT", match.start(), match.end()); note_spans[path] += 1
        for match in re.finditer(r"\b(?:[A-Za-z_]\w*\.)+[A-Za-z_]\w*\b", text):
            if note_spans[path] < 5:
                _span(datasets["ner_guard.jsonl"], text, "SYMBOL", match.start(), match.end()); note_spans[path] += 1
    for row in read_jsonl(args.distill_buffer):
        slot = row.get("slot")
        text = clean(nested_text(row.get("text", row.get("content", row.get("input_text", row.get("payload", "")))))).strip()
        if not text:
            continue
        if slot == "router_norm":
            label = row.get("label")
            datasets["router.jsonl"].append({"text": text, "label": label if label in ("CODEX", "FREE_AI") else "FREE_AI", "source": str(args.distill_buffer)})
        elif slot == "log_salience":
            label = row.get("label")
            datasets["log_salience.jsonl"].append({"text": text, "label": label if label in ("ERROR_CRITICAL", "CONTEXT", "NOISE") else "CONTEXT"})
    noise_rows: list[dict[str, Any]] = []
    ops_router: dict[str, list[dict[str, Any]]] = {"CODEX": [], "FREE_AI": []}
    for row in read_jsonl(args.ops_log):
        raw = clean(row)
        lowered = raw.lower()
        if any(word in lowered for word in ("error", "exception", "failed", "traceback")):
            datasets["issues.jsonl"].append({"text": raw, "priority": "P1" if "critical" in lowered else "P2", "kind": "bug"})
        status = str(row.get("status", "")).lower()
        if any(word in lowered for word in ("critical", "fatal", "security")) or (status == "error" and "traceback" in lowered):
            label = "ERROR_CRITICAL"
        elif any(word in lowered for word in ("error", "exception", "failed", "traceback", "timeout", "warning")):
            label = "CONTEXT"
        else:
            label = "NOISE"
        (noise_rows if label == "NOISE" else datasets["log_salience.jsonl"]).append({"text": raw, "label": label})
        tool = row.get("tool")
        if tool == "codex_exec":
            prompt = clean(row.get("summary") or row.get("text") or "").strip()
            if prompt:
                ops_router["CODEX"].append({"text": prompt, "label": "CODEX", "source": "ops_log"})
        elif tool in ("llm_summarize", "repo_map", "graph_query", "code_search", "obsidian_search"):
            repo = row.get("repo", "")
            repo_name = Path(repo).name if isinstance(repo, str) and repo and not is_sensitive_path(Path(repo)) else "repository"
            prompt = clean(f"Review {tool} results for {repo_name} (status: {status or 'unknown'})")
            ops_router["FREE_AI"].append({"text": prompt, "label": "FREE_AI", "source": "ops_log"})
        negative_candidates.extend(line.strip() for line in raw.splitlines() if line.strip() and not NER_HINT.search(line))
        for match in re.finditer(r"(?i)(?:[a-z0-9_./-]+\.(?:py|js|ts|md|json|toml))", raw):
            _span(datasets["ner_guard.jsonl"], raw, "FILE_HINT", match.start(), match.end())
        for match in re.finditer(r"\bhttps?://[^\s)\]>]+", raw):
            _span(datasets["ner_guard.jsonl"], raw, "ENDPOINT", match.start(), match.end())
    for sample in ("api_key = \"[REDACTED]\"", "secret: [REDACTED]", "password=[REDACTED]", "Authorization: Bearer [REDACTED]", "token=[REDACTED]", "DATABASE_URL=[REDACTED]", "private_key=[REDACTED]"):
        safe = clean(sample)
        _span(datasets["ner_guard.jsonl"], safe, "SECRET_CTX", 0, len(safe))
    session_rows(args.codex_dir, datasets, counts)
    for label in ("CODEX", "FREE_AI"):
        other = "FREE_AI" if label == "CODEX" else "CODEX"
        other_count = sum(row["label"] == other for row in datasets["router.jsonl"])
        datasets["router.jsonl"].extend(ops_router[label][:max(10, 2 * other_count)])
    for name in ("router.jsonl", "log_salience.jsonl", "issues.jsonl"):
        datasets[name] = dedupe_rows(datasets[name])
    non_noise = sum(row["label"] != "NOISE" for row in datasets["log_salience.jsonl"])
    noise_rows = dedupe_rows(noise_rows)
    datasets["log_salience.jsonl"].extend(noise_rows[:max(50, 2 * non_noise)])
    datasets["log_salience.jsonl"] = dedupe_rows(datasets["log_salience.jsonl"])
    datasets["ner_guard.jsonl"] = dedupe_rows(datasets["ner_guard.jsonl"], spans=True)
    positive_count = len(datasets["ner_guard.jsonl"])
    ner_texts = {row["text"] for row in datasets["ner_guard.jsonl"]}
    for text in dict.fromkeys(negative_candidates):
        if len(datasets["ner_guard.jsonl"]) - positive_count >= positive_count // 2 + 1:
            break
        if text not in ner_texts:
            datasets["ner_guard.jsonl"].append({"text": text, "spans": []})
            ner_texts.add(text)
    counts.update({name.removesuffix(".jsonl"): len(rows) for name, rows in datasets.items()})
    return datasets, counts


def _span(rows: list[dict[str, Any]], text: str, label: str, start: int, end: int) -> None:
    if start < end:
        window_start = max(0, start - 60)
        window_end = min(len(text), end + 60)
        rows.append({"text": text[window_start:window_end], "spans": [{"label": label, "start": start - window_start, "end": end - window_start, "text": text[start:end]}]})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vault", type=Path, default=OBSIDIAN_VAULT)
    parser.add_argument("--ops-log", type=Path, default=LOG_DIR / "ops.jsonl")
    parser.add_argument("--codex-dir", type=Path, default=CODEX_SESSIONS_DIR)
    parser.add_argument("--distill-buffer", type=Path, default=DEFAULT_BUFFER)
    parser.add_argument("--out-dir", type=Path, default=Path("mlops/datasets"))
    parser.add_argument("--stats-only", action="store_true")
    args = parser.parse_args()
    datasets, counts = mine(args)
    if args.stats_only:
        print(json.dumps(dict(counts), indent=2, sort_keys=True))
        return
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for filename, rows in datasets.items():
        target = args.out_dir / filename
        target.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    print(json.dumps(dict(counts), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

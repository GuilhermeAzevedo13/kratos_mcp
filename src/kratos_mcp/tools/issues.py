"""Build and optionally publish standardized GitHub issues."""

from __future__ import annotations

import os
import re
import shutil
import subprocess

from kratos_mcp.config import MAX_OUTPUT_CHARS
from kratos_mcp.core.budget import truncate_text
from kratos_mcp.core.local_models import get_local_registry
from kratos_mcp.core.privacy import redact_text
from kratos_mcp.core.telemetry import OpTimer, log_op

PRIORITY_LABELS = {"P0": "P0-critico", "P1": "P1-alto", "P2": "P2-medio", "P3": "P3-baixo"}
KIND_LABELS = {"bug": "bug", "incident": "bug", "story": "Feature", "feature": "enhancement", "refactor": "refactor"}
_TARGET_REPO = re.compile(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+\Z")


def kratos_issue(
    title: str,
    repository: str,
    problem_description: str,
    priority: str = "P1",
    kind: str = "bug",
    environment_data: str | None = None,
    expected_behavior: str | None = None,
    actual_behavior: str | None = None,
    steps_to_reproduce: list[str] | None = None,
    error_logs: str | None = None,
    mapped_files: list[str] | None = None,
    suggested_solution: str | None = None,
    screenshots: list[str] | None = None,
    labels: list[str] | None = None,
    publish: bool = False,
    github_repo: str | None = None,
    parent_issue: int | None = None,
) -> str:
    """Create a redacted issue draft, or publish it with GitHub CLI."""
    timer = OpTimer()
    repo_hint = repository.strip() if isinstance(repository, str) else ""
    try:
        if not repo_hint:
            raise ValueError("repository must be a non-empty string")
        if priority not in PRIORITY_LABELS and priority != "auto":
            raise ValueError("priority must be one of P0, P1, P2, P3")
        if kind not in KIND_LABELS and kind != "auto":
            raise ValueError("kind must be one of bug, incident, story, feature, refactor")
        if priority == "auto":
            reg = get_local_registry()
            prediction = reg.predict_sequence("issue_priority", f"{title}\n{problem_description}") if reg.is_available("issue_priority") else None
            if prediction and prediction[1] >= reg.get_threshold("issue_priority") and prediction[0] in PRIORITY_LABELS:
                priority = prediction[0]
            else:
                text = f"{title}\n{problem_description}".lower()
                priority = "P0" if re.search(r"crash|produção|producao|security|vazamento|outage|down", text) else (
                    "P1" if re.search(r"erro|error|fail|bug|quebra|500", text) else "P2"
                )
        if kind == "auto":
            reg = get_local_registry()
            prediction = reg.predict_sequence("issue_kind", f"{title}\n{problem_description}") if reg.is_available("issue_kind") else None
            if prediction and prediction[1] >= reg.get_threshold("issue_kind") and prediction[0] in KIND_LABELS:
                kind = prediction[0]
            else:
                text = f"{title}\n{problem_description}".lower()
                kind = "bug" if re.search(r"bug|erro|error|crash|fail|fix|corrige", text) else (
                    "refactor" if re.search(r"refactor|refator|limpar|cleanup", text) else "feature"
                )
        if parent_issue is not None and (isinstance(parent_issue, bool) or not isinstance(parent_issue, int) or parent_issue < 1):
            raise ValueError("parent_issue must be a positive integer")

        issue_labels = list(dict.fromkeys(
            label.strip() for label in [PRIORITY_LABELS[priority], KIND_LABELS[kind], repo_hint, *(labels or [])]
            if isinstance(label, str) and label.strip()
        ))
        sections = [
            f"# {title.strip()}",
            f"**Repositório:** {repo_hint}  \n**Prioridade:** {priority}  \n**Tipo:** {kind}  \n**Tags:** {', '.join(issue_labels)}",
            f"## Descrição do Problema\n\n{problem_description.strip()}",
        ]
        optional = (
            ("Dados do Ambiente", environment_data),
            ("Comportamento Esperado", expected_behavior),
            ("Comportamento Real", actual_behavior),
            ("Passos para Reproduzir", "\n".join(f"{i}. {step}" for i, step in enumerate(steps_to_reproduce or [], 1))),
            ("Registros de Erro", f"```text\n{error_logs}\n```" if error_logs else None),
            ("Arquivos Mapeados", "\n".join(f"- `{path}`" for path in mapped_files or [])),
            ("Possível Solução / Sugestões", suggested_solution),
            ("Imagens / Capturas de Tela", "\n".join(f"- {item}" for item in screenshots or [])),
        )
        for heading, value in optional:
            if value and value.strip():
                sections.append(f"### {heading}\n\n{value.strip()}")
        raw_body = "\n\n".join(sections)
        clean_body, redactions = redact_text(raw_body)
        body, _ = truncate_text(clean_body, max_chars=MAX_OUTPUT_CHARS)
        safe_title, _ = redact_text(title.strip())

        if not publish:
            result = f"{body}\n\nTags: {', '.join(issue_labels)}"
            log_op(repo=repo_hint, tool="kratos_issue", status="draft", duration_ms=timer.elapsed_ms(),
                   raw_chars=len(raw_body), returned_chars=len(result), redactions=redactions)
            return result

        target_repo = (github_repo or os.getenv("KRATOS_GITHUB_DEFAULT_REPO", "")).strip()
        if not _TARGET_REPO.fullmatch(target_repo) or any(part in {".", ".."} for part in target_repo.split("/")):
            raise ValueError("github_repo must be a safe owner/repo name")
        gh = shutil.which("gh")
        if not gh:
            raise RuntimeError("gh executable not found")
        cmd = [gh, "issue", "create", "-R", target_repo, "--title", safe_title]
        for label in issue_labels:
            cmd.extend(["--label", label])
        cmd.extend(["--body", body])
        created = subprocess.run(cmd, capture_output=True, text=True, check=True)
        issue_url = created.stdout.strip()
        if parent_issue is not None:
            match = re.search(r"/(\d+)/?\Z", issue_url)
            if not match:
                raise RuntimeError("Could not determine created issue number")
            issue_number = match.group(1)
            fetched = subprocess.run(
                [gh, "api", f"repos/{target_repo}/issues/{issue_number}", "--jq", ".id"],
                capture_output=True, text=True, check=True,
            )
            issue_id = fetched.stdout.strip()
            if not issue_id.isdecimal():
                raise RuntimeError("Could not determine created issue id")
            subprocess.run(
                [gh, "api", "-X", "POST", f"repos/{target_repo}/issues/{parent_issue}/sub_issues", "-F", f"sub_issue_id={issue_id}"],
                capture_output=True, text=True, check=True,
            )
        result = f"Issue criada: {issue_url}\nTags: {', '.join(issue_labels)}"
        log_op(repo=repo_hint, tool="kratos_issue", status="ok", duration_ms=timer.elapsed_ms(),
               raw_chars=len(raw_body), returned_chars=len(result), redactions=redactions)
        return result
    except Exception as exc:
        log_op(repo=repo_hint, tool="kratos_issue", status="error", duration_ms=timer.elapsed_ms(),
               error=type(exc).__name__)
        raise

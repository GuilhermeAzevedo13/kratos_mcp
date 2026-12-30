"""Tests for issue drafting and GitHub publication."""

from types import SimpleNamespace

import pytest

from kratos_mcp.tools import issues


@pytest.fixture(autouse=True)
def isolate_telemetry(monkeypatch):
    monkeypatch.setattr(issues, "log_op", lambda **kwargs: None)


def make_issue(**kwargs):
    return issues.kratos_issue("Falha no login", "sample-repo", "Login retorna erro", **kwargs)


@pytest.mark.parametrize("repository", ["", "   ", None])
def test_repository_required(repository):
    with pytest.raises(ValueError, match="repository"):
        issues.kratos_issue("Title", repository, "Problem")


@pytest.mark.parametrize("kwargs", [{"priority": "P4"}, {"kind": "task"}])
def test_invalid_enums(kwargs):
    with pytest.raises(ValueError):
        make_issue(**kwargs)


def test_draft_tags_sections_and_redaction(monkeypatch):
    monkeypatch.setattr(issues.shutil, "which", lambda name: pytest.fail("gh must not be called"))
    draft = make_issue(priority="P0", kind="incident", labels=["bug", "triage", "triage"],
                       error_logs="Authorization: Bearer abcdefghijklmnopqrstuvwxyz")
    assert "**Repositório:** sample-repo" in draft
    assert "## Descrição do Problema" in draft
    assert "### Registros de Erro" in draft
    assert "P0-critico, bug, sample-repo, triage" in draft
    assert "abcdefghijklmnopqrstuvwxyz" not in draft
    assert "Tags:" in draft


def test_publish_and_link_parent(monkeypatch):
    calls = []
    monkeypatch.setattr(issues.shutil, "which", lambda name: "/usr/bin/gh")

    def fake_run(cmd, **kwargs):
        calls.append((cmd, kwargs))
        output = ["https://github.com/example/issues/42\n", "12345\n", ""]
        return SimpleNamespace(stdout=output[len(calls) - 1])

    monkeypatch.setattr(issues.subprocess, "run", fake_run)
    result = make_issue(publish=True, github_repo="owner/repo", parent_issue=7)
    assert "https://github.com/example/issues/42" in result
    assert calls[0][0][:7] == ["/usr/bin/gh", "issue", "create", "-R", "owner/repo", "--title", "Falha no login"]
    assert calls[0][0].count("--label") == 3
    assert calls[1][0] == ["/usr/bin/gh", "api", "repos/owner/repo/issues/42", "--jq", ".id"]
    assert calls[2][0] == ["/usr/bin/gh", "api", "-X", "POST", "repos/owner/repo/issues/7/sub_issues", "-F", "sub_issue_id=12345"]
    assert all(kwargs == {"capture_output": True, "text": True, "check": True} for _, kwargs in calls)


def test_publish_rejects_unsafe_repo(monkeypatch):
    monkeypatch.setenv("KRATOS_GITHUB_DEFAULT_REPO", "owner/repo;bad")
    with pytest.raises(ValueError, match="github_repo"):
        make_issue(publish=True)

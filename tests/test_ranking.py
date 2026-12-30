"""Relevance ordering for the lightweight search tools."""

import os
from pathlib import Path

from kratos_mcp.core.ranking import bm25_rank, tokenize_terms
from kratos_mcp.tools import code as code_tools
from kratos_mcp.tools import obsidian as obsidian_tools


def test_bm25_ordering_and_stable_ties() -> None:
    assert tokenize_terms("A B2, Alpha_beta!") == ["b2", "alpha", "beta"]
    docs = [
        {"id": "weak", "text": "alpha"},
        {"id": "strong", "text": "alpha alpha alpha"},
        {"id": "tie one", "text": "other"},
        {"id": "tie two", "text": "other"},
    ]
    assert [doc["id"] for doc in bm25_rank("alpha", docs)] == ["strong", "weak", "tie one", "tie two"]
    assert [doc["id"] for doc in bm25_rank("alpha", docs[:2], boost_key=None)] == ["strong", "weak"]


def test_obsidian_search_prefers_relevant_note_to_newer_note(tmp_path: Path, monkeypatch) -> None:
    relevant = tmp_path / "alpha-guide.md"
    recent = tmp_path / "recent.md"
    relevant.write_text("---\ntags: [alpha, guide]\n---\n# Alpha guide\nalpha details\n", encoding="utf-8")
    recent.write_text("Some alpha mention.\n", encoding="utf-8")
    os.utime(relevant, (1, 1))
    monkeypatch.setattr(obsidian_tools, "OBSIDIAN_VAULT", tmp_path)

    result = obsidian_tools.obsidian_search("alpha", max_results=2)
    assert result.splitlines()[0].startswith("alpha-guide.md")


def test_code_search_prefers_symbol_and_path(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(code_tools, "resolve_repo_root", lambda path: Path(path))
    (tmp_path / "misc.py").write_text("# alpha reference\n", encoding="utf-8")
    (tmp_path / "alpha.py").write_text("def alpha():\n    return 'alpha'\n", encoding="utf-8")

    result = code_tools.code_search("alpha", repo_path=str(tmp_path), max_results=1)
    assert result.splitlines()[0].startswith("alpha.py:1:")

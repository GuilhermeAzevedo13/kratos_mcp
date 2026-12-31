"""Relevance ordering for the lightweight search tools."""

import os
from pathlib import Path

from kratos_mcp.core import ranking
from kratos_mcp.core.ranking import bm25_rank, hybrid_rank, tokenize_terms
from kratos_mcp import cli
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


class FakeRetriever:
    def is_available(self, slot: str) -> bool:
        return slot == "retriever"

    def encode_texts(self, slot: str, texts: list[str]) -> list[list[float]]:
        return [[1.0, 0.0] if index == 0 or "QuotaGovernor" in text else [0.0, 1.0] for index, text in enumerate(texts)]


def test_hybrid_rank_reorders_semantic_match(monkeypatch) -> None:
    monkeypatch.setattr(ranking, "get_local_registry", lambda: FakeRetriever())
    docs = [
        {"id": "lexical", "text": "limite de cota"},
        {"id": "semantic", "text": "QuotaGovernor rate limit"},
    ]
    monkeypatch.setattr(ranking, "load_fusion_weights", lambda: {"bm25_k1": 1.5, "bm25_b": 0.75, "title_boost": 2.0, "w_bm25": 0.2, "w_dense": 0.8})
    assert hybrid_rank("limite de cota", docs)[0]["id"] == "semantic"
    assert "semantic_score" not in docs[1]


def test_obsidian_search_semantic_fallback(tmp_path: Path, monkeypatch) -> None:
    (tmp_path / "governor.md").write_text("# QuotaGovernor\nrate limit handling", encoding="utf-8")
    monkeypatch.setattr(obsidian_tools, "OBSIDIAN_VAULT", tmp_path)
    monkeypatch.setattr(obsidian_tools, "get_local_registry", lambda: FakeRetriever())
    monkeypatch.setattr(ranking, "get_local_registry", lambda: FakeRetriever())
    monkeypatch.setattr(ranking, "STATE_DIR", tmp_path)
    assert "governor.md: [semantic match]" in obsidian_tools.obsidian_search("limite de cota")


def test_dedup_uses_fusion_weight_boosts(tmp_path: Path, monkeypatch) -> None:
    (tmp_path / "fusion_weights.json").write_text('{"graph_boost": 0, "obsidian_boost": 5}', encoding="utf-8")
    from kratos_mcp.core import local_models
    monkeypatch.setattr(local_models, "MODELS_DIR", tmp_path)
    _, ranked = cli._dedup_and_rank_files(["a.py:1: alpha\nb.py:1: beta"], "a.py", "b.py", 2)
    assert ranked == ["b.py", "a.py"]

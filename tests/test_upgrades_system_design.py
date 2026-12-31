"""Focused regressions for search, indexing, and budget upgrades."""

from __future__ import annotations

import json
from pathlib import Path

from kratos_mcp.tools import code, obsidian, ops


def test_incremental_obsidian_reindex_graph(tmp_path: Path, monkeypatch) -> None:
    vault = tmp_path / "vault"
    vault.mkdir()
    note = vault / "note.md"
    note.write_text("# Note\nInitial text.\n", encoding="utf-8")
    monkeypatch.setattr(obsidian, "STATE_DIR", tmp_path / "state")

    first = obsidian.obsidian_reindex_graph(vault_dir=vault, build_mocs=False)
    assert "updated_notes: 1" in first and "skipped_notes: 0" in first
    state = json.loads((tmp_path / "state" / "obsidian_index_state.json").read_text())
    assert "note.md" in state[str(vault.resolve())]

    second = obsidian.obsidian_reindex_graph(vault_dir=vault, build_mocs=False)
    assert "updated_notes: 0" in second and "skipped_notes: 1" in second

    note.write_text(note.read_text(encoding="utf-8") + "New content.\n", encoding="utf-8")
    third = obsidian.obsidian_reindex_graph(vault_dir=vault, build_mocs=False)
    assert "updated_notes: 1" in third and "skipped_notes: 0" in third

    full = obsidian.obsidian_reindex_graph(vault_dir=vault, build_mocs=False, incremental=False)
    assert "updated_notes: 1" in full and "skipped_notes: 0" in full


def test_obsidian_search_metadata_filters(tmp_path: Path, monkeypatch) -> None:
    for folder, tag in (("Projects", "alpha"), ("Archive", "old")):
        target = tmp_path / folder / "note.md"
        target.parent.mkdir()
        target.write_text(f"---\ntags:\n  - {tag}\n---\n# Shared topic\nneedle\n", encoding="utf-8")
    monkeypatch.setattr(obsidian, "OBSIDIAN_VAULT", tmp_path)

    in_folder = obsidian.obsidian_search("needle", folder="Projects")
    assert "Projects/note.md" in in_folder and "Archive/note.md" not in in_folder
    with_tag = obsidian.obsidian_search("needle", tag="old")
    assert "Archive/note.md" in with_tag and "Projects/note.md" not in with_tag


def test_code_search_path_and_extension_filters(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(code, "resolve_repo_root", lambda path: Path(path))
    for rel in ("src/target.py", "src/target.txt", "other/target.py"):
        target = tmp_path / rel
        target.parent.mkdir(exist_ok=True)
        target.write_text("needle_here\n", encoding="utf-8")

    result = code.code_search("needle_here", repo_path=str(tmp_path), path_prefix="src", extension="py")
    assert "src/target.py" in result
    assert "src/target.txt" not in result and "other/target.py" not in result
    dotted = code.code_search("needle_here", repo_path=str(tmp_path), extension=".txt")
    assert "src/target.txt" in dotted and "target.py" not in dotted


def test_budget_alerts_in_ops_and_harness(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(ops, "resolve_repo_root", lambda path: Path(path))
    quota = {
        "example": {
            "configured": True, "model": "demo", "free_pct": 10,
            "used_tpm_1m": 81, "safe_tpm": 100,
            "used_rpm_1m": 8, "safe_rpm": 10,
            "used_rpd": 1, "safe_rpd": 10,
        }
    }
    monkeypatch.setattr(ops.QuotaGovernor, "get_status", lambda self: quota)
    monkeypatch.setattr(ops, "summarize_ops_stats", lambda **kwargs: {
        "total_ops": 0, "ok": 0, "issues": 0, "tokens_saved_est": 123,
    })
    monkeypatch.setattr(ops, "read_recent_ops", lambda **kwargs: [])
    monkeypatch.setattr(ops, "read_codex_usage", lambda: {"available": False})
    monkeypatch.setattr(ops, "log_op", lambda **kwargs: None)

    diagnosis = ops.ops_diagnose(use_free_ai=False)
    assert "budget_alerts:" in diagnosis
    assert "ALERT (>80%): example TPM 81/100" in diagnosis
    assert "Est. tokens saved: 123" in diagnosis
    assert "example RPM" not in diagnosis

    (tmp_path / "AGENTS.md").write_text("agent context", encoding="utf-8")
    monkeypatch.setattr(ops, "estimate_tokens", lambda text: 16_001)
    budget = ops.harness_budget(repo_path=str(tmp_path), include_global=False)
    assert "budget_alerts:" in budget
    assert "ALERT (>80%): session budget 16001/20000" in budget
    assert "Est. tokens saved: 123" in budget

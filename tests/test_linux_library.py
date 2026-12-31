"""Tests for linux_cmd_library catalog, explanation, and read-only execution."""
from __future__ import annotations

import json
from pathlib import Path

from kratos_mcp.tools.linux_library import CATALOG, linux_cmd_library


def test_catalog_covers_core_book_chapters() -> None:
    assert len(CATALOG) >= 40
    for cmd in ("tar", "chmod", "ps", "find", "crontab", "ssh", "systemctl", "make"):
        assert cmd in CATALOG


def test_search_by_pt_intent_and_category() -> None:
    res = json.loads(linux_cmd_library(action="search", query="compactar"))
    cmds = [m["command"] for m in res["matches"]]
    assert "tar" in cmds or "zip" in cmds

    cat = json.loads(linux_cmd_library(action="search", category="processes"))
    assert cat["matches"]
    assert all(m["category"] == "processes" for m in cat["matches"])


def test_explain_known_and_unknown_command() -> None:
    known = json.loads(linux_cmd_library(action="explain", command="chmod"))
    assert known["command"] == "chmod"
    assert known["risk"] in {"caution_write", "admin_root"}
    assert known["examples"]

    unknown = json.loads(linux_cmd_library(action="explain", command="chmd"))
    assert unknown["error"] == "unknown command"
    assert "chmod" in unknown["suggestions"]


def test_categories_lists_all_groups() -> None:
    cats = json.loads(linux_cmd_library(action="categories"))
    assert "navigation" in cats
    assert "processes" in cats
    assert cats["compression"]["count"] >= 4


def test_run_readonly_executes_safe_and_blocks_mutating(tmp_path: Path) -> None:
    safe = json.loads(linux_cmd_library(action="run_readonly", command="pwd", cwd=str(tmp_path)))
    assert safe["allowed"] is True
    assert safe["exit_code"] == 0
    assert str(tmp_path) in safe["stdout"]

    for blocked_cmd, blocked_args in (
        ("rm", ["-rf", str(tmp_path)]),
        ("sudo", ["ls"]),
        ("chmod", ["777", str(tmp_path)]),
        ("systemctl", ["restart", "ssh"]),
        ("find", [str(tmp_path), "-delete"]),
        ("head", [".env"]),
    ):
        res = json.loads(linux_cmd_library(action="run_readonly", command=blocked_cmd, args=blocked_args))
        assert res["allowed"] is False

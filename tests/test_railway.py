"""Railway production log safety tests."""

import json
import subprocess
from unittest.mock import patch

import pytest

from kratos_mcp.core.privacy import is_unsafe_command
from kratos_mcp.tools.railway import railway_prod_logs, validate_railway_subcommand

PROJECT_ID = "12345678-1234-4234-8234-123456789abc"


@pytest.mark.parametrize("command", ["up", "deploy", "variables", "delete", "list", "LOGS"])
def test_subcommand_blocklist(command):
    with pytest.raises(ValueError, match=r"\[BLOCKED: read-only Railway logs only;"):
        validate_railway_subcommand(command)


def test_subcommand_allowlist():
    validate_railway_subcommand("logs")


@pytest.mark.parametrize("command", ["up", "deploy", "variables", "delete"])
def test_privacy_blocks_railway_commands(command):
    assert is_unsafe_command(f"railway {command}")


def test_project_allowlist(monkeypatch):
    monkeypatch.setenv("KRATOS_RAILWAY_ALLOWED_PROJECTS", "other")
    with patch("kratos_mcp.tools.railway.subprocess.run") as run:
        assert railway_prod_logs(PROJECT_ID) == f"[BLOCKED: project '{PROJECT_ID}' is not in KRATOS_RAILWAY_ALLOWED_PROJECTS]"
    run.assert_not_called()


def test_production_bounded_filtered_and_redacted(monkeypatch):
    monkeypatch.setenv("KRATOS_RAILWAY_ALLOWED_PROJECTS", "MY PROJECT")
    monkeypatch.setenv("KRATOS_RAILWAY_BIN", "/bin/railway")
    results = [
        subprocess.CompletedProcess([], 0, json.dumps([{"name": "My Project", "id": PROJECT_ID}]), ""),
        subprocess.CompletedProcess([], 0, "Bearer abcdefghijklmnop", ""),
    ]
    with patch("kratos_mcp.tools.railway.subprocess.run", side_effect=results) as run:
        output = railway_prod_logs("My Project", service="web", lines=999, filter_query="error")
    assert "Bearer [REDACTED_TOKEN]" in output
    assert "abcdefghijklmnop" not in output
    assert run.call_args_list[0].args[0] == ["/bin/railway", "list", "--json"]
    args = run.call_args_list[1].args[0]
    assert args[:2] == ["/bin/railway", "logs"]
    assert args[args.index("-e") + 1] == "production"
    assert args[args.index("--lines") + 1] == "500"
    assert args[args.index("--filter") + 1] == "error"
    assert args[args.index("--service") + 1] == "web"
    assert "-d" in args
    assert run.call_args_list[1].kwargs == {"capture_output": True, "text": True, "timeout": 30, "check": False}


def test_uuid_skips_lookup_and_keeps_lines_with_since(monkeypatch):
    monkeypatch.delenv("KRATOS_RAILWAY_ALLOWED_PROJECTS", raising=False)
    monkeypatch.setenv("KRATOS_RAILWAY_BIN", "/bin/railway")
    with patch("kratos_mcp.tools.railway.subprocess.run", return_value=subprocess.CompletedProcess([], 0, "ok", "")) as run:
        assert railway_prod_logs(PROJECT_ID, lines=-5, since="1h", log_type="http") == "ok"
    args = run.call_args.args[0]
    assert args[args.index("--lines") + 1] == "1"
    assert args[args.index("--since") + 1] == "1h"
    assert "--http" in args

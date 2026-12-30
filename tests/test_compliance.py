"""Cross-stack heuristic compliance checks."""

from pathlib import Path
from subprocess import CompletedProcess
from unittest.mock import patch

import pytest

from kratos_mcp.tools.compliance import host_security_check, iso27001_verify


@pytest.mark.parametrize(
    ("name", "content", "severity"),
    [
        ("api.py", '@app.post("/items")\ndef create(): pass\n', "MAJOR"),
        ("api.py", '@router.get("/items")\ndef read(): pass\n', "MINOR"),
        ("api.ts", 'router.post("/items", create);\n', "MAJOR"),
        ("api.ts", '@Post("items")\ncreate() {}\n', "MAJOR"),
        ("Api.cs", '[HttpPost]\npublic void Create() {}\n', "MAJOR"),
    ],
)
def test_unprotected_routes(tmp_path: Path, name: str, content: str, severity: str) -> None:
    (tmp_path / name).write_text(content)
    (tmp_path / f"test_{Path(name).stem}.py").write_text("def test_route(): pass\n")
    result = iso27001_verify(str(tmp_path), scope="repo")
    assert f"{severity} findings:" in result
    assert "A.8.2-A.8.5" in result


def test_protected_routes(tmp_path: Path) -> None:
    (tmp_path / "api.py").write_text('@app.post("/items", dependencies=[Depends(auth)])\ndef create(): pass\n')
    (tmp_path / "api.test.py").write_text("def test_route(): pass\n")
    assert "A.8.2-A.8.5" not in iso27001_verify(str(tmp_path), scope="repo")


def test_sql_secret_and_log_leakage(tmp_path: Path) -> None:
    (tmp_path / "api.py").write_text(
        'password = "long_password_value"\n'
        'query = "SELECT * FROM users WHERE id=" + user_id\n'
        'logger.info(password)\n'
    )
    result = iso27001_verify(str(tmp_path), scope="repo")
    assert "A.8.12/A.8.24" in result
    assert "A.8.25-A.8.29" in result
    assert "A.8.15/A.8.16" in result
    assert "long_password_value" not in result


def test_missing_test_and_clean_repo(tmp_path: Path) -> None:
    source = tmp_path / "service.py"
    source.write_text("def add(a, b):\n    return a + b\n")
    assert "Add a corresponding automated test" in iso27001_verify(str(tmp_path), scope="repo")
    (tmp_path / "test_service.py").write_text("def test_add(): pass\n")
    assert "| PASS |" in iso27001_verify(str(tmp_path), scope="repo")


def test_empty_diff_and_invalid_scope(tmp_path: Path) -> None:
    assert "No changed code files" in iso27001_verify(str(tmp_path))
    with pytest.raises(ValueError):
        iso27001_verify(str(tmp_path), scope="invalid")


@pytest.mark.parametrize(
    ("override", "expected", "detail"),
    [
        ({}, "OK", "no wildcard listeners"),
        ({"ip": "192.0.2.1 dev eth0 lladdr aa:bb:cc:dd:ee:ff REACHABLE\n"
                "192.0.2.2 dev eth0 lladdr aa:bb:cc:dd:ee:ff STALE\n"}, "ALERT", "possible spoofing/MITM"),
        ({"nmcli": "yes:Guest:--\n"}, "ALERT", "open or weak encryption"),
        ({"ss": "Netid State Recv-Q Send-Q Local Address:Port Peer Address:Port\n"
                "tcp LISTEN 0 128 0.0.0.0:8080 0.0.0.0:*\n"}, "WARN", "exposed 8080"),
        ({"journalctl": "Failed password for user\n" * 5}, "WARN", "failures: 5"),
    ],
)
def test_host_security_check(override: dict[str, str], expected: str, detail: str) -> None:
    outputs = {
        "ufw": "Status: active\n",
        "ss": "Netid State Recv-Q Send-Q Local Address:Port Peer Address:Port\n"
              "tcp LISTEN 0 128 127.0.0.1:5432 0.0.0.0:*\n",
        "ip": "192.0.2.1 dev eth0 lladdr aa:bb:cc:dd:ee:ff REACHABLE\n",
        "nmcli": "yes:Office:WPA2\n",
        "who": "user pts/0 2026-12-30 10:00\n",
        "journalctl": "",
    } | override

    def fake_run(argv: list[str], **kwargs: object) -> CompletedProcess[str]:
        assert kwargs["timeout"] == 5
        assert kwargs.get("shell") is not True
        return CompletedProcess(argv, 0, outputs[argv[0]])

    with (patch("kratos_mcp.tools.compliance.shutil.which", side_effect=lambda name: name),
          patch("kratos_mcp.tools.compliance.subprocess.run", side_effect=fake_run),
          patch("kratos_mcp.tools.compliance.Path.read_text", return_value="nameserver 1.1.1.1\n")):
        result = host_security_check()

    assert result.startswith(f"Host security | {expected}")
    assert detail in result
    assert "DNS: 1.1.1.1" in result

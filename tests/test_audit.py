"""Audit API behavior and secret handling."""

from __future__ import annotations

import json

import httpx
import pytest

from kratos_mcp.tools import audit


@pytest.fixture
def configured(monkeypatch):
    values = {
        "KRATOS_AUDIT_API_BASE_URL": "https://private.example.invalid/root",
        "KRATOS_AUDIT_LOGIN_PATH": "sign-in/private",
        "KRATOS_AUDIT_LOGS_PATH": "events/private",
        "KRATOS_AUDIT_DATES_PATH": "calendar/private",
        "KRATOS_AUDIT_EMAIL": "operator@example.invalid",
        "KRATOS_AUDIT_PASSWORD": "password-value-123",
    }
    for key, value in values.items():
        monkeypatch.setenv(key, value)
    monkeypatch.delenv("KRATOS_AUDIT_LOGIN_BASE_URL", raising=False)
    monkeypatch.delenv("KRATOS_AUDIT_TIMEOUT_SEC", raising=False)
    for name in ("KRATOS_AUDIT_PROFILE_ROLE", "KRATOS_AUDIT_PROFILE_ORIGEM", "KRATOS_AUDIT_PROFILE_ORIGEM_ID"):
        monkeypatch.delenv(name, raising=False)
    audit._TOKEN_CACHE.clear()
    audit._TOKEN_CACHE.update(id_token=None, expires_at=0.0)
    events = []
    monkeypatch.setattr(audit, "log_op", lambda **kwargs: events.append(kwargs))
    return values, events


def client_mock(monkeypatch, responses):
    calls = []

    class Client:
        def __init__(self, *, timeout):
            calls.append(("timeout", timeout))

        def __enter__(self):
            return self

        def __exit__(self, *_):
            return False

        def post(self, url, *, json):
            calls.append(("post", url, json))
            return responses.pop(0)

        def get(self, url, *, params, headers):
            calls.append(("get", url, params, headers))
            return responses.pop(0)

    monkeypatch.setattr(audit.httpx, "Client", Client)
    return calls


def response(status, payload):
    return httpx.Response(status, json=payload, request=httpx.Request("GET", "https://example.invalid"))


def test_missing_env_only_lists_names(monkeypatch, configured):
    values, events = configured
    monkeypatch.delenv("KRATOS_AUDIT_PASSWORD")
    monkeypatch.delenv("KRATOS_AUDIT_DATES_PATH")
    output = audit.audit_dates()
    assert "KRATOS_AUDIT_PASSWORD" in output
    assert "KRATOS_AUDIT_DATES_PATH" in output
    assert all(value not in output for value in values.values())
    assert events[-1]["repo"] == "audit"
    assert events[-1]["tool"] == "audit_dates"
    assert events[-1]["status"] == "error"
    assert events[-1]["error"] == output


def test_login_extracts_token_and_caches(monkeypatch, configured):
    values, events = configured
    calls = client_mock(monkeypatch, [
        response(200, {"idToken": "private-id-token", "refreshToken": "refresh-secret", "expiresIn": 3600}),
        response(200, {"items": [{"action": "first"}], "page": 1, "total": 2}),
        response(200, {"items": [{"action": "second"}]}),
    ])
    assert "first" in audit.audit_logs()
    assert "second" in audit.audit_logs()
    assert len([call for call in calls if call[0] == "post"]) == 1
    assert calls[1][1] == values["KRATOS_AUDIT_API_BASE_URL"] + "/" + values["KRATOS_AUDIT_LOGIN_PATH"]
    assert calls[1][2] == {"email": values["KRATOS_AUDIT_EMAIL"], "password": values["KRATOS_AUDIT_PASSWORD"]}
    assert audit._TOKEN_CACHE["id_token"] == "private-id-token"
    assert calls[2][3]["Authorization"] == "Bearer private-id-token"
    assert events[-1]["status"] == "ok"


def test_separate_login_base_url(monkeypatch, configured):
    values, _ = configured
    login_base_url = "https://login.example.invalid/auth"
    monkeypatch.setenv("KRATOS_AUDIT_LOGIN_BASE_URL", login_base_url)
    calls = client_mock(monkeypatch, [
        response(200, {"idToken": "token"}),
        response(200, {"items": [{"url": login_base_url}]}),
    ])

    output = audit.audit_logs()

    assert calls[1][1] == login_base_url + "/" + values["KRATOS_AUDIT_LOGIN_PATH"]
    assert calls[2][1] == values["KRATOS_AUDIT_API_BASE_URL"] + "/" + values["KRATOS_AUDIT_LOGS_PATH"]
    assert login_base_url not in output


def test_profile_headers_forwarded_when_set(monkeypatch, configured):
    monkeypatch.setenv("KRATOS_AUDIT_PROFILE_ROLE", " admin ")
    monkeypatch.setenv("KRATOS_AUDIT_PROFILE_ORIGEM", " portal ")
    monkeypatch.setenv("KRATOS_AUDIT_PROFILE_ORIGEM_ID", " 42 ")
    calls = client_mock(monkeypatch, [response(200, {"idToken": "token"}), response(200, {"items": []})])

    audit.audit_logs()

    get = next(call for call in calls if call[0] == "get")
    assert get[3] == {
        "Authorization": "Bearer token",
        "x-profile-role": "admin",
        "x-profile-origem": "portal",
        "x-profile-origem-id": "42",
    }


def test_401_relogin_once(monkeypatch, configured):
    calls = client_mock(monkeypatch, [
        response(200, {"idToken": "old-token"}),
        response(401, {"error": "expired"}),
        response(200, {"idToken": "new-token"}),
        response(200, {"dates": ["2026-01-01"]}),
    ])
    assert "2026-01-01" in audit.audit_dates()
    assert len([call for call in calls if call[0] == "post"]) == 2
    assert [call[3]["Authorization"] for call in calls if call[0] == "get"] == ["Bearer old-token", "Bearer new-token"]


def test_logs_query_params(monkeypatch, configured):
    calls = client_mock(monkeypatch, [response(200, {"idToken": "token"}), response(200, {"items": []})])
    audit.audit_logs("2026-01-01", "2026-01-31", "08:00", "18:00", "session-1", "user@example.invalid", "LOGIN", 2, 1000)
    get = next(call for call in calls if call[0] == "get")
    assert get[2] == {
        "dataInicio": "2026-01-01", "dataFim": "2026-01-31", "horaInicio": "08:00",
        "horaFim": "18:00", "id": "session-1", "email": "user@example.invalid",
        "acao": "LOGIN", "page": 2, "limit": 1000,
    }
    assert "events/private" in get[1]
    assert "Invalid pagination" in audit.audit_logs(page=0)
    assert "Invalid pagination" in audit.audit_logs(limit=1001)


def test_dates_query_params(monkeypatch, configured):
    calls = client_mock(monkeypatch, [response(200, {"idToken": "token"}), response(200, ["2026-01-01"])])
    output = audit.audit_dates("2026-01-01", "2026-01-31")
    get = next(call for call in calls if call[0] == "get")
    assert get[2] == {"dataInicio": "2026-01-01", "dataFim": "2026-01-31"}
    assert "calendar/private" in get[1]
    assert "2026-01-01" in output


def test_secrets_and_urls_never_leak(monkeypatch, configured):
    values, events = configured
    token = "private-id-token"
    client_mock(monkeypatch, [
        response(200, {"idToken": token}),
        response(200, {"items": [{
            "url": values["KRATOS_AUDIT_API_BASE_URL"],
            "path": values["KRATOS_AUDIT_LOGS_PATH"],
            "password": values["KRATOS_AUDIT_PASSWORD"],
            "idToken": token,
            "note": "Bearer " + token,
        }]}),
    ])
    output = audit.audit_logs()
    recorded = json.dumps(events)
    for secret in (*values.values(), token):
        assert secret not in output
        assert secret not in recorded


def test_http_error_does_not_echo_exception_details(monkeypatch, configured):
    values, events = configured
    client_mock(monkeypatch, [response(403, {"error": values["KRATOS_AUDIT_PASSWORD"]})])
    output = audit.audit_dates()
    assert output == "Audit request failed (HTTP 403)"
    assert values["KRATOS_AUDIT_PASSWORD"] not in json.dumps(events)

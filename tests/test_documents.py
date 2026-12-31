"""Structured local document extraction tests."""

import json

from kratos_mcp.tools import documents


def test_markdown_frontmatter_table_pairs_and_amounts(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(documents, "log_op", lambda **kwargs: calls.append(kwargs))
    path = tmp_path / "invoice.md"
    path.write_text("""---
Invoice Number: INV-7
Date: 2026-12-31
Subtotal: R$ 100,00
Tax: R$ 10,00
Total: R$ 110,00
---
# Invoice
Customer: Ana
Token: Bearer abcdefghijklmnop
| Item | Price |
| --- | --- |
| Work | R$ 100,00 |
""", encoding="utf-8")

    result = json.loads(documents.doc_extract_structured(str(path), required_fields=["Invoice Number", "total"]))

    assert result["doc_type"] == "invoice"
    assert result["headings"] == ["Invoice"]
    assert result["key_values"]["invoice_number"] == "INV-7"
    assert result["key_values"]["customer"] == "Ana"
    assert result["key_values"]["token"] == "Bearer [REDACTED_TOKEN]"
    assert result["tables"] == [{"headers": ["Item", "Price"], "rows": [["Work", "R$ 100,00"]]}]
    assert result["dates"] == ["2026-12-31"]
    assert "R$ 110,00" in result["amounts"]
    assert result["validation"]["valid"] is True
    assert {check["check"]: check["passed"] for check in result["validation"]["checks"]}["amount_check_passed"] is True
    assert result["confidence"] == {"invoice_number": 0.95, "date": 0.95, "subtotal": 0.95,
                                     "tax": 0.95, "total": 0.95, "customer": 0.80, "token": 0.80}
    assert calls[-1]["status"] == "ok" and calls[-1]["redactions"] == 1


def test_csv_extraction(tmp_path, monkeypatch):
    monkeypatch.setattr(documents, "log_op", lambda **kwargs: None)
    path = tmp_path / "records.csv"
    path.write_text("Name,Amount,Date\nAna,$ 12.50,31/12/2026\n", encoding="utf-8")
    result = json.loads(documents.doc_extract_structured(str(path)))

    assert result["doc_type"] == "table"
    assert result["tables"] == [{"headers": ["Name", "Amount", "Date"], "rows": [["Ana", "$ 12.50", "31/12/2026"]]}]
    assert result["key_values"]["name"] == "Ana"
    assert result["confidence"]["amount"] == 0.95
    assert result["dates"] == ["31/12/2026"]
    assert result["validation"]["valid"] is True


def test_json_extraction_and_invalid_amount(tmp_path, monkeypatch):
    monkeypatch.setattr(documents, "log_op", lambda **kwargs: None)
    path = tmp_path / "bill.json"
    path.write_text(json.dumps({"Invoice Number": "INV-8", "subtotal": "100.00",
                                "gst": "10.00", "total_amount": "111.00", "date": "2026-02-30"}), encoding="utf-8")
    result = json.loads(documents.doc_extract_structured(str(path)))

    assert result["doc_type"] == "invoice"
    assert result["key_values"]["invoice_number"] == "INV-8"
    assert result["confidence"]["invoice_number"] == 0.95
    assert result["validation"]["valid"] is False
    assert {check["check"]: check["passed"] for check in result["validation"]["checks"]} == {
        "date_format": False, "amount_check_passed": False}


def test_missing_required_fields(tmp_path, monkeypatch):
    monkeypatch.setattr(documents, "log_op", lambda **kwargs: None)
    path = tmp_path / "note.txt"
    path.write_text("Owner: Ana\n", encoding="utf-8")
    result = json.loads(documents.doc_extract_structured(str(path), required_fields=["Owner", "Due Date"]))
    assert result["validation"] == {"valid": False, "missing_fields": ["Due Date"], "checks": []}


def test_sensitive_path_is_blocked_and_logged(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(documents, "log_op", lambda **kwargs: calls.append(kwargs))
    path = tmp_path / ".env"
    path.write_text("PASSWORD=hidden", encoding="utf-8")
    result = json.loads(documents.doc_extract_structured(str(path)))
    assert "sensitive" in result["error"].lower()
    assert calls[-1]["status"] == "error"

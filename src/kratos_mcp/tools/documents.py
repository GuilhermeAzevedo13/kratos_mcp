"""Local document extraction with privacy filtering and simple validation."""

from __future__ import annotations

import csv
import io
import json
import re
from datetime import date, datetime
from pathlib import Path

from kratos_mcp.core.privacy import is_sensitive_path, redact_text
from kratos_mcp.core.telemetry import OpTimer, log_op

_DATE = re.compile(r"\b(?:\d{4}-\d{2}-\d{2}|\d{2}/\d{2}/\d{4})\b")
_AMOUNT = re.compile(r"(?<!\w)(?:R\$|\$|EUR)\s*[-+]?\d[\d.,]*(?:\s?\d{3})*", re.I)
_PAIR = re.compile(r"^\s*([\w][\w /-]{0,79}):\s*(.*?)\s*$")
_SUPPORTED = {".md", ".txt", ".json", ".csv", ".tsv", ".pdf"}


def _key(value: str) -> str:
    return re.sub(r"_+", "_", re.sub(r"[^\w]+", "_", value.strip().lower())).strip("_")


def _cell(value: object) -> str:
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False, separators=(",", ":"))
    return "" if value is None else str(value)


def _number(value: str) -> float | None:
    value = re.sub(r"^(?:R\$|\$|EUR)\s*", "", value.strip(), flags=re.I)
    value = value.replace(" ", "")
    if "," in value and "." in value:
        decimal = "," if value.rfind(",") > value.rfind(".") else "."
        value = value.replace("." if decimal == "," else ",", "").replace(decimal, ".")
    elif "," in value:
        value = value.replace(",", "." if len(value.rsplit(",", 1)[1]) != 3 else "")
    elif value.count(".") == 1 and len(value.rsplit(".", 1)[1]) == 3:
        value = value.replace(".", "")
    try:
        return float(value)
    except ValueError:
        return None


def _pdf_text(path: Path) -> str:
    try:
        from pypdf import PdfReader
    except ImportError:
        try:
            import fitz
        except ImportError as exc:
            raise RuntimeError("PDF extraction requires optional dependency pypdf or PyMuPDF (fitz)") from exc
        with fitz.open(path) as doc:
            return "\n".join(page.get_text() for page in doc)
    return "\n".join(page.extract_text() or "" for page in PdfReader(path).pages)


def _markdown_tables(lines: list[str]) -> list[dict[str, list]]:
    tables: list[dict[str, list]] = []
    for index in range(len(lines) - 1):
        if not lines[index].strip().startswith("|"):
            continue
        headers = [part.strip() for part in lines[index].strip().strip("|").split("|")]
        separators = [part.strip() for part in lines[index + 1].strip().strip("|").split("|")]
        if len(headers) < 2 or len(headers) != len(separators) or not all(re.fullmatch(r":?-{3,}:?", part) for part in separators):
            continue
        rows: list[list[str]] = []
        for line in lines[index + 2:]:
            if not line.strip().startswith("|") or len(rows) == 50:
                break
            row = [part.strip() for part in line.strip().strip("|").split("|")]
            if len(row) != len(headers):
                break
            rows.append(row)
        tables.append({"headers": headers, "rows": rows})
    return tables


def _doc_type(extension: str, text: str) -> str:
    sample = text[:4000].lower()
    if re.search(r"\b(invoice|fatura|nota fiscal)\b", sample):
        return "invoice"
    if re.search(r"\b(contract|contrato|agreement)\b", sample):
        return "contract"
    if re.search(r"\b(specification|spec|requisitos|requirements)\b", sample):
        return "spec"
    if re.search(r"\b(meeting|reunião|ata de reunião|minutes)\b", sample):
        return "meeting"
    if re.search(r"\b(report|relatório)\b", sample):
        return "report"
    return "table" if extension in {".csv", ".tsv"} else "document"


def doc_extract_structured(
    file_path: str, required_fields: list[str] | None = None, max_chars: int = 12000
) -> str:
    """Extract bounded, redacted structure from a supported local file."""
    timer = OpTimer()

    def fail(message: str) -> str:
        result = json.dumps({"error": message}, ensure_ascii=False, separators=(",", ":"))
        log_op(repo="documents", tool="doc_extract_structured", status="error",
               duration_ms=timer.elapsed_ms(), error=message)
        return result

    path = Path(file_path).expanduser()
    if is_sensitive_path(path) or is_sensitive_path(path.resolve()):
        return fail("Sensitive file path is blocked")
    if path.suffix.lower() not in _SUPPORTED:
        return fail(f"Unsupported file type: {path.suffix or '(none)'}")
    if not path.is_file():
        return fail("File not found")
    if max_chars < 1:
        return fail("max_chars must be positive")

    try:
        raw = _pdf_text(path) if path.suffix.lower() == ".pdf" else path.read_text(encoding="utf-8-sig")
    except (OSError, UnicodeError, ValueError, RuntimeError) as exc:
        return fail(str(exc))

    raw_chars = len(raw)
    clean, redactions = redact_text(raw[:max_chars])
    extension = path.suffix.lower()
    lines = clean.splitlines()
    headings = [match.group(1).strip() for line in lines if (match := re.match(r"^\s{0,3}#{1,6}\s+(.+?)\s*#*\s*$", line))]
    key_values: dict[str, str] = {}
    confidence: dict[str, float] = {}

    def put(key: str, value: object, score: float) -> None:
        normalized = _key(key)
        if normalized:
            key_values[normalized] = _cell(value)
            confidence[normalized] = score

    tables: list[dict[str, list]] = []
    if extension == ".json":
        try:
            parsed = json.loads(clean)
        except json.JSONDecodeError as exc:
            return fail(f"Invalid JSON: {exc.msg}")
        if isinstance(parsed, dict):
            for key, value in parsed.items():
                put(str(key), value, 0.95)
    elif extension in {".csv", ".tsv"}:
        try:
            rows = list(csv.reader(io.StringIO(clean), delimiter="," if extension == ".csv" else "\t"))
        except csv.Error as exc:
            return fail(f"Invalid table: {exc}")
        if rows:
            tables = [{"headers": rows[0], "rows": rows[1:51]}]
            if len(rows) == 2:
                for key, value in zip(rows[0], rows[1]):
                    put(key, value, 0.95)
    else:
        frontmatter_end = next((i for i, line in enumerate(lines[1:], 1) if line.strip() == "---"), None) if lines and lines[0].strip() == "---" else None
        for index, line in enumerate(lines):
            match = _PAIR.match(line)
            if match and match.group(2):
                put(match.group(1), match.group(2).strip(" \"'"), 0.95 if frontmatter_end is not None and 0 < index < frontmatter_end else 0.80)
        tables = _markdown_tables(lines)

    dates = list(dict.fromkeys(_DATE.findall(clean)))
    amounts = list(dict.fromkeys(match.group().strip() for match in _AMOUNT.finditer(clean)))
    missing = [field for field in (required_fields or []) if _key(field) not in key_values]
    checks: list[dict[str, object]] = []
    for value in dates:
        try:
            date.fromisoformat(value) if "-" in value else datetime.strptime(value, "%d/%m/%Y").date()
            passed = True
        except ValueError:
            passed = False
        checks.append({"check": "date_format", "value": value, "passed": passed})

    total = key_values.get("total", key_values.get("total_amount"))
    tax = key_values.get("tax", key_values.get("gst"))
    if "subtotal" in key_values and tax is not None and total is not None:
        numbers = [_number(value) for value in (key_values["subtotal"], tax, total)]
        amount_passed = all(value is not None for value in numbers) and abs(numbers[0] + numbers[1] - numbers[2]) <= 0.01
        checks.append({"check": "amount_check_passed", "passed": amount_passed})

    result = {
        "doc_type": _doc_type(extension, clean), "headings": headings,
        "key_values": key_values, "tables": tables, "dates": dates, "amounts": amounts,
        "validation": {"valid": not missing and all(check["passed"] for check in checks),
                       "missing_fields": missing, "checks": checks},
        "confidence": confidence,
    }
    output = json.dumps(result, ensure_ascii=False, separators=(",", ":"))
    log_op(repo="documents", tool="doc_extract_structured", status="ok",
           duration_ms=timer.elapsed_ms(), raw_chars=raw_chars,
           returned_chars=len(output), redactions=redactions)
    return output

"""Bounded, heuristic ISO/IEC 27001 Annex A source review."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from pathlib import Path

from kratos_mcp.config import DEFAULT_IGNORE_DIRS, MAX_OUTPUT_CHARS, resolve_repo_root
from kratos_mcp.core.budget import truncate_text
from kratos_mcp.core.privacy import is_sensitive_path, redact_text
from kratos_mcp.core.telemetry import OpTimer, log_op
from kratos_mcp.tools.offload import run_check

_CODE_SUFFIXES = {".py", ".ts", ".tsx", ".js", ".jsx", ".cs", ".go", ".java"}
_MAX_FILES = 200
_MAX_BYTES = 512_000
_ROUTE = re.compile(
    r"@(?:Get|Post|Put|Patch|Delete|RequestMapping|GetMapping|PostMapping|PutMapping|PatchMapping|DeleteMapping)\b"
    r"|\b(?:router|app|bp)\.(?:get|post|put|patch|delete|route)\s*\("
    r"|\[(?:HttpGet|HttpPost|HttpPut|HttpPatch|HttpDelete)\b"
    r"|\bMap(?:Get|Post|Put|Patch|Delete)\s*\("
    r"|\bHandleFunc\s*\(|\.(?:GET|POST|PUT|PATCH|DELETE)\s*\(", re.I,
)
_MUTATING = re.compile(r"Post|Put|Patch|Delete|POST|PUT|PATCH|DELETE|\.route\([^)]*methods\s*=\s*[^)]*(?:POST|PUT|PATCH|DELETE)", re.I)
_AUTH = re.compile(r"UseGuards|Authorize|AllowAnonymous|NonRbacRoute|['\"]PUBLIC['\"]|Depends|login_required|PreAuthorize|\bjwt\b|\bauth\b|rbac|middleware|permission|security", re.I)
_SQL = re.compile(r"\b(?:SELECT|INSERT|UPDATE|DELETE)\b[^\n]{0,200}(?:\+\s*\w|\$\{|\{[^{}]+\}|%s|\+\s*['\"])", re.I)
_LOG = re.compile(r"console\.log|\blogger\.|\blogging\.|\bprint\s*\(|Console\.WriteLine|fmt\.Print", re.I)
_LEAK = re.compile(r"password|secret|token|authorization|api[_-]?key", re.I)
_WEAK = re.compile(r"\b(?:md5|sha1)\b", re.I)
_CREDENTIAL = re.compile(r"auth|password|token|secret", re.I)


def host_security_check() -> str:
    """Inspect local host signals with fixed, read-only commands."""
    timer = OpTimer()
    findings: list[tuple[str, str]] = []

    def command(name: str, *args: str) -> subprocess.CompletedProcess[str] | None:
        binary = shutil.which(name)
        if not binary:
            return None
        try:
            return subprocess.run([binary, *args], capture_output=True, text=True, timeout=5, check=False)
        except (OSError, subprocess.TimeoutExpired):
            return None

    firewall = command("ufw", "status")
    if firewall is None or firewall.returncode or "status:" not in firewall.stdout.lower():
        findings.append(("INFO", "Firewall: unavailable or permission denied"))
    elif re.search(r"^status:\s+active\b", firewall.stdout, re.I | re.M):
        findings.append(("OK", "Firewall: active"))
    elif re.search(r"^status:\s+inactive\b", firewall.stdout, re.I | re.M):
        findings.append(("WARN", "Firewall: inactive"))
    else:
        findings.append(("INFO", "Firewall: status unavailable"))

    sockets = command("ss", "-tuln")
    if sockets is None or sockets.returncode:
        findings.append(("INFO", "Listening ports: unavailable"))
    else:
        exposed: set[str] = set()
        for line in sockets.stdout.splitlines():
            fields = line.split()
            if len(fields) < 5 or fields[0].lower() not in {"tcp", "udp"}:
                continue
            local = fields[4]
            if local.startswith(("0.0.0.0:", "*:", "[::]:", ":::")):
                exposed.add(local.rsplit(":", 1)[-1])
        findings.append(("WARN", f"Listening ports: exposed {', '.join(sorted(exposed))}") if exposed
                        else ("OK", "Listening ports: no wildcard listeners"))

    neighbors = command("ip", "neigh", "show")
    if neighbors is None or neighbors.returncode:
        findings.append(("INFO", "ARP neighbors: unavailable"))
    else:
        by_mac: dict[str, set[str]] = {}
        for line in neighbors.stdout.splitlines():
            fields = line.split()
            if not fields or "lladdr" not in fields:
                continue
            index = fields.index("lladdr")
            if index + 1 < len(fields):
                by_mac.setdefault(fields[index + 1].lower(), set()).add(fields[0])
        duplicates = sum(len(ips) > 1 for ips in by_mac.values())
        findings.append(("ALERT", f"ARP neighbors: {duplicates} MAC(s) map to multiple IPs; possible spoofing/MITM")
                        if duplicates else ("OK", "ARP neighbors: no duplicate MAC mappings"))

    try:
        resolv = Path("/etc/resolv.conf").read_text(encoding="utf-8")
        nameservers = [parts[1] for line in resolv.splitlines()
                       if (parts := line.split()) and parts[0] == "nameserver" and len(parts) > 1]
        findings.append(("OK", f"DNS: {', '.join(nameservers)}") if nameservers
                        else ("INFO", "DNS: no nameserver entries"))
    except (OSError, UnicodeError):
        findings.append(("INFO", "DNS: resolv.conf unavailable"))

    wifi = command("nmcli", "-t", "-f", "active,ssid,security", "dev", "wifi")
    if wifi is None or wifi.returncode:
        findings.append(("INFO", "Wi-Fi: unavailable"))
    else:
        active = [line for line in wifi.stdout.splitlines() if line.startswith("yes:")]
        if not active:
            findings.append(("INFO", "Wi-Fi: no active connection"))
        else:
            security = active[0].rsplit(":", 1)[-1].strip().upper()
            if not security or security in {"--", "OPEN"} or "WEP" in security or "WPA1" in security:
                findings.append(("ALERT", "Wi-Fi: open or weak encryption"))
            elif "WPA2" in security or "WPA3" in security:
                findings.append(("OK", f"Wi-Fi: {security}"))
            else:
                findings.append(("INFO", "Wi-Fi: security unknown"))

    sessions = command("who")
    findings.append(("INFO", "Sessions: unavailable") if sessions is None or sessions.returncode
                    else ("OK", f"Sessions: {len(sessions.stdout.splitlines())} active"))
    journal = command("journalctl", "-n", "200", "--no-pager", "-q")
    if journal is None or journal.returncode:
        findings.append(("INFO", "Authentication failures: journal unavailable"))
    else:
        failures = sum(bool(re.search(r"failed password|authentication failure", line, re.I))
                       for line in journal.stdout.splitlines())
        findings.append(("WARN", f"Authentication failures: {failures} in recent journal") if failures >= 5
                        else ("OK", f"Authentication failures: {failures} in recent journal"))

    overall = "ALERT" if any(level == "ALERT" for level, _ in findings) else "WARN" if any(
        level == "WARN" for level, _ in findings) else "OK"
    raw = "\n".join([f"Host security | {overall}", *(f"{level} {message}" for level, message in findings)])
    redacted, redactions = redact_text(raw)
    result, _ = truncate_text(redacted, max_chars=MAX_OUTPUT_CHARS)
    log_op(repo="host", tool="host_security_check", status="ok", duration_ms=timer.elapsed_ms(),
           raw_chars=len(raw), returned_chars=len(result), redactions=redactions)
    return result


def _eligible(root: Path, name: str) -> Path | None:
    path = root / name
    try:
        relative = path.relative_to(root)
        if any(part in DEFAULT_IGNORE_DIRS for part in relative.parts) or is_sensitive_path(relative):
            return None
        if path.suffix.lower() not in _CODE_SUFFIXES or not path.is_file() or path.is_symlink():
            return None
        if path.stat().st_size > _MAX_BYTES or not path.resolve().is_relative_to(root.resolve()):
            return None
        with path.open("rb") as stream:
            if b"\0" in stream.read(4096):
                return None
        return path
    except (OSError, ValueError):
        return None


def _changed(root: Path) -> list[Path]:
    names: set[str] = set()
    commands = (["git", "status", "--porcelain", "-z", "--untracked-files=all"],
                ["git", "diff", "--name-only", "-z", "HEAD"])
    for command in commands:
        try:
            result = subprocess.run(command, cwd=root, capture_output=True, timeout=5, check=False)
        except (OSError, subprocess.SubprocessError):
            continue
        if result.returncode:
            continue
        entries = result.stdout.decode("utf-8", errors="replace").split("\0")
        if "--porcelain" in command:
            index = 0
            while index < len(entries):
                entry = entries[index]
                if entry:
                    names.add(entry[3:])
                    if entry[:1] in {"R", "C"} or entry[1:2] in {"R", "C"}:
                        index += 1
                index += 1
        else:
            names.update(entry for entry in entries if entry)
    return [path for name in sorted(names) if (path := _eligible(root, name))][: _MAX_FILES]


def _repo_files(root: Path) -> list[Path]:
    files: list[Path] = []
    for directory, dirs, names in os.walk(root):
        dirs[:] = sorted(d for d in dirs if d not in DEFAULT_IGNORE_DIRS and not is_sensitive_path(Path(directory, d).relative_to(root)))
        for name in sorted(names):
            path = _eligible(root, str(Path(directory, name).relative_to(root)))
            if path:
                files.append(path)
                if len(files) >= _MAX_FILES:
                    return files
    return files


def _is_test(path: Path) -> bool:
    return any(part.lower() in {"test", "tests", "__tests__", "spec", "specs"} for part in path.parts) or bool(re.search(r"(?:^test_|_test$|\.test$|\.spec$|Tests$)", path.stem, re.I))


def _has_test(root: Path, source: Path, tests: list[Path]) -> bool:
    stem = source.stem.lower()
    return any(stem in test.stem.lower() and test != source for test in tests)


def iso27001_verify(repo_path: str | None = None, scope: str = "diff", include_audit: bool = False) -> str:
    """Review source heuristically; findings are evidence for, not proof of, certification."""
    if scope not in {"diff", "repo"}:
        raise ValueError("scope must be 'diff' or 'repo'")
    timer = OpTimer()
    root = resolve_repo_root(repo_path)
    files = _changed(root) if scope == "diff" else _repo_files(root)
    all_files = _repo_files(root)
    tests = [path for path in all_files if _is_test(path)]
    findings: list[tuple[str, str, str, str]] = []
    redactions = 0

    def add(severity: str, control: str, location: str, action: str) -> None:
        findings.append((severity, control, location, action))

    for path in files:
        relative = path.relative_to(root).as_posix()
        try:
            lines = path.read_text(encoding="utf-8").splitlines()
        except (OSError, UnicodeError):
            continue
        production = not _is_test(path)
        for number, line in enumerate(lines, 1):
            if not production or re.match(r"\s*(?:#|//|/\*|\*)", line):
                continue
            _, count = redact_text(line)
            if count:
                redactions += count
                add("MAJOR", "A.8.12/A.8.24", f"{relative}:{number}", "Remove embedded secret or token; use a managed secret store.")
            if _WEAK.search(line) and _CREDENTIAL.search(" ".join(lines[max(0, number - 3):min(len(lines), number + 2)])):
                add("MINOR", "A.8.24", f"{relative}:{number}", "Use a suitable password hashing or cryptographic algorithm.")
            if _SQL.search(line):
                add("MAJOR", "A.8.25-A.8.29", f"{relative}:{number}", "Parameterize the SQL query.")
            if _LOG.search(line) and _LEAK.search(line):
                add("MAJOR", "A.8.15/A.8.16", f"{relative}:{number}", "Remove sensitive values from logs.")
            if _ROUTE.search(line):
                context = "\n".join(lines[max(0, number - 6):min(len(lines), number + 5)])
                if not _AUTH.search(context):
                    severity = "MAJOR" if _MUTATING.search(line) else "MINOR"
                    add(severity, "A.8.2-A.8.5", f"{relative}:{number}", "Add authorization or mark the route explicitly public.")
        if production and not _has_test(root, path, tests):
            add("MINOR", "A.8.25-A.8.29", f"{relative}:1", "Add a corresponding automated test.")

    audit: list[str] = []
    if include_audit:
        if (root / "package.json").is_file():
            audit.append(run_check("npm audit --audit-level=high", repo_path=str(root)))
        elif any(path.suffix == ".py" for path in all_files) and shutil.which("pip-audit"):
            audit.append(run_check("pip-audit", repo_path=str(root)))
        else:
            audit.append("SKIPPED: no supported dependency audit tool/project")
        if any(item.startswith("FAIL") for item in audit):
            add("MAJOR", "A.8.8", "dependency-manifest:1", "Review and remediate high-severity dependency findings.")

    major = sum(item[0] == "MAJOR" for item in findings)
    minor = sum(item[0] == "MINOR" for item in findings)
    status = "MAJOR" if major else "MINOR" if minor else "PASS"
    output = [f"ISO/IEC 27001 Clauses 9.2 & 10.1 | {status} | {len(files)} code files ({scope}) | MAJOR {major}, MINOR {minor}"]
    for severity in ("MAJOR", "MINOR"):
        group = [item for item in findings if item[0] == severity]
        if group:
            output.append(f"{severity} findings:")
            output.extend(f"- {control} {location}: {action}" for _, control, location, action in group)
    if not files and scope == "diff":
        output.append("No changed code files to inspect.")
    if audit:
        output.append("A.8.8 audit: " + " | ".join(audit))
    raw = "\n".join(output)
    result, _ = truncate_text(raw, max_chars=MAX_OUTPUT_CHARS)
    log_op(repo=root.name, tool="iso27001_verify", status="ok", duration_ms=timer.elapsed_ms(), raw_chars=len(raw), returned_chars=len(result), redactions=redactions)
    return result

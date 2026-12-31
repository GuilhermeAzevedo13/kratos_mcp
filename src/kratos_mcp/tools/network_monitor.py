"""Read-only local network diagnostics and a small trusted-device registry."""

from __future__ import annotations

import ipaddress
import json
import re
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

from kratos_mcp import config
from kratos_mcp.core.telemetry import log_op


_MAC_RE = re.compile(r"^([0-9A-Fa-f]{2}:){5}[0-9A-Fa-f]{2}$")
_VENDORS = {
    "00:03:93": "Apple", "28:CF:E9": "Apple", "F0:18:98": "Apple",
    "00:12:47": "Samsung", "28:39:26": "Samsung", "8C:77:12": "Samsung",
    "00:1B:21": "Intel", "3C:95:09": "Intel", "A4:34:D9": "Intel",
    "14:CC:20": "TP-Link", "50:C7:BF": "TP-Link", "EC:08:6B": "TP-Link",
    "24:0A:C4": "Espressif", "30:AE:A4": "Espressif", "84:F3:EB": "Espressif",
    "64:09:80": "Xiaomi", "78:02:F8": "Xiaomi", "FC:64:BA": "Xiaomi",
    "00:E0:4C": "Realtek", "52:54:00": "Realtek",
    "B8:27:EB": "Raspberry Pi", "DC:A6:32": "Raspberry Pi", "E4:5F:01": "Raspberry Pi",
    "54:60:09": "Google", "F4:F5:D8": "Google",
    "44:65:0D": "Amazon", "FC:A6:67": "Amazon",
    "00:1E:75": "LG", "A8:23:FE": "LG",
    "00:14:22": "Dell", "18:03:73": "Dell",
    "00:1A:4B": "HP", "3C:D9:2B": "HP",
    "00:09:6B": "Lenovo", "00:21:CC": "Lenovo",
    "00:18:82": "Huawei", "48:46:FB": "Huawei",
    "00:1A:77": "Motorola", "A4:70:D6": "Motorola",
    "00:1D:60": "Asus", "AC:22:0B": "Asus",
    "00:27:22": "Ubiquiti", "24:A4:3C": "Ubiquiti",
}


def _command(args: list[str]) -> str:
    """Run only fixed diagnostic commands; unavailable tools yield empty output."""
    try:
        result = subprocess.run(args, capture_output=True, text=True, timeout=5, check=False)
    except (OSError, subprocess.TimeoutExpired):
        return ""
    return result.stdout if result.returncode == 0 or args[0] == "ping" else ""


def _known_path(state_dir: str | None) -> Path:
    return (Path(state_dir) if state_dir else config.STATE_DIR) / "known_devices.json"


def _load_known(path: Path) -> dict:
    if not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("known_devices.json must contain a JSON object")
    return data


def _save_known(path: Path, known: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(known, ensure_ascii=False, sort_keys=True), encoding="utf-8")


def _neighbors(output: str, known: dict) -> list[dict]:
    devices = []
    seen = set()
    for line in output.splitlines():
        parts = line.split()
        if len(parts) < 5 or "dev" not in parts or "lladdr" not in parts:
            continue
        try:
            ip = parts[0]
            interface = parts[parts.index("dev") + 1]
            mac = parts[parts.index("lladdr") + 1].upper()
        except IndexError:
            continue
        if not _MAC_RE.fullmatch(mac) or (ip, interface, mac) in seen:
            continue
        seen.add((ip, interface, mac))
        entry = known.get(mac, {})
        devices.append({
            "ip": ip, "interface": interface, "mac": mac,
            "state": parts[-1], "vendor": _VENDORS.get(mac[:8], "Unknown"),
            "trusted": mac in known,
            "label": entry.get("label") if isinstance(entry, dict) else None,
        })
    return devices


def _gateway(output: str) -> dict:
    for line in output.splitlines():
        parts = line.split()
        if not parts or parts[0] != "default":
            continue
        ip = parts[parts.index("via") + 1] if "via" in parts and parts.index("via") + 1 < len(parts) else None
        interface = parts[parts.index("dev") + 1] if "dev" in parts and parts.index("dev") + 1 < len(parts) else None
        return {"ip": ip, "interface": interface}
    return {"ip": None, "interface": None}


def _split_nmcli(line: str) -> list[str]:
    fields = re.split(r"(?<!\\):", line)
    return [field.replace(r"\:", ":").replace(r"\\", "\\") for field in fields]


def _wifi(output: str) -> dict:
    for line in output.splitlines():
        fields = _split_nmcli(line)
        if len(fields) >= 6 and fields[0].lower() in {"yes", "*"}:
            return dict(zip(("active", "ssid", "signal", "rate", "freq", "security"), fields[:6]))
    return {"active": False, "ssid": None, "signal": None, "rate": None, "freq": None, "security": None}


def _ping(host: str) -> dict:
    output = _command(["ping", "-c", "2", "-W", "1", host])
    loss = re.search(r"([\d.]+)%\s*packet loss", output)
    rtt = re.search(r"(?:rtt|round-trip)\s+min/avg/max(?:/mdev|/stddev)?\s*=\s*[\d.]+/([\d.]+)", output)
    return {"avg_rtt_ms": float(rtt.group(1)) if rtt else None,
            "packet_loss_pct": float(loss.group(1)) if loss else None}


def _diagnosis(gateway: dict, upstream: dict) -> str:
    gw_avg, gw_loss = gateway["avg_rtt_ms"], gateway["packet_loss_pct"]
    if gw_loss is not None and gw_loss > 0 or gw_avg is not None and gw_avg > 40:
        return "wifi_or_router_congestion"
    if gw_avg is None or gw_loss is None:
        return "unknown"
    up_avg, up_loss = upstream["avg_rtt_ms"], upstream["packet_loss_pct"]
    if up_loss is not None and up_loss > 0 or up_avg is not None and up_avg > 100:
        return "isp_or_upstream_latency"
    if up_avg is None or up_loss is None:
        return "unknown"
    return "healthy"


def wifi_network_monitor(
    action: str = "scan", mac: str | None = None, label: str | None = None,
    ping_check: bool = True, state_dir: str | None = None,
) -> str:
    """Inspect local network tables, or manage labels for explicitly trusted MACs."""
    started = time.monotonic()
    if action not in {"scan", "trust", "untrust", "list_known"}:
        raise ValueError(f"Unsupported action: {action}")
    path = _known_path(state_dir)
    known = _load_known(path)

    if action in {"trust", "untrust"}:
        if not isinstance(mac, str) or not _MAC_RE.fullmatch(mac):
            raise ValueError("mac must be six colon-separated hexadecimal octets")
        mac = mac.upper()
        if action == "trust":
            if not isinstance(label, str) or not label.strip():
                raise ValueError("label must be non-empty")
            known[mac] = {"label": label.strip(), "added_at": datetime.now(timezone.utc).isoformat()}
        else:
            known.pop(mac, None)
        _save_known(path, known)
        result = {"action": action, "mac": mac, "known_devices": known}
    elif action == "list_known":
        result = known
    else:
        devices = _neighbors(_command(["ip", "neigh", "show"]), known)
        unknown = [device for device in devices if not device["trusted"]]
        ips_by_mac: dict[str, set[str]] = {}
        for device in devices:
            try:
                if ipaddress.ip_address(device["ip"]).version == 4:
                    ips_by_mac.setdefault(device["mac"], set()).add(device["ip"])
            except ValueError:
                continue
        duplicates = [{"mac": address, "ips": sorted(ips)} for address, ips in sorted(ips_by_mac.items()) if len(ips) > 1]
        gateway = _gateway(_command(["ip", "route", "show", "default"]))
        wifi = _wifi(_command(["nmcli", "-t", "-f", "ACTIVE,SSID,SIGNAL,RATE,FREQ,SECURITY", "dev", "wifi"]))
        gateway_latency = _ping(gateway["ip"]) if ping_check and gateway["ip"] else {"avg_rtt_ms": None, "packet_loss_pct": None}
        upstream_latency = _ping("1.1.1.1") if ping_check else {"avg_rtt_ms": None, "packet_loss_pct": None}
        result = {
            "gateway": gateway, "wifi": wifi,
            "latency": {"gateway": gateway_latency, "upstream": upstream_latency},
            "bottleneck_diagnosis": _diagnosis(gateway_latency, upstream_latency),
            "total_devices": len(devices), "unknown_count": len(unknown),
            "duplicate_mac_alerts": duplicates, "devices": devices, "unknown_devices": unknown,
        }

    log_op(repo="network", tool="wifi_network_monitor", status="ok",
           duration_ms=round((time.monotonic() - started) * 1000))
    return json.dumps(result, ensure_ascii=False, separators=(",", ":"))

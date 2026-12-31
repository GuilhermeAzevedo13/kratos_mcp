"""Unit tests for read-only network monitoring and trusted-device labels."""

import json
import subprocess
from unittest.mock import patch

import pytest

from kratos_mcp.tools.network_monitor import wifi_network_monitor


NEIGHBORS = """\
192.168.1.10 dev wlan0 lladdr B8:27:EB:11:22:33 REACHABLE
192.168.1.11 dev wlan0 lladdr 24:0a:c4:aa:bb:cc STALE
192.168.1.12 dev wlan0 lladdr 24:0A:C4:AA:BB:CC DELAY
192.168.1.13 dev wlan0 lladdr invalid REACHABLE
192.168.1.14 dev wlan0 INCOMPLETE
"""
ROUTE = "default via 192.168.1.1 dev wlan0 proto dhcp metric 600\n"
WIFI = "yes:Home\\:Office:72:144 Mbit/s:5180 MHz:WPA2\nno:Guest:40:54 Mbit/s:2412 MHz:WPA2\n"


def completed(args, output, returncode=0):
    return subprocess.CompletedProcess(args, returncode, output, "")


def fake_network(args, **kwargs):
    assert kwargs == {"capture_output": True, "text": True, "timeout": 5, "check": False}
    if args == ["ip", "neigh", "show"]:
        return completed(args, NEIGHBORS)
    if args == ["ip", "route", "show", "default"]:
        return completed(args, ROUTE)
    if args == ["nmcli", "-t", "-f", "ACTIVE,SSID,SIGNAL,RATE,FREQ,SECURITY", "dev", "wifi"]:
        return completed(args, WIFI)
    if args == ["ping", "-c", "2", "-W", "1", "192.168.1.1"]:
        return completed(args, "2 packets transmitted, 2 received, 0% packet loss\nrtt min/avg/max/mdev = 2/4/6/1 ms\n")
    if args == ["ping", "-c", "2", "-W", "1", "1.1.1.1"]:
        return completed(args, "2 packets transmitted, 2 received, 0% packet loss\nrtt min/avg/max/mdev = 15/20/25/2 ms\n")
    raise AssertionError(f"Unexpected command: {args}")


def test_scan_unknown_duplicate_vendor_and_latency(tmp_path):
    with patch("kratos_mcp.tools.network_monitor.subprocess.run", side_effect=fake_network) as run, \
         patch("kratos_mcp.tools.network_monitor.log_op") as log:
        result = json.loads(wifi_network_monitor(state_dir=str(tmp_path)))
    assert result["gateway"] == {"ip": "192.168.1.1", "interface": "wlan0"}
    assert result["wifi"]["ssid"] == "Home:Office"
    assert result["wifi"]["security"] == "WPA2"
    assert result["total_devices"] == 3
    assert result["unknown_count"] == 3
    assert result["devices"][0]["vendor"] == "Raspberry Pi"
    assert result["devices"][1]["vendor"] == "Espressif"
    assert result["unknown_devices"] == result["devices"]
    assert result["duplicate_mac_alerts"] == [
        {"mac": "24:0A:C4:AA:BB:CC", "ips": ["192.168.1.11", "192.168.1.12"]}
    ]
    assert result["latency"]["gateway"]["avg_rtt_ms"] == 4
    assert result["bottleneck_diagnosis"] == "healthy"
    assert run.call_count == 5
    log.assert_called_once()
    assert log.call_args.kwargs["repo"] == "network"
    assert log.call_args.kwargs["status"] == "ok"


def test_trust_list_untrust_and_validation(tmp_path):
    with patch("kratos_mcp.tools.network_monitor.log_op"), \
         patch("kratos_mcp.tools.network_monitor.subprocess.run") as run:
        trusted = json.loads(wifi_network_monitor("trust", "b8:27:eb:11:22:33", "  Laptop  ", state_dir=str(tmp_path)))
        assert trusted["mac"] == "B8:27:EB:11:22:33"
        known = json.loads(wifi_network_monitor("list_known", state_dir=str(tmp_path)))
        assert known["B8:27:EB:11:22:33"]["label"] == "Laptop"
        assert known["B8:27:EB:11:22:33"]["added_at"]
        assert json.loads((tmp_path / "known_devices.json").read_text()) == known
        removed = json.loads(wifi_network_monitor("untrust", "b8:27:eb:11:22:33", state_dir=str(tmp_path)))
        assert removed["known_devices"] == {}
        assert json.loads(wifi_network_monitor("list_known", state_dir=str(tmp_path))) == {}
        run.assert_not_called()

    with pytest.raises(ValueError, match="mac must"):
        wifi_network_monitor("trust", "not-a-mac", "Device", state_dir=str(tmp_path))
    with pytest.raises(ValueError, match="label must"):
        wifi_network_monitor("trust", "B8:27:EB:11:22:33", "  ", state_dir=str(tmp_path))
    with pytest.raises(ValueError, match="Unsupported action"):
        wifi_network_monitor("probe", state_dir=str(tmp_path))


def test_trusted_scan_and_ping_disabled(tmp_path):
    with patch("kratos_mcp.tools.network_monitor.log_op"):
        wifi_network_monitor("trust", "B8:27:EB:11:22:33", "Pi", state_dir=str(tmp_path))
    with patch("kratos_mcp.tools.network_monitor.subprocess.run", side_effect=fake_network) as run, \
         patch("kratos_mcp.tools.network_monitor.log_op"):
        result = json.loads(wifi_network_monitor(ping_check=False, state_dir=str(tmp_path)))
    assert result["devices"][0]["trusted"] is True
    assert result["devices"][0]["label"] == "Pi"
    assert result["unknown_count"] == 2
    assert result["bottleneck_diagnosis"] == "unknown"
    assert run.call_count == 3


@pytest.mark.parametrize(
    ("gateway_output", "upstream_output", "expected"),
    [
        ("1 packets transmitted, 1 received, 50% packet loss\nrtt min/avg/max/mdev = 2/3/4/1 ms", "", "wifi_or_router_congestion"),
        ("2 packets transmitted, 2 received, 0% packet loss\nrtt min/avg/max/mdev = 20/45/50/2 ms", "", "wifi_or_router_congestion"),
        ("2 packets transmitted, 2 received, 0% packet loss\nrtt min/avg/max/mdev = 2/4/6/1 ms", "2 packets transmitted, 1 received, 50% packet loss\nrtt min/avg/max/mdev = 100/110/120/2 ms", "isp_or_upstream_latency"),
        ("2 packets transmitted, 2 received, 0% packet loss\nrtt min/avg/max/mdev = 2/4/6/1 ms", "", "unknown"),
    ],
)
def test_bottleneck_diagnosis(tmp_path, gateway_output, upstream_output, expected):
    def run(args, **kwargs):
        if args[0] == "ping":
            output = gateway_output if args[-1] == "192.168.1.1" else upstream_output
            return completed(args, output, 1 if "50% packet loss" in output else 0)
        return fake_network(args, **kwargs)

    with patch("kratos_mcp.tools.network_monitor.subprocess.run", side_effect=run), \
         patch("kratos_mcp.tools.network_monitor.log_op"):
        result = json.loads(wifi_network_monitor(state_dir=str(tmp_path)))
    assert result["bottleneck_diagnosis"] == expected


def test_nmcli_unavailable_is_graceful(tmp_path):
    def run(args, **kwargs):
        if args[0] == "nmcli":
            raise FileNotFoundError("nmcli")
        return fake_network(args, **kwargs)

    with patch("kratos_mcp.tools.network_monitor.subprocess.run", side_effect=run), \
         patch("kratos_mcp.tools.network_monitor.log_op"):
        result = json.loads(wifi_network_monitor(ping_check=False, state_dir=str(tmp_path)))
    assert result["wifi"]["ssid"] is None
    assert result["total_devices"] == 3

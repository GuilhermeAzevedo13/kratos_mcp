"""Free LLM quota & rate-limit governor with context-aware routing and headroom dosing."""

from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from kratos_mcp.config import ALLOW_KEYLESS_KILO, QUOTA_SAFETY_MARGIN, STATE_DIR

SAFETY_MARGIN = QUOTA_SAFETY_MARGIN


@dataclass(frozen=True)
class ProviderSpec:
    name: str
    kind: str  # "openai_compat" | "gemini" | "cloudflare"
    base_url: str
    model: str
    env_key: str | None
    tpm_limit: int
    rpm_limit: int
    rpd_limit: int
    tpd_limit: int | None = None
    trains_data: bool = False
    extra_env_key: str | None = None
    capabilities: tuple[str, ...] = ("general",)

    @property
    def active_model(self) -> str:
        env_override = os.getenv(f"KRATOS_MODEL_{self.name.upper()}", "").strip()
        return env_override or self.model

    @property
    def safe_tpm(self) -> int:
        return int(self.tpm_limit * SAFETY_MARGIN)

    @property
    def safe_rpm(self) -> int:
        return max(1, int(self.rpm_limit * SAFETY_MARGIN))

    @property
    def safe_rpd(self) -> int:
        return max(1, int(self.rpd_limit * SAFETY_MARGIN))

    @property
    def safe_tpd(self) -> int | None:
        return int(self.tpd_limit * SAFETY_MARGIN) if self.tpd_limit else None


PROVIDERS: tuple[ProviderSpec, ...] = (
    ProviderSpec(
        name="cerebras",
        kind="openai_compat",
        base_url="https://api.cerebras.ai/v1",
        model="gpt-oss-120b",
        env_key="CEREBRAS_API_KEY",
        tpm_limit=30_000,
        rpm_limit=5,
        rpd_limit=14_400,
        tpd_limit=1_000_000,
        trains_data=False,
        capabilities=("coding", "reasoning", "fast"),
    ),
    ProviderSpec(
        name="groq",
        kind="openai_compat",
        base_url="https://api.groq.com/openai/v1",
        model="llama-3.3-70b-versatile",
        env_key="GROQ_API_KEY",
        tpm_limit=12_000,
        rpm_limit=30,
        rpd_limit=1_000,
        trains_data=False,
        capabilities=("fast", "coding"),
    ),
    # All NVIDIA NIM models share the single NVIDIA_API_KEY
    ProviderSpec(
        name="nvidia_minimax",
        kind="openai_compat",
        base_url="https://integrate.api.nvidia.com/v1",
        model="minimaxai/minimax-m3.1-flash",
        env_key="NVIDIA_API_KEY",
        tpm_limit=24_000,
        rpm_limit=40,
        rpd_limit=2_000,
        trains_data=False,
        capabilities=("coding", "fast"),
    ),
    ProviderSpec(
        name="nvidia_kimi",
        kind="openai_compat",
        base_url="https://integrate.api.nvidia.com/v1",
        model="moonshotai/kimi-k3.1-pro",
        env_key="NVIDIA_API_KEY",
        tpm_limit=80_000,
        rpm_limit=40,
        rpd_limit=2_000,
        trains_data=False,
        capabilities=("coding", "long_context"),
    ),
    ProviderSpec(
        name="nvidia_nemotron_super",
        kind="openai_compat",
        base_url="https://integrate.api.nvidia.com/v1",
        model="nvidia/nemotron-3.5-super-vl-120b-a12b",
        env_key="NVIDIA_API_KEY",
        tpm_limit=40_000,
        rpm_limit=40,
        rpd_limit=2_000,
        trains_data=False,
        capabilities=("reasoning", "coding"),
    ),
    ProviderSpec(
        name="nvidia_nemotron_ultra",
        kind="openai_compat",
        base_url="https://integrate.api.nvidia.com/v1",
        model="nvidia/nemotron-3-ultra-550b-a55b",
        env_key="NVIDIA_API_KEY",
        tpm_limit=80_000,
        rpm_limit=40,
        rpd_limit=2_000,
        trains_data=False,
        capabilities=("reasoning", "coding", "long_context"),
    ),
    ProviderSpec(
        name="nvidia_laguna",
        kind="openai_compat",
        base_url="https://integrate.api.nvidia.com/v1",
        model="poolside/laguna-xs-2.1",
        env_key="NVIDIA_API_KEY",
        tpm_limit=24_000,
        rpm_limit=40,
        rpd_limit=2_000,
        trains_data=False,
        capabilities=("coding", "fast"),
    ),
    ProviderSpec(
        name="nvidia_nemotron_fast",
        kind="openai_compat",
        base_url="https://integrate.api.nvidia.com/v1",
        model="nvidia/nemotron-3.5-lightning-30b-a3b",
        env_key="NVIDIA_API_KEY",
        tpm_limit=24_000,
        rpm_limit=40,
        rpd_limit=2_000,
        trains_data=False,
        capabilities=("fast",),
    ),
    ProviderSpec(
        name="cloudflare_deepseek",
        kind="cloudflare",
        base_url="https://api.cloudflare.com/client/v4/accounts/{account_id}/ai/v1",
        model="@cf/deepseek-ai/deepseek-r1-distill-qwen-32b",
        env_key="CLOUDFLARE_API_TOKEN",
        extra_env_key="CLOUDFLARE_ACCOUNT_ID",
        tpm_limit=16_000,
        rpm_limit=30,
        rpd_limit=500,
        trains_data=False,
        capabilities=("reasoning", "coding"),
    ),
    ProviderSpec(
        name="gemini_flash_lite",
        kind="gemini",
        base_url="https://generativelanguage.googleapis.com/v1beta",
        model="gemini-flash-lite-latest",
        env_key="GEMINI_API_KEY",
        tpm_limit=250_000,
        rpm_limit=15,
        rpd_limit=500,
        trains_data=True,
        capabilities=("long_context", "fast", "reasoning"),
    ),
    ProviderSpec(
        name="codestral",
        kind="openai_compat",
        base_url="https://codestral.mistral.ai/v1",
        model="codestral-latest",
        env_key="MISTRAL_API_KEY",
        tpm_limit=32_000,
        rpm_limit=30,
        rpd_limit=2_000,
        trains_data=True,
        capabilities=("coding",),
    ),
    ProviderSpec(
        name="openrouter",
        kind="openai_compat",
        base_url="https://openrouter.ai/api/v1",
        model="google/gemma-4-31b-it:free",
        env_key="OPENROUTER_API_KEY",
        tpm_limit=16_000,
        rpm_limit=20,
        rpd_limit=50,
        trains_data=True,
        capabilities=("fast", "reasoning"),
    ),
    ProviderSpec(
        name="kilo",
        kind="openai_compat",
        base_url="https://api.kilo.ai/api/gateway",
        model="kilo/auto-free",
        env_key=None,
        tpm_limit=16_000,
        rpm_limit=20,
        rpd_limit=1_200,
        trains_data=True,
        capabilities=("fast", "coding"),
    ),
)


def _parse_int_header(headers: dict[str, str], *names: str) -> int | None:
    lower = {k.lower(): v for k, v in headers.items()}
    for n in names:
        val = lower.get(n.lower())
        if val is not None:
            m = re.search(r"\d+", str(val))
            if m:
                return int(m.group(0))
    return None


class QuotaGovernor:
    """Tracks per-provider TPM/RPM/RPD/TPD and doses usage by context fit + remaining headroom."""

    def __init__(self, state_path: Path | None = None) -> None:
        self.state_path = state_path or (STATE_DIR / "quota.json")
        self.state_path.parent.mkdir(parents=True, exist_ok=True)

    def _today(self) -> str:
        return datetime.now(timezone.utc).strftime("%Y-%m-%d")

    def _load(self) -> dict:
        if not self.state_path.is_file():
            return {"day": self._today(), "providers": {}}
        try:
            data = json.loads(self.state_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return {"day": self._today(), "providers": {}}
        if data.get("day") != self._today():
            return {"day": self._today(), "providers": {}}
        return data

    def _save(self, data: dict) -> None:
        self.state_path.write_text(json.dumps(data, indent=2), encoding="utf-8")

    def _prune_minute_events(self, entry: dict, now: float) -> list[dict]:
        events = [e for e in entry.get("minute_events", []) if now - e["ts"] < 60.0]
        entry["minute_events"] = events
        return events

    def _has_credentials(self, spec: ProviderSpec) -> bool:
        if spec.env_key is not None and not os.getenv(spec.env_key, "").strip():
            return False
        if spec.extra_env_key is not None and not os.getenv(spec.extra_env_key, "").strip():
            return False
        return True

    def _headroom_score(
        self,
        spec: ProviderSpec,
        entry: dict,
        estimated_tokens: int,
        now: float,
        task_type: str = "general",
    ) -> float:
        """Return score combining remaining quota headroom and context capability match."""
        events = self._prune_minute_events(entry, now)
        used_rpm = len(events)
        used_tpm = sum(e["tokens"] for e in events)
        used_rpd = entry.get("day_reqs", 0)

        reported_at = entry.get("headers_ts", 0.0)
        rem_tpm_ratio = max(0.0, (spec.safe_tpm - used_tpm - estimated_tokens) / max(1, spec.safe_tpm))
        rem_rpm_ratio = max(0.0, (spec.safe_rpm - used_rpm - 1) / max(1, spec.safe_rpm))
        rem_rpd_ratio = max(0.0, (spec.safe_rpd - used_rpd - 1) / max(1, spec.safe_rpd))

        if now - reported_at < 60.0:
            hdr_tok = entry.get("hdr_rem_tokens")
            hdr_req = entry.get("hdr_rem_requests")
            if isinstance(hdr_tok, int) and spec.tpm_limit > 0:
                rem_tpm_ratio = min(rem_tpm_ratio, max(0.0, (hdr_tok - estimated_tokens) / spec.tpm_limit))
            if isinstance(hdr_req, int) and spec.rpm_limit > 0:
                rem_rpm_ratio = min(rem_rpm_ratio, max(0.0, hdr_req / spec.rpm_limit))

        headroom = min(rem_tpm_ratio, rem_rpm_ratio, rem_rpd_ratio)
        fit_bonus = 0.25 if (task_type != "general" and task_type in spec.capabilities) else 0.0
        return headroom + fit_bonus

    def pick_provider(
        self,
        estimated_tokens: int,
        allow_training: bool = False,
        require_key: bool = True,
        exclude: set[str] | None = None,
        task_type: str = "general",
    ) -> ProviderSpec | None:
        """Select the best eligible free provider based on task_type fit and remaining quota."""
        data = self._load()
        now = time.time()
        providers_state = data.setdefault("providers", {})
        best: tuple[float, ProviderSpec] | None = None

        for spec in PROVIDERS:
            if exclude and spec.name in exclude:
                continue
            if not allow_training and spec.trains_data:
                continue
            if require_key and spec.env_key is None and not (ALLOW_KEYLESS_KILO or os.getenv("KRATOS_ALLOW_KEYLESS_KILO") == "1"):
                continue
            if not self._has_credentials(spec):
                continue
            if estimated_tokens > spec.safe_tpm:
                continue

            entry = providers_state.setdefault(
                spec.name,
                {"day_reqs": 0, "day_tokens": 0, "minute_events": [], "cooldown_until": 0.0},
            )
            if entry.get("cooldown_until", 0.0) > now:
                continue
            if entry.get("day_reqs", 0) >= spec.safe_rpd:
                continue
            if spec.safe_tpd and entry.get("day_tokens", 0) + estimated_tokens > spec.safe_tpd:
                continue

            events = self._prune_minute_events(entry, now)
            if len(events) >= spec.safe_rpm:
                continue
            if sum(e["tokens"] for e in events) + estimated_tokens > spec.safe_tpm:
                continue

            score = self._headroom_score(spec, entry, estimated_tokens, now, task_type=task_type)
            if best is None or score > best[0]:
                best = (score, spec)

        return best[1] if best else None

    def record_usage(self, provider_name: str, tokens: int) -> None:
        data = self._load()
        now = time.time()
        entry = data.setdefault("providers", {}).setdefault(
            provider_name,
            {"day_reqs": 0, "day_tokens": 0, "minute_events": [], "cooldown_until": 0.0},
        )
        self._prune_minute_events(entry, now)
        entry["minute_events"].append({"ts": now, "tokens": max(1, tokens)})
        entry["day_reqs"] = entry.get("day_reqs", 0) + 1
        entry["day_tokens"] = entry.get("day_tokens", 0) + max(1, tokens)
        self._save(data)

    def update_from_headers(self, provider_name: str, headers: dict[str, str]) -> None:
        """Sync real-time remaining requests/tokens from HTTP rate-limit headers."""
        rem_req = _parse_int_header(headers, "x-ratelimit-remaining-requests", "ratelimit-remaining")
        rem_tok = _parse_int_header(headers, "x-ratelimit-remaining-tokens")
        retry_after = _parse_int_header(headers, "retry-after")
        if rem_req is None and rem_tok is None and retry_after is None:
            return

        data = self._load()
        now = time.time()
        entry = data.setdefault("providers", {}).setdefault(
            provider_name,
            {"day_reqs": 0, "day_tokens": 0, "minute_events": [], "cooldown_until": 0.0},
        )
        entry["headers_ts"] = now
        if rem_req is not None:
            entry["hdr_rem_requests"] = rem_req
        if rem_tok is not None:
            entry["hdr_rem_tokens"] = rem_tok
        if retry_after is not None and retry_after > 0:
            entry["cooldown_until"] = max(entry.get("cooldown_until", 0.0), now + retry_after)
        self._save(data)

    def mark_rate_limited(self, provider_name: str, cooldown_sec: int = 65) -> None:
        data = self._load()
        entry = data.setdefault("providers", {}).setdefault(
            provider_name,
            {"day_reqs": 0, "day_tokens": 0, "minute_events": [], "cooldown_until": 0.0},
        )
        entry["cooldown_until"] = time.time() + cooldown_sec
        self._save(data)

    def get_status(self) -> dict:
        data = self._load()
        now = time.time()
        out: dict[str, dict] = {}
        for spec in PROVIDERS:
            entry = data.get("providers", {}).get(spec.name, {})
            events = [e for e in entry.get("minute_events", []) if now - e["ts"] < 60.0]
            used_tpm = sum(e["tokens"] for e in events)
            used_rpm = len(events)
            used_rpd = entry.get("day_reqs", 0)
            free_pct = int(
                min(
                    max(0.0, (spec.safe_tpm - used_tpm) / max(1, spec.safe_tpm)),
                    max(0.0, (spec.safe_rpm - used_rpm) / max(1, spec.safe_rpm)),
                    max(0.0, (spec.safe_rpd - used_rpd) / max(1, spec.safe_rpd)),
                )
                * 100
            )
            out[spec.name] = {
                "configured": self._has_credentials(spec),
                "model": spec.active_model,
                "capabilities": list(spec.capabilities),
                "trains_data": spec.trains_data,
                "safe_tpm": spec.safe_tpm,
                "used_tpm_1m": used_tpm,
                "safe_rpm": spec.safe_rpm,
                "used_rpm_1m": used_rpm,
                "safe_rpd": spec.safe_rpd,
                "used_rpd": used_rpd,
                "free_pct": free_pct,
                "cooldown_sec": max(0, int(entry.get("cooldown_until", 0.0) - now)),
            }
        return out

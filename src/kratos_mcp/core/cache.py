"""Local SHA-256 response cache to avoid re-spending free or paid LLM tokens on identical inputs."""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

from kratos_mcp.config import CACHE_TTL_SEC, STATE_DIR


class ResponseCache:
    """Bounded JSON hash cache with TTL."""

    def __init__(self, cache_path: Path | None = None, ttl_sec: int | None = None, max_entries: int = 200) -> None:
        self.cache_path = cache_path or (STATE_DIR / "llm_cache.json")
        self.ttl_sec = CACHE_TTL_SEC if ttl_sec is None else ttl_sec
        self.max_entries = max_entries
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _hash_key(raw_key: str) -> str:
        return hashlib.sha256(raw_key.encode("utf-8", errors="ignore")).hexdigest()[:24]

    def _load(self) -> dict:
        if not self.cache_path.is_file():
            return {}
        try:
            data = json.loads(self.cache_path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except (OSError, json.JSONDecodeError):
            return {}

    def _save(self, data: dict) -> None:
        if len(data) > self.max_entries:
            sorted_items = sorted(data.items(), key=lambda kv: kv[1].get("ts", 0.0), reverse=True)[: self.max_entries]
            data = dict(sorted_items)
        self.cache_path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")

    def get(self, raw_key: str) -> str | None:
        if self.ttl_sec <= 0:
            return None
        key = self._hash_key(raw_key)
        data = self._load()
        entry = data.get(key)
        if not isinstance(entry, dict):
            return None
        if time.time() - float(entry.get("ts", 0.0)) > self.ttl_sec:
            return None
        val = entry.get("value")
        return val if isinstance(val, str) else None

    def set(self, raw_key: str, value: str) -> None:
        if self.ttl_sec <= 0:
            return
        key = self._hash_key(raw_key)
        data = self._load()
        data[key] = {"ts": time.time(), "value": value}
        self._save(data)

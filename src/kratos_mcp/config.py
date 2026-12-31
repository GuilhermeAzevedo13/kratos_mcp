"""Central configuration and dynamic repository resolution."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

_BASE_IGNORE_DIRS = {
    ".git",
    "node_modules",
    ".venv",
    "venv",
    "__pycache__",
    "dist",
    "build",
    ".next",
    ".nuxt",
    "target",
    "graphify-out",
    ".pytest_cache",
    ".mypy_cache",
    "coverage",
}


def _load_dotenv() -> None:
    """Load key=value pairs from PROJECT_ROOT/.env without overriding OS env."""
    env_file = PROJECT_ROOT / ".env"
    if not env_file.is_file():
        return
    for raw_line in env_file.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, val = line.partition("=")
        key = key.strip()
        val = val.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = val


def _safe_float(value: str, default: float) -> float:
    try: return float(value)
    except (TypeError, ValueError): return default


def _safe_int(value: str, default: int) -> int:
    try: return int(value)
    except (TypeError, ValueError): return default


_load_dotenv()

LOG_DIR = Path(os.getenv("KRATOS_LOG_DIR", str(PROJECT_ROOT / "logs"))).expanduser()
STATE_DIR = Path(os.getenv("KRATOS_STATE_DIR", str(PROJECT_ROOT / "state"))).expanduser()
MODELS_DIR = Path(os.getenv("KRATOS_MODELS_DIR", str(PROJECT_ROOT / "models"))).expanduser()
LOCAL_ML_ENABLED = os.getenv("KRATOS_LOCAL_ML", "1").strip().lower() not in {"0", "false", "no"}
LOCAL_CONFIDENCE_THRESHOLD = max(0.1, min(0.99, _safe_float(os.getenv("KRATOS_LOCAL_CONFIDENCE_THRESHOLD", "0.78"), 0.78)))
DISTILL_CAPTURE = os.getenv("KRATOS_DISTILL_CAPTURE", "1").strip().lower() in {"1", "true", "yes"}
ONNX_THREADS = max(1, _safe_int(os.getenv("KRATOS_ONNX_THREADS", "2"), 2))

OBSIDIAN_VAULT = Path(
    os.getenv("KRATOS_OBSIDIAN_VAULT", "/home/guilherme/Documentos/obsidian/kratos-knowledge")
).expanduser()

_default_codex_home = Path(os.getenv("CODEX_HOME", "~/.codex")).expanduser()
CODEX_SESSIONS_DIR = Path(
    os.getenv("KRATOS_CODEX_SESSIONS_DIR", str(_default_codex_home / "sessions"))
).expanduser()

PRIVACY_MODE = os.getenv("KRATOS_PRIVACY_MODE", "strict").strip().lower()
ALLOW_KEYLESS_KILO = os.getenv("KRATOS_ALLOW_KEYLESS_KILO", "0").strip().lower() in {"1", "true", "yes"}

QUOTA_SAFETY_MARGIN = max(0.1, min(1.0, float(os.getenv("KRATOS_QUOTA_SAFETY_MARGIN", "0.80"))))
LLM_TIMEOUT_SEC = max(5.0, float(os.getenv("KRATOS_LLM_TIMEOUT_SEC", "30")))
MAX_OUTPUT_CHARS = max(1000, int(os.getenv("KRATOS_MAX_OUTPUT_CHARS", "8000")))
GRAPH_DEFAULT_BUDGET = max(200, int(os.getenv("KRATOS_GRAPH_DEFAULT_BUDGET", "800")))
SLICE_MAX_LINES = max(20, int(os.getenv("KRATOS_SLICE_MAX_LINES", "200")))
FREE_MAX_TOKENS = max(500, int(os.getenv("KRATOS_FREE_MAX_TOKENS", "6000")))
FREE_MAX_FILES = max(1, int(os.getenv("KRATOS_FREE_MAX_FILES", "3")))
CACHE_TTL_SEC = max(0, int(os.getenv("KRATOS_CACHE_TTL_SEC", "3600")))

_extra_ignores = {
    item.strip() for item in os.getenv("KRATOS_EXTRA_IGNORE_DIRS", "").split(",") if item.strip()
}
DEFAULT_IGNORE_DIRS = frozenset(_BASE_IGNORE_DIRS | _extra_ignores)


def resolve_repo_root(repo_path: str | None = None) -> Path:
    """Resolve repository root dynamically from repo_path or current working directory."""
    start = Path(repo_path).expanduser().resolve() if repo_path else Path.cwd().resolve()
    if start.is_file():
        start = start.parent

    if not start.exists():
        return Path.cwd().resolve()

    # Try git toplevel first for exact repo boundary
    try:
        proc = subprocess.run(
            ["git", "-C", str(start), "rev-parse", "--show-toplevel"],
            capture_output=True,
            text=True,
            timeout=2,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            return Path(proc.stdout.strip()).resolve()
    except (OSError, subprocess.SubprocessError):
        pass

    # Fallback: walk up looking for .git or graphify-out
    for candidate in (start, *start.parents):
        if (candidate / ".git").exists() or (candidate / "graphify-out").exists():
            return candidate
    return start

"""Pemuatan konfigurasi: config.yaml + config.local.yaml (opsional) + variabel lingkungan."""

from __future__ import annotations

import copy
import os
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parent.parent
_CACHE: dict[str, dict] = {}


def _merge(base: dict, override: dict | None) -> dict:
    out = copy.deepcopy(base)
    for key, val in (override or {}).items():
        if isinstance(val, dict) and isinstance(out.get(key), dict):
            out[key] = _merge(out[key], val)
        else:
            out[key] = val
    return out


def _load_dotenv(path: Path) -> None:
    """Baca berkas .env sederhana (KEY=nilai) tanpa menimpa variabel yang sudah ada."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key, val = key.strip(), val.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = val


def load_config(path: str | os.PathLike | None = None) -> dict[str, Any]:
    """Baca config.yaml (atau $SIAUGM_CONFIG), merge config.local.yaml, lalu terapkan env."""
    _load_dotenv(ROOT / ".env")
    p = Path(path or os.environ.get("SIAUGM_CONFIG") or ROOT / "config.yaml").resolve()
    key = str(p)
    if key in _CACHE:
        return _CACHE[key]
    cfg = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    local = p.with_name(f"{p.stem}.local{p.suffix}")
    if local.exists():
        cfg = _merge(cfg, yaml.safe_load(local.read_text(encoding="utf-8")) or {})

    paths = cfg.setdefault("paths", {})
    for k, v in list(paths.items()):
        pp = Path(v)
        paths[k] = str(pp if pp.is_absolute() else (ROOT / pp))

    llm = cfg.setdefault("models", {}).setdefault("llm", {})
    if os.environ.get("GEMINI_MODEL"):
        llm["model"] = os.environ["GEMINI_MODEL"]
    if os.environ.get("GEMINI_FALLBACK_MODELS") is not None:
        llm["fallback_models"] = [m.strip() for m in os.environ["GEMINI_FALLBACK_MODELS"].split(",") if m.strip()]
    llm["api_key"] = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or ""
    cadangan = cfg["models"].get("llm_cadangan")
    if cadangan:
        if os.environ.get("QWEN_MODEL"):
            cadangan["model"] = os.environ["QWEN_MODEL"]
        cadangan["api_key"] = os.environ.get(str(cadangan.get("api_key_env") or "HELIPOD_AI_KEY")) or ""

    server = cfg.setdefault("server", {})
    if os.environ.get("PORT"):
        server["port"] = int(os.environ["PORT"])
    _CACHE[key] = cfg
    return cfg


def resolve_device(spec: str | None) -> str:
    if spec and spec != "auto":
        return spec
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


def chunk_params(cfg: dict) -> dict[str, int]:
    c = cfg.get("chunking") or {}
    return {
        "chunk_words": int(c.get("chunk_words", 180)),
        "overlap_words": int(c.get("overlap_words", 40)),
        "min_words": int(c.get("min_words", 20)),
    }

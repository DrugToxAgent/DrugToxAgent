"""Disk-backed JSON cache for live external tool responses."""

from __future__ import annotations

from hashlib import sha256
import json
import os
from pathlib import Path
import tempfile
import time
from typing import Any, Sequence

DEFAULT_CACHE_TTL_SECONDS = 7 * 24 * 3600.0


def _resolve_cache_root(cache_dir: str | Path | None = None) -> Path | None:
    raw = str(cache_dir or os.getenv("DRUGTOX_TOOL_CACHE_DIR", "")).strip()
    if not raw:
        return None
    return Path(raw)


def _cache_entry_path(root: Path, namespace: str, key_parts: Sequence[str]) -> Path:
    joined = "\x1f".join(str(part) for part in key_parts)
    digest = sha256(f"{namespace}\x1f{joined}".encode("utf-8")).hexdigest()
    safe_ns = "".join(ch for ch in namespace if ch.isalnum() or ch in ("-", "_")) or "default"
    return root / safe_ns / f"{digest}.json"


def read_tool_cache(
    namespace: str,
    key_parts: Sequence[str],
    *,
    cache_dir: str | Path | None = None,
    ttl_seconds: float = DEFAULT_CACHE_TTL_SECONDS,
) -> dict[str, Any] | None:
    """Return a cached JSON dict if present and within TTL, else None."""
    root = _resolve_cache_root(cache_dir)
    if root is None:
        return None
    path = _cache_entry_path(root, namespace, key_parts)
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        return None
    if not isinstance(raw, dict):
        return None
    saved_at = raw.get("saved_at")
    payload = raw.get("payload")
    if not isinstance(saved_at, (int, float)) or not isinstance(payload, dict):
        return None
    if ttl_seconds is not None and (time.time() - float(saved_at)) >= float(ttl_seconds):
        return None
    return payload


def write_tool_cache(
    namespace: str,
    key_parts: Sequence[str],
    payload: dict[str, Any],
    *,
    cache_dir: str | Path | None = None,
) -> None:
    """Atomically persist a JSON dict to the tool cache directory if enabled."""
    root = _resolve_cache_root(cache_dir)
    if root is None or not isinstance(payload, dict):
        return
    path = _cache_entry_path(root, namespace, key_parts)
    envelope = {"saved_at": time.time(), "payload": payload}
    temp_name: str | None = None
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, temp_name = tempfile.mkstemp(prefix=".cache-", suffix=".tmp", dir=str(path.parent))
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(envelope, handle, ensure_ascii=False, allow_nan=False)
        os.replace(temp_name, path)
    except (OSError, ValueError, TypeError):
        if temp_name and os.path.exists(temp_name):
            try:
                os.unlink(temp_name)
            except OSError:
                pass

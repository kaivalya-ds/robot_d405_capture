"""One-phase aliases for provider parameter keys that carried application vocabulary (R12, CS-08).

Provider runtimes now read neutral keys. A stored task or a caller that still sends the old key keeps working: `param` prefers the neutral key
and falls back to the old one. The aliases and the file name `LEGACY_LOG_NAME` are deleted when stored tasks are converted (MIG-4.13).
"""
from __future__ import annotations

from typing import Any, Mapping

LEGACY_KEYS = {
    "container_roi": "bin_roi",
    "container_box_corners_base_m": "bin_box_corners_base_m",
    "run_timing": "bin_picking_timing",
}
"""Neutral key -> the key older callers send."""
LEGACY_LOG_NAME = "bin_picking_timing.jsonl"
"""The timing log file name before the rename; readers of old runs look for it."""


def param(params: Mapping[str, Any] | None, key: str, default: Any = None) -> Any:
    """`params[key]`; when absent, the value under the old name of `key`; else `default`."""
    if not isinstance(params, Mapping):
        return default
    if key in params:
        return params[key]
    old = LEGACY_KEYS.get(key)
    return params[old] if old is not None and old in params else default


def has_param(params: Mapping[str, Any] | None, key: str) -> bool:
    """True when `key` or its old name is present."""
    return isinstance(params, Mapping) and (key in params or LEGACY_KEYS.get(key) in params)

"""Stage timing log of the PPF + ICP provider (JSON lines under the data root's `vision/runs/<run>/`)."""
from __future__ import annotations

from imp_vision.runtime.legacy_param_keys import has_param, param as _param

import json
import time
from pathlib import Path
from typing import Any, Dict

from imp_vision.common.estimator_helpers import _json_safe, _runtime_log, resolve_data_output_path
from imp_vision.paths import DATA_ROOT


class _TimingLog:
    def __init__(
        self,
        *,
        enabled: bool,
        path: Path | None,
        run_id: str,
        request_id: str,
    ) -> None:
        self.enabled = bool(enabled and path is not None)
        self.path = path
        self.run_id = run_id
        self.request_id = request_id
        self.started_perf = time.perf_counter()
        self.started_ns = time.time_ns()
        self.rows: list[dict[str, Any]] = []

    @staticmethod
    def _enabled_from_params(params: Dict[str, Any]) -> bool:
        for key in ("timing_log_enabled", "enable_timing_log", "run_timing"):
            if has_param(params, key):
                return bool(_param(params, key))
        timing_cfg = params.get("timing")
        if isinstance(timing_cfg, dict):
            return bool(timing_cfg.get("enabled", False))
        return False

    @staticmethod
    def _run_id_from_request(request_id: str) -> str:
        if "-vision-" in request_id:
            return request_id.split("-vision-", 1)[0]
        return request_id or "unknown-run"

    @classmethod
    def from_params(
        cls,
        params: Dict[str, Any],
        request_id: str | None,
    ) -> "_TimingLog":
        clean_request_id = str(request_id or "").strip()
        run_id = str(params.get("timing_run_id") or "").strip()
        if not run_id:
            run_id = cls._run_id_from_request(clean_request_id)
        raw_path = params.get("timing_log_path")
        if raw_path:
            path = resolve_data_output_path(raw_path)
        else:
            path = DATA_ROOT / "vision" / "runs" / run_id / "run_timing.jsonl"
        return cls(
            enabled=cls._enabled_from_params(params),
            path=path,
            run_id=run_id,
            request_id=clean_request_id,
        )

    def span(self, stage: str, started_perf: float, **fields: Any) -> None:
        if not self.enabled:
            return
        ended_perf = time.perf_counter()
        row = {
            "type": "stage",
            "run_id": self.run_id,
            "request_id": self.request_id,
            "stage": str(stage),
            "duration_s": float(max(0.0, ended_perf - started_perf)),
            "elapsed_s": float(max(0.0, ended_perf - self.started_perf)),
            "timestamp_ns": time.time_ns(),
        }
        row.update(fields)
        self.rows.append(row)
        self._append(row)

    def summary(self, **fields: Any) -> None:
        if not self.enabled:
            return
        total_s = float(max(0.0, time.perf_counter() - self.started_perf))
        stage_totals = {
            str(row.get("stage")): float(row.get("duration_s", 0.0))
            for row in self.rows
            if row.get("type") == "stage"
        }
        row = {
            "type": "summary",
            "run_id": self.run_id,
            "request_id": self.request_id,
            "total_s": total_s,
            "started_ns": self.started_ns,
            "timestamp_ns": time.time_ns(),
            "stage_totals_s": stage_totals,
        }
        row.update(fields)
        self._append(row)

    def _append(self, row: Dict[str, Any]) -> None:
        if not self.enabled or self.path is None:
            return
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(_json_safe(row), separators=(",", ":")) + "\n")
        except Exception as exc:
            _runtime_log(self.request_id, f"timing_log_write_failed path={self.path} error={exc}")
            self.enabled = False

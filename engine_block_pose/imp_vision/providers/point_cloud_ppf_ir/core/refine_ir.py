"""r0 -- the frozen refinement baseline: IR-stereo photometric alignment.

FROZEN. This is what every other refiner is measured against.

Its 0.0255 mm 1-sigma is REPEATABILITY, not accuracy. It says the same frame
re-refined lands in the same place; it says nothing about whether that place is
where the part physically is. Until eval/multi_feature reports a physical CAD
feature error, that number must not be called accuracy anywhere.

Narrow basin by design: full resolution converges to 0.04 mm but only from
within ~2 mm laterally and 1-2 deg, because the projector pattern is
quasi-periodic and the cost has a local minimum every pattern period. That is
precisely why r1 exists.
"""

import time

import numpy as np

from . import config as cfg
from .types import PoseMeasurement
from . import refine_ir_solver as solver

NAME = "r0"
OBJECTIVE = "normalized"


def refine(frame, cad, T_init, iterations=None, levels=None):
    t0 = time.perf_counter()
    if not frame.has_ir():
        return PoseMeasurement.unsupported(
            np.asarray(T_init, float).copy(), frame, NAME,
            "frame carries no IR pair", (time.perf_counter() - t0) * 1e3)

    pose, stats = solver.solve(frame, cad, T_init, OBJECTIVE, iterations, levels)
    ms = (time.perf_counter() - t0) * 1e3
    if "reason" in stats or not stats:
        return PoseMeasurement.unsupported(
            pose, frame, NAME, stats.get("reason", "refiner never entered the loop"),
            ms)
    return PoseMeasurement.stamp(
        pose, frame, NAME, converged=bool(stats.get("converged", False)),
        supported=True, residual=float(stats.get("rms", np.nan)),
        pixels=int(stats.get("pixels", 0)),
        iterations=int(stats.get("iterations", 0)),
        step_mm=float(stats.get("step_mm", np.nan)),
        step_deg=float(stats.get("step_deg", np.nan)), ms=ms)


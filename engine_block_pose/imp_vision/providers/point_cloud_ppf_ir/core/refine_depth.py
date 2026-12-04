"""r1 -- organized-depth CAD alignment. Projective association, no KD-tree.

WHAT THIS IS FOR. Not final accuracy. Its job is to take a rough pose from a
global detector and make it good enough that the precision refiner converges.
Judge it by its BASIN, not its RMSE: if r1 reliably recovers from 20 mm and
15 deg, then the global detector only has to be that good, and m2 gets
dramatically easier. That number is the specification for every acquisition
method in the lab.

THE COST ARGUMENT. Classical ICP spends its time asking "which scene point is
nearest this model point?" On an organized frame that question is already
answered: the correspondence for a rendered CAD pixel is the measured depth at
THAT pixel. Cost collapses to one raycast plus array arithmetic -- no tree
build, no queries, no re-build when the pose moves.

THE MATHS. A pixel's ray is X = Z r_hat. Move the object by twist xi (left,
camera frame): a surface point P with normal n goes to P + v + w x P, and the
ray's new intersection satisfies n.(Z' r_hat - P - dP) = 0, so

    dZ/dxi = [n ; P x n] / (n . r_hat)

The point-to-plane residual at that pixel is

    r = n . (P_scene - P_cad) = (n . r_hat) (Z_meas - Z_cad)

and therefore

    dr/dxi = -[n ; P x n]

The (n . r_hat) cancels exactly. That is worth noticing: the Jacobian carries no
grazing-angle singularity even though the residual does, so the facing cut below
is about whether the MEASUREMENT is trustworthy there, not about numerics.

WHAT IT CANNOT SEE. With projective association, P_scene and P_cad lie on the
same ray, so on a locally planar surface the residual is blind to motion within
that plane. r1 is therefore weakly constrained laterally on flat parts, and no
weighting of the depth term fixes that -- the information is not in the depth
term. It is in the silhouette, which is r3's edge term. Kept out of r1 on
purpose: if r3 beats r1 laterally, the tournament should be able to say that the
edge term is why.
"""

import time

import numpy as np

from . import config as cfg
from . import imaging
from . import geometry
from .types import PoseMeasurement

NAME = "r1"


def _pyramid(frame, levels):
    depth = [frame.depth]
    intr = [frame.depth_intr]
    for k in range(1, levels):
        depth.append(imaging.halve_depth(depth[-1]))
        intr.append(imaging.scale_intrinsics(frame.depth_intr, 0.5 ** k))
    return depth, intr


def _level(cad, pose, depth, intr, iterations, trust0, stride, stats):
    trust = trust0
    for _ in range(iterations):
        box = cad.window(pose, intr, pad=4)
        y0, y1, x0, x1 = box
        Z, N, P, hit = cad.raycast(pose, box, intr, stride)
        rhat = cad._pixel_rays(box, intr, stride)
        ndr = np.einsum("ijk,ijk->ij", N, rhat)

        meas = depth[y0:y1:stride, x0:x1:stride]
        if meas.shape != Z.shape:
            meas = meas[:Z.shape[0], :Z.shape[1]]
            Z = Z[:meas.shape[0], :meas.shape[1]]
            N = N[:meas.shape[0], :meas.shape[1]]
            P = P[:meas.shape[0], :meas.shape[1]]
            hit = hit[:meas.shape[0], :meas.shape[1]]
            ndr = ndr[:meas.shape[0], :meas.shape[1]]

        with np.errstate(invalid="ignore"):
            dz = meas - Z
            good = hit & np.isfinite(meas) & (np.abs(ndr) > cfg.R1_MIN_FACING) \
                & (np.abs(dz) < trust)
        n_good = int(good.sum())
        if n_good < cfg.R1_MIN_PIXELS:
            stats["reason"] = f"only {n_good} associated pixels at trust " \
                              f"{trust * 1e3:.1f} mm"
            break

        r = (ndr * dz)[good]
        J = -np.concatenate([N[good], np.cross(P[good], N[good])], -1)

        s = max(cfg.R1_HUBER_K * 1.4826 * np.median(np.abs(r - np.median(r))),
                1e-5)
        w = np.minimum(1.0, s / np.maximum(np.abs(r), 1e-12))

        H = J.T @ (w[:, None] * J)
        g = J.T @ (w * r)
        H += np.eye(6) * (cfg.R1_DAMPING * np.trace(H) / 6 + 1e-15)
        try:
            step = np.linalg.solve(H, -g)
        except np.linalg.LinAlgError:
            stats["reason"] = "singular normal equations"
            break

        step[:3] = np.clip(step[:3], -cfg.R1_MAX_STEP_M, cfg.R1_MAX_STEP_M)
        rot = np.linalg.norm(step[3:])
        cap = np.radians(cfg.R1_MAX_STEP_DEG)
        if rot > cap:
            step[3:] *= cap / rot
        pose = geometry.exp_se3(step) @ pose

        stats.update(pixels=n_good,
                     rms=float(np.sqrt(np.mean(r ** 2))),
                     step_mm=float(np.linalg.norm(step[:3]) * 1e3),
                     step_deg=float(np.degrees(np.linalg.norm(step[3:]))),
                     trust_mm=float(trust * 1e3))
        stats["iterations"] = stats.get("iterations", 0) + 1

        # Narrow the association band as the fit tightens. Wide early so a 20 mm
        # start still finds its surface; narrow late so the last iterations are
        # not dragged by background that happens to fall inside the silhouette.
        trust = max(cfg.R1_TRUST_END_M, trust * cfg.R1_TRUST_DECAY)
        if stats["step_mm"] < cfg.R1_CONVERGED_MM:
            stats["converged"] = True
            break
    return pose


def solve(frame, cad, T_init, iterations=None, levels=None, stride=None):
    iterations = cfg.R1_ITERATIONS if iterations is None else iterations
    levels = cfg.R1_LEVELS if levels is None else levels
    stride = cfg.R1_PIXEL_STRIDE if stride is None else stride

    depth, intr = _pyramid(frame, levels)
    pose = np.asarray(T_init, float).copy()
    stats = {}
    for k in range(levels - 1, -1, -1):
        # A coarse level's pixel covers 2^k fine ones, so the same trust band is
        # a wider real association there; and the stride is spent already.
        stats.pop("reason", None)
        stats.pop("converged", None)
        pose = _level(cad, pose, depth[k], intr[k], iterations,
                      cfg.R1_TRUST_START_M, 1 if k > 0 else stride, stats)
    return pose, stats


def refine(frame, cad, T_init, iterations=None, levels=None, stride=None):
    t0 = time.perf_counter()
    pose, stats = solve(frame, cad, T_init, iterations, levels, stride)
    ms = (time.perf_counter() - t0) * 1e3
    if "reason" in stats or not stats:
        return PoseMeasurement.unsupported(
            pose, frame, NAME,
            stats.get("reason", "refiner never entered the loop"), ms)
    return PoseMeasurement.stamp(
        pose, frame, NAME, converged=bool(stats.get("converged", False)),
        supported=True, residual=float(stats.get("rms", np.nan)),
        pixels=int(stats.get("pixels", 0)),
        iterations=int(stats.get("iterations", 0)),
        step_mm=float(stats.get("step_mm", np.nan)),
        step_deg=float(stats.get("step_deg", np.nan)), ms=ms)


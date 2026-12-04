"""m0 -- the frozen baseline: custom NumPy PPF voting.

FROZEN. Every other acquisition method is measured against this, so tuning it
invalidates every recorded comparison. Two differences from pose/estimator.py,
both interface rather than algorithm:

  * it consumes the organized depth image directly instead of re-projecting a
    cloud back into one, so the scene it votes on is the sensor's own raster;
  * it RETURNS A RANKED LIST and does not decide. Acceptance belongs to the
    shared verifier in common/render.py -- a method that marks its own paper
    cannot be compared with one that does not.

There is deliberately no track(). Tracking is ESKF-predict -> shared refine ->
ESKF-correct; the old estimator.track() lives on only in git history.

Measured on the recorded bench frames: ~3.1 s cold, of which ppf.vote is the
bulk. That number is the reason this lab exists.
"""

import time

import numpy as np
import open3d as o3d

from . import ppf
from . import config as cfg
from . import render
from .types import CoarsePose, CompiledModel

reg = o3d.pipelines.registration
NAME = "m0"


def compile(cad):
    """Hash every ordered model pair. The slow offline half; cached on disk."""
    t0 = time.perf_counter()
    table = ppf.build(cad)
    size = (table.index.nbytes + table.alpha.nbytes + table.keys.nbytes
            + table.offsets.nbytes + table.points.nbytes + table.normals.nbytes)
    from .cad import stl_key
    return CompiledModel(method=NAME, cad_hash=stl_key(),
                         payload=table, compile_ms=(time.perf_counter() - t0) * 1e3,
                         size_bytes=int(size),
                         note=f"{len(table.points)} model pts, "
                              f"{len(table.index)} pairs, "
                              f"step {table.step * 1e3:.1f} mm")


def _scene_cloud(frame):
    pts = frame.points()
    keep = (pts[:, 2] > cfg.MIN_DEPTH) & (pts[:, 2] < cfg.MAX_DEPTH)
    cloud = o3d.geometry.PointCloud()
    cloud.points = o3d.utility.Vector3dVector(np.ascontiguousarray(pts[keep]))
    return cloud


def detect(frame, compiled, cad, top_k=None):
    """Ranked coarse poses from one frame. No refinement, no acceptance."""
    t0 = time.perf_counter()
    top_k = cfg.M0_RETURN_POSES if top_k is None else top_k
    table = compiled.payload
    scene = _scene_cloud(frame)
    if len(scene.points) < 100:
        return []

    step = table.step * cfg.M0_SCENE_STEP_SCALE
    pts, nrm = ppf.sample_organized(scene, step, frame.depth, frame.depth_intr)
    keep = np.linalg.norm(nrm, axis=1) > 0.5
    pts, nrm = pts[keep], nrm[keep]
    if len(pts) < 20:
        return []

    coarse = o3d.geometry.PointCloud()
    coarse.points = o3d.utility.Vector3dVector(pts)
    coarse.normals = o3d.utility.Vector3dVector(nrm)

    refs = ppf.select_references(pts, cfg.M0_MAX_REFS, step * 2.0)
    poses, votes = ppf.vote(table, pts, nrm, refs)
    clusters, _, _ = ppf.cluster(poses, votes, cad.diameter)
    if not clusters:
        return []

    # Voting ranks the candidates; verification picks between them, because
    # planar clutter votes well. Full verification costs ~330 ms a candidate, so
    # screen them all cheaply and only pay for the survivors.
    model_coarse = cad.cloud(cfg.M0_SEARCH_SCALE)
    screened = []
    for pose in clusters[:cfg.M0_TOP_CLUSTERS]:
        seed = reg.registration_icp(
            model_coarse, coarse, table.step, pose,
            reg.TransformationEstimationPointToPlane(),
            reg.ICPConvergenceCriteria(max_iteration=15))
        conf, _, _ = render.verify(cad, seed.transformation, frame)
        screened.append((conf, seed.transformation))
    screened.sort(key=lambda r: -r[0])

    out = []
    for _, pose in screened[:cfg.M0_VERIFY_CLUSTERS]:
        fine = reg.registration_icp(
            cad.cloud(cfg.M0_VERIFY_VOXEL), coarse,
            cfg.M0_SEARCH_SCALE * 1.5, pose,
            reg.TransformationEstimationPointToPlane(),
            reg.ICPConvergenceCriteria(max_iteration=cfg.M0_VERIFY_ITERATIONS))
        conf, cover, bound = render.verify(cad, fine.transformation, frame)
        out.append(CoarsePose(T=np.asarray(fine.transformation).copy(),
                              score=float(fine.fitness), confidence=conf,
                              cover=cover, boundary=bound, method=NAME))
    out.sort(key=lambda c: -c.confidence)
    ms = (time.perf_counter() - t0) * 1e3
    for c in out:
        c.ms = ms
    return out[:top_k]


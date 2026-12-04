"""Part-sized depth regions and the depth-fit gate of point_cloud(ppf+ir), ported unchanged from the earlier runtime (the regions now in imp_vision.algorithms.depth_regions)."""
from __future__ import annotations

import time
from typing import Any

import numpy as np

from .core import config as cfg


# Moved to imp_vision.algorithms.depth_regions (WP-CAPTEST K2) so the Vision kit's depth_regions method runs the same code; the name stays for this runtime.
from imp_vision.algorithms.depth_regions import segment_regions as _segment_regions  # noqa: E402




_FIT_MESH_CACHE: dict[str, Any] = {}


def _depth_fit(pose: np.ndarray, raw_depth: np.ndarray, depth_intr: dict[str, Any], inlier_m: float,
               see_through_m: float) -> dict[str, float]:
    """How well a pose explains the RAW depth: render the CAD into the depth image and compare.

    ``fit``: share of the model's visible pixels whose measured depth is within ``inlier_m``.
    ``see_through``: share where the camera measured clearly BEHIND the model surface,
    i.e. saw through where the part is claimed to be -- impossible for a correct pose.
    Uses the unmasked depth, so a pose floating over the bin floor cannot hide its
    see-through pixels behind the depth band or the ROI. The PPF verify score alone
    did not separate these: on a side-lying engine block a floating fins-only fit scored
    0.49 and the true pose 0.47 (2026-10-31).
    """
    import open3d as o3d

    key = str(cfg.CAD_STL)
    scene = _FIT_MESH_CACHE.get(key)
    if scene is None:
        mesh = o3d.io.read_triangle_mesh(key)
        scene = (np.asarray(mesh.vertices, dtype=np.float32), np.asarray(mesh.triangles, dtype=np.uint32))
        _FIT_MESH_CACHE.clear()
        _FIT_MESH_CACHE[key] = scene
    vertices = scene[0] @ np.asarray(pose[:3, :3], dtype=np.float32).T + np.asarray(pose[:3, 3], dtype=np.float32)
    rays = o3d.t.geometry.RaycastingScene()
    rays.add_triangles(o3d.core.Tensor(vertices), o3d.core.Tensor(scene[1]))
    K = o3d.core.Tensor([[depth_intr["fx"], 0.0, depth_intr["ppx"]], [0.0, depth_intr["fy"], depth_intr["ppy"]],
                         [0.0, 0.0, 1.0]], o3d.core.float64)
    h, w = raw_depth.shape
    pinhole = o3d.t.geometry.RaycastingScene.create_rays_pinhole(K, o3d.core.Tensor(np.eye(4)), w, h)
    model_z = rays.cast_rays(pinhole)["t_hit"].numpy() * pinhole.numpy()[..., 5]
    seen = np.isfinite(model_z) & np.isfinite(raw_depth) & (raw_depth > 0)
    count = int(seen.sum())
    if count == 0:
        return {"fit": 0.0, "see_through": 1.0, "fit_pixels": 0}
    diff = raw_depth[seen] - model_z[seen]
    return {"fit": float((np.abs(diff) < inlier_m).mean()), "see_through": float((diff > see_through_m).mean()),
            "fit_pixels": count}

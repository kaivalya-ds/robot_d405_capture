"""Generic bin removal for point_cloud(ppf+ir): delete large planar patches from the depth image before the pose search.

The bin (floor, walls, a table, a box) is not described anywhere. Planes are fitted to the depth cloud one after another (RANSAC),
and a connected planar patch is removed only when it is larger than the part can be: its longest 3D extent is more than
``extent_factor`` times the longest side of the part's own CAD. A flat face of the part itself is smaller than that and stays, so
the same rule holds for any object and any bin, wherever the bin is. Nothing here is specific to a station.

    tolerance_m      plane thickness: the depth noise scale, not a bin property
    extent_factor    removable patch size, in multiples of the part's longest side
    max_planes       planes fitted at most
    min_patch_px     smaller patches are never removed (and never fitted)
"""

from __future__ import annotations

from typing import Any

import numpy as np

DEFAULTS = {"bin_plane_tolerance_m": 0.006, "bin_patch_extent_factor": 1.5, "bin_max_planes": 8, "bin_min_patch_px": 1500}


def remove_bin(depth_m: np.ndarray, intrinsics: dict[str, Any], part_longest_side_m: float, *, max_depth_m: float,
               tolerance_m: float = DEFAULTS["bin_plane_tolerance_m"], extent_factor: float = DEFAULTS["bin_patch_extent_factor"],
               max_planes: int = DEFAULTS["bin_max_planes"], min_patch_px: int = DEFAULTS["bin_min_patch_px"]
               ) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]]]:
    """(depth with the bin and everything beyond ``max_depth_m`` set to NaN, boolean mask of the removed bin pixels, per-plane log)."""
    import open3d as o3d
    from scipy.ndimage import binary_closing, label

    o3d.utility.random.seed(0)
    rng = np.random.default_rng(0)
    depth = np.asarray(depth_m, dtype=np.float64).copy()
    depth[~(np.isfinite(depth) & (depth > 0.0) & (depth <= max_depth_m))] = np.nan
    fx, fy, cx, cy = float(intrinsics["fx"]), float(intrinsics["fy"]), float(intrinsics["ppx"]), float(intrinsics["ppy"])
    rows, cols = np.indices(depth.shape)
    cloud = np.stack([(cols - cx) / fx * depth, (rows - cy) / fy * depth, depth], -1).reshape(-1, 3)
    limit = float(extent_factor) * float(part_longest_side_m)
    removed = np.zeros(depth.shape, bool)
    tested = np.zeros(depth.shape, bool)
    log: list[dict[str, Any]] = []
    for index in range(int(max_planes)):
        available = np.isfinite(depth) & ~removed & ~tested
        candidates = np.flatnonzero(available.ravel())
        if len(candidates) < min_patch_px:
            break
        sample = rng.choice(candidates, min(30000, len(candidates)), replace=False)
        picked = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(cloud[sample]))
        plane, inliers = picked.segment_plane(tolerance_m, 3, 300)
        if len(inliers) < 0.02 * len(sample):
            break
        normal = np.asarray(plane[:3])
        distance = np.abs(np.nan_to_num(cloud @ normal + plane[3], nan=9.0)).reshape(depth.shape)
        near = np.isfinite(depth) & ~removed & (distance < tolerance_m)
        near = binary_closing(near, iterations=2) & np.isfinite(depth) & ~removed
        labels, count = label(near)
        big = np.zeros(depth.shape, bool)
        kept = 0
        for patch in range(1, count + 1):
            mask = labels == patch
            if int(mask.sum()) < min_patch_px:
                continue
            points = cloud[mask.ravel()]
            centred = points - points.mean(0)
            _, _, axes = np.linalg.svd(centred[::max(1, len(centred) // 4000)], full_matrices=False)
            projected = centred @ axes.T
            if float((projected.max(0) - projected.min(0)).max()) > limit:
                big |= mask
            else:
                kept += 1
        log.append({"plane": index, "removed_px": int(big.sum()), "small_patches_kept": kept})
        removed |= big
        tested |= near
    depth[removed] = np.nan
    return depth, removed, log

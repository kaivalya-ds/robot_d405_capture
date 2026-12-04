"""Part-sized regions of a depth image (pure computation, no I/O and no clock; TREE.md 3.5).

Moved unchanged from `providers/point_cloud_ppf_ir/filters.py` (WP-CAPTEST K2), where point_cloud(ppf+ir) still calls it, so the Vision kit's
`depth_regions` method of `vision.segment_parts` and that estimator run the same code. Only the elapsed-time entry of the returned info left with the
move (an algorithm reads no clock); its one caller does not read the info. Its plane loop is `remove_support_planes` (the same statements, called
by `segment_regions` and by the Vision kit's `depth_cloud` plane-removal step).
"""
from __future__ import annotations

from typing import Any

import numpy as np


def segment_regions(depth: np.ndarray, depth_intr: dict[str, Any], diameter_m: float,
                     params: dict[str, Any], extent_m: "np.ndarray | None" = None) -> tuple[list[np.ndarray], dict[str, Any]]:
    """Part-sized regions of the depth image, for running PPF on each one alone.

    PPF time grows with the scene's point count, and in a full frame most points are the table, the bin
    floor and walls and other clutter (full 848x480 frame: 13.5 s, 2.8 s of it just picking references).
    Remove up to ``plane_max_count`` dominant planes (RANSAC), cut the rest at depth jumps, and keep the
    connected regions whose size could hold one or a few parts. Each region is then detected on its own
    with a small reference budget, while refinement and verification still read the full depth.
    """
    from scipy import ndimage

    info: dict[str, Any] = {"planes": []}
    sides = np.sort(np.asarray(extent_m if extent_m is not None else [diameter_m] * 3, dtype=float))
    min_side_m, min_face_m2 = float(sides[0]), float(sides[0] * sides[1])
    valid = np.isfinite(depth) & (depth > 0)
    vv, uu = np.nonzero(valid)
    z = depth[vv, uu]
    pts = np.column_stack(((uu - depth_intr["ppx"]) * z / depth_intr["fx"], (vv - depth_intr["ppy"]) * z / depth_intr["fy"], z))
    keep = remove_support_planes(pts, params, info)
    remaining = np.zeros_like(valid)
    remaining[vv[keep], uu[keep]] = True
    filled = np.where(remaining, depth, np.nan)
    # Cut at depth jumps so touching-but-separate surfaces (a part on a step, a wall behind) split apart.
    jump = float(params.get("region_depth_jump_m", 0.05))    # 10-25 mm split one block at its fins and spigot (lying on its side: spigot cut off, true pose never proposed)
    edge = np.zeros_like(remaining)
    for axis in (0, 1):
        dz = np.abs(np.diff(filled, axis=axis))
        cut = np.nan_to_num(dz, nan=0.0) > jump
        if axis == 0:
            edge[:-1] |= cut; edge[1:] |= cut
        else:
            edge[:, :-1] |= cut; edge[:, 1:] |= cut
    labels, count = ndimage.label(remaining & ~edge)
    min_px = int(params.get("region_min_pixels", 300))
    lo, hi = float(params.get("region_min_extent_ratio", 0.25)), float(params.get("region_max_extent_ratio", 2.5))
    split_ratio = float(params.get("region_split_extent_ratio", 1.3))
    erode = int(params.get("region_split_erode_px", 0))
    regions, rejected, split = [], 0, 0
    if count:
        sizes = ndimage.sum_labels(np.ones_like(labels), labels, index=np.arange(1, count + 1))
        work = [(labels == label, True) for label in np.nonzero(sizes >= min_px)[0] + 1]
        while work:
            mask, may_split = work.pop()
            if mask.sum() < min_px:
                continue
            ys, xs = np.nonzero(mask)
            zz = depth[ys, xs]
            p3 = np.column_stack(((xs - depth_intr["ppx"]) * zz / depth_intr["fx"], (ys - depth_intr["ppy"]) * zz / depth_intr["fy"], zz))
            spans = np.sort(np.percentile(p3, 98, axis=0) - np.percentile(p3, 2, axis=0))
            extent = float(np.linalg.norm(spans))
            if may_split and erode > 0 and extent > split_ratio * diameter_m:
                # Bigger than one part: a part joined to a thin structure at its own height (a bin rim) or
                # to a neighbour by a narrow neck, with no depth jump to cut at. Thin strips and necks do not
                # survive an erosion; each surviving core takes back the pixels within reach of it. Only
                # oversized regions: eroding every region broke single parts at their fins (15/15 -> 12/15).
                # Off by default: on the recorded engine-block frames it found nothing more and cost ~0.4 s.
                cores, n_cores = ndimage.label(ndimage.binary_erosion(mask, iterations=erode))
                if n_cores > 1:
                    dist, (iy, ix) = ndimage.distance_transform_edt(cores == 0, return_indices=True)
                    owner = np.where(mask & (dist <= erode + 1), cores[iy, ix], 0)
                    work.extend((owner == k, False) for k in range(1, n_cores + 1))
                    split += 1
                    continue
            if not (lo * diameter_m <= extent <= hi * diameter_m):
                rejected += 1
                continue
            # Thin strips (cables, rims, edges) and specks cannot hold a part: the region's second span must be a
            # fair share of the part's smallest side, and its pixel count a share of that side's image area.
            if spans[1] < float(params.get("region_min_width_ratio", 0.35)) * min_side_m:
                rejected += 1
                continue
            z_med = float(np.median(zz))
            min_face_px = min_face_m2 * depth_intr["fx"] * depth_intr["fy"] / max(z_med, 1e-3) ** 2
            if mask.sum() < float(params.get("region_min_face_share", 0.2)) * min_face_px:
                rejected += 1
                continue
            grown = ndimage.binary_dilation(mask, iterations=int(params.get("region_dilation_px", 4))) & remaining
            regions.append((-int(mask.sum()), grown))
    regions.sort(key=lambda item: item[0])                      # largest first: most likely a whole part
    boxes = []
    for _, mask in regions:
        ys, xs = np.nonzero(mask)
        boxes.append([int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1])
    info.update(regions=len(regions), region_boxes_px=boxes, rejected_regions=rejected, split_regions=split, components=int(count))
    return [mask for _, mask in regions], info


def remove_support_planes(pts: np.ndarray, params: dict[str, Any], info: dict[str, Any] | None = None) -> np.ndarray:
    """Which of the points `pts` (camera frame, metres, [N, 3]) are kept after removing up to ``plane_max_count`` dominant support planes (RANSAC):
    a boolean [N]. A plane is removed only when it holds ``plane_min_share`` of the points and has at most ``plane_max_behind_share`` of the other
    points behind it (a layer of coplanar part tops is kept). `info["planes"]` gets one entry per removed plane, `info["kept_planes"]` counts the kept."""
    import open3d as o3d

    info = {"planes": []} if info is None else info
    info.setdefault("planes", [])
    keep = np.ones(len(pts), dtype=bool)
    plane_dist = float(params.get("plane_distance_m", 0.006))
    min_share = float(params.get("plane_min_share", 0.10))
    o3d.utility.random.seed(0)
    for _ in range(int(params.get("plane_max_count", 3))):
        idx = np.nonzero(keep)[0]
        if len(idx) < 2000:
            break
        cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(pts[idx])).voxel_down_sample(0.005)
        if len(cloud.points) < 500:
            break
        (a, b, c, d), _ = cloud.segment_plane(plane_dist, 3, 300)
        signed = pts[idx] @ np.array([a, b, c]) + d
        on_plane = np.abs(signed) < plane_dist
        if on_plane.sum() < min_share * len(pts):
            break
        # A support surface (table, bin floor) has nothing behind it; a plane through the coplanar tops of
        # parts lying the same way has the floor behind it and must not be removed. The camera is at the
        # origin, so "behind" is the side opposite the camera's (sign of d).
        off = ~on_plane
        behind = (np.sign(signed[off]) != np.sign(d)) & (np.abs(signed[off]) > plane_dist)
        if off.any() and behind.mean() > float(params.get("plane_max_behind_share", 0.05)):
            info.setdefault("kept_planes", 0)
            info["kept_planes"] += 1
            break
        keep[idx[on_plane]] = False
        info["planes"].append({"normal": [float(a), float(b), float(c)], "offset": float(d), "points": int(on_plane.sum())})
    return keep

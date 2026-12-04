"""Point-cloud filters (pure computation, no I/O and no clock; TREE.md 3.5).

Moved unchanged from `providers/ppf_icp_pose_6d/runtime.py` (WP-CAPTEST K2), where ppf_icp_pose_6d still calls them under their old names, so the
Vision kit's `depth_cloud` method of `vision.make_point_cloud` and that estimator run the same code.
"""
from __future__ import annotations

from typing import Any

import numpy as np


def cap_points(points: np.ndarray, max_points: int) -> np.ndarray:
    pts = np.asarray(points, dtype=np.float32)
    if max_points > 0 and len(pts) > max_points:
        idx = np.random.default_rng(0).choice(len(pts), int(max_points), replace=False)
        pts = pts[np.sort(idx)]
    return np.ascontiguousarray(pts, dtype=np.float32)


def depth_band(
    points: np.ndarray,
    *,
    z_band_mad_k: float,
    z_band_min_half_width_m: float,
    z_band_max_half_width_m: float,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Drop points whose Z is far from the median Z (object slab).

    Background points that bleed in via mask edges (bin floor, neighbours)
    typically sit several centimetres behind the object's median depth and
    appear as a tail in the Z histogram. We clamp to a robust band derived
    from the median absolute deviation.
    """
    info: dict[str, Any] = {"applied": False}
    if len(points) < 8 or z_band_mad_k <= 0.0:
        return points, info
    z = np.asarray(points[:, 2], dtype=np.float64)
    median_z = float(np.median(z))
    mad = float(np.median(np.abs(z - median_z)))
    half_width = max(
        float(z_band_min_half_width_m),
        min(float(z_band_max_half_width_m), float(z_band_mad_k) * mad * 1.4826),
    )
    keep = np.abs(z - median_z) <= half_width
    info.update(
        {
            "applied": True,
            "median_z_m": median_z,
            "mad_m": mad,
            "half_width_m": half_width,
            "input_count": int(len(points)),
            "kept_count": int(np.count_nonzero(keep)),
            "removed_count": int(len(points) - np.count_nonzero(keep)),
        }
    )
    return np.ascontiguousarray(points[keep], dtype=np.float32), info


def statistical_outliers(
    points: np.ndarray,
    *,
    k_neighbors: int,
    std_ratio: float,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Remove points whose mean kNN distance exceeds (mean + std_ratio * std).

    Catches isolated specks and thin bridges to background that survive
    the depth band filter.
    """
    info: dict[str, Any] = {"applied": False}
    n = len(points)
    if n < max(8, k_neighbors + 1) or k_neighbors <= 0 or std_ratio <= 0.0:
        return points, info
    pts = np.asarray(points[:, :3], dtype=np.float32)
    try:
        from scipy.spatial import cKDTree

        tree = cKDTree(pts)
        dists, _ = tree.query(pts, k=k_neighbors + 1)
        # Skip self-distance at column 0.
        mean_neighbor_dist = dists[:, 1:].mean(axis=1)
    except Exception:
        # Fallback: brute force for small clouds. Skip filter if cloud big.
        if n > 4000:
            return points, info
        diffs = pts[:, None, :] - pts[None, :, :]
        dist_sq = np.sum(diffs * diffs, axis=2)
        np.fill_diagonal(dist_sq, np.inf)
        sorted_d = np.sort(np.sqrt(dist_sq), axis=1)[:, :k_neighbors]
        mean_neighbor_dist = sorted_d.mean(axis=1)
    global_mean = float(mean_neighbor_dist.mean())
    global_std = float(mean_neighbor_dist.std())
    threshold = global_mean + float(std_ratio) * global_std
    keep = mean_neighbor_dist <= threshold
    info.update(
        {
            "applied": True,
            "k_neighbors": int(k_neighbors),
            "std_ratio": float(std_ratio),
            "mean_neighbor_distance_m": global_mean,
            "std_neighbor_distance_m": global_std,
            "threshold_m": float(threshold),
            "input_count": int(n),
            "kept_count": int(np.count_nonzero(keep)),
            "removed_count": int(n - np.count_nonzero(keep)),
        }
    )
    return np.ascontiguousarray(pts[keep], dtype=np.float32), info


def largest_cluster(
    points: np.ndarray,
    *,
    cluster_distance_m: float,
    min_cluster_ratio: float,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Keep the largest 3D-connected cluster.

    Removes background blobs that survived depth-band filtering but are not
    connected to the object in 3D (e.g. a neighbouring object at similar Z).
    """
    info: dict[str, Any] = {"applied": False}
    n = len(points)
    if n < 16 or cluster_distance_m <= 0.0:
        return points, info
    pts = np.asarray(points[:, :3], dtype=np.float32)
    try:
        from scipy.spatial import cKDTree

        tree = cKDTree(pts)
        neighbors = tree.query_ball_tree(tree, r=float(cluster_distance_m))
    except Exception:
        return points, info
    visited = np.zeros(n, dtype=bool)
    clusters: list[list[int]] = []
    for seed in range(n):
        if visited[seed]:
            continue
        stack = [seed]
        visited[seed] = True
        members: list[int] = []
        while stack:
            current = stack.pop()
            members.append(current)
            for nb in neighbors[current]:
                if not visited[nb]:
                    visited[nb] = True
                    stack.append(nb)
        clusters.append(members)
    if not clusters:
        return points, info
    clusters.sort(key=len, reverse=True)
    largest = clusters[0]
    keep_mask = np.zeros(n, dtype=bool)
    keep_mask[largest] = True
    keep_total = int(keep_mask.sum())
    if keep_total < max(16, int(min_cluster_ratio * n)):
        # Largest cluster too small -> filter would be aggressive; skip.
        info.update({"applied": False, "skip_reason": "largest_cluster_too_small"})
        return points, info
    info.update(
        {
            "applied": True,
            "cluster_distance_m": float(cluster_distance_m),
            "cluster_count": int(len(clusters)),
            "input_count": int(n),
            "kept_count": keep_total,
            "removed_count": int(n - keep_total),
            "largest_cluster_ratio": float(keep_total) / float(n),
        }
    )
    return np.ascontiguousarray(pts[keep_mask], dtype=np.float32), info

"""Pure region-of-interest filter for detections (no I/O, no clock): a bbox must lie inside a polygon in image coordinates."""
from __future__ import annotations

from typing import Any


def point_in_polygon_uv(px: float, py: float, polygon: list[list[float]]) -> bool:
    """Ray-cast point-in-polygon for 2D region of interest. The polygon is a list of (u, v) corners."""
    if not polygon or len(polygon) < 3:
        return True
    inside = False
    n = len(polygon)
    x = float(px)
    y = float(py)
    j = n - 1
    for i in range(n):
        xi, yi = float(polygon[i][0]), float(polygon[i][1])
        xj, yj = float(polygon[j][0]), float(polygon[j][1])
        if ((yi > y) != (yj > y)) and (x < (xj - xi) * (y - yi) / ((yj - yi) or 1e-12) + xi):
            inside = not inside
        j = i
    return inside


def detection_inside_polygon(
    det: dict[str, Any],
    polygon_uv: list[list[float]] | None,
) -> bool:
    """Reject detections whose centroid OR bbox corners fall outside the region-of-interest polygon.

    Centroid alone is not enough — e.g. a tall object partially on the region's edge could
    have centroid inside but a corner outside. Requiring all 4 bbox
    corners + centroid inside gives a conservative check.
    """
    if not polygon_uv:
        return True
    bbox = det.get("bbox_xywh") or []
    try:
        x = float(bbox[0]); y = float(bbox[1]); w = float(bbox[2]); h = float(bbox[3])
    except (TypeError, ValueError, IndexError):
        return True
    cx = x + w / 2.0
    cy = y + h / 2.0
    if not point_in_polygon_uv(cx, cy, polygon_uv):
        return False
    corners = [(x, y), (x + w, y), (x + w, y + h), (x, y + h)]
    for (px, py) in corners:
        if not point_in_polygon_uv(px, py, polygon_uv):
            return False
    return True

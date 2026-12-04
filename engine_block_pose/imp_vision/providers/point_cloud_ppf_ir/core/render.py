"""CAD -> image. Everything that turns a pose into something pixel-shaped.

Two consumers with different needs:

  runtime   render at the pose under test, in the real camera's intrinsics, to
            compare against a real frame. Used by r1, r3 and by verify().
  offline   render from a viewpoint on a sphere, in a synthetic camera, to
            build m2's template bank.

They share one raycaster so a template and a residual can never disagree about
what the CAD looks like.
"""

import numpy as np

from . import config as cfg
from . import imaging


def tolerance(z):
    """Depth agreement band. Sensor noise scales as z^2; about 3 sigma."""
    return np.maximum(cfg.FREESPACE_TOL_K * z * z, cfg.FREESPACE_TOL_MIN)


def maps(cad, pose, intr, pad=12, stride=1):
    """Depth, normal, surface point, hit mask and the box they live in.

    Everything downstream works in this cropped box, not the full frame. A
    hypothesis covers a few hundred pixels of a 1280x720 image, and scanning the
    whole frame for each of 40 candidates was most of the old scoring cost.
    """
    box = cad.window(pose, intr, pad)
    Z, N, P, hit = cad.raycast(pose, box, intr, stride)
    return Z, N, P, hit, box


def silhouette_edges(hit):
    """Boundary pixels of the rendered mask: the CAD's outline."""
    out = np.zeros_like(hit)
    for ax, sh in ((0, 1), (0, -1), (1, 1), (1, -1)):
        out |= hit & ~np.roll(hit, sh, ax)
    return out


def render_edges(Z, hit, rel=None):
    """Silhouette plus internal depth steps, in the rendered crop."""
    rel = cfg.DEPTH_EDGE_REL if rel is None else rel
    z = np.where(hit, Z, 0.0)
    d = np.zeros_like(z)
    for ax, sh in ((0, 1), (0, -1), (1, 1), (1, -1)):
        a = np.roll(z, sh, ax)
        m = np.roll(hit, sh, ax)
        d = np.maximum(d, np.where(hit & m, np.abs(z - a), 0.0))
    return silhouette_edges(hit) | (hit & (d > rel * np.maximum(z, 1e-6)))


# --- the shared verifier ---------------------------------------------------
# Every acquisition method is scored by THIS, never by its own confidence. A
# tournament where each entrant marks its own paper measures nothing.

def verify(cad, pose, frame, ring=None):
    """(confidence, cover, boundary) from a single raycast.

    cover      of the CAD surface the sensor COULD have seen, how much it did
    boundary   of the CAD's outline, how much sits on a depth discontinuity

    Measured over 480 candidates spanning full and half-clipped views:
    cover alone is AUC 0.409 -- it INVERTS under clipping, because it divides by
    model points that were never in frame. boundary alone is 0.982. The product
    cover x boundary^2 is 1.000, and squaring boundary widens the true/impostor
    gap from 0.123 to 0.159.
    """
    from scipy import ndimage

    ring = cfg.BOUNDARY_RING if ring is None else ring
    intr = frame.depth_intr
    Z, _, _, drawn, box = maps(cad, pose, intr, pad=ring + 1)
    y0, y1, x0, x1 = box
    if y1 - y0 < 5 or x1 - x0 < 5 or drawn.sum() < 50:
        return 0.0, 0.0, 0.0

    meas = frame.depth[y0:y1, x0:x1]
    seen = np.isfinite(meas)
    with np.errstate(invalid="ignore"):
        tol = tolerance(np.where(drawn, Z, 1.0))
        avail = drawn & seen
        n_avail = int(avail.sum())
        hits = int((avail & (np.abs(meas - Z) <= tol)).sum())
    cover = hits / n_avail if n_avail else 0.0

    grown = ndimage.binary_dilation(drawn, iterations=ring)
    band = grown & ~drawn
    if band.sum() < 20:
        return 0.0, cover, 0.0
    _, (iy, ix) = ndimage.distance_transform_edt(~drawn, return_indices=True)
    edge_z = Z[iy[band], ix[band]]
    mb = meas[band]
    sb = np.isfinite(mb)
    with np.errstate(invalid="ignore"):
        behind = int((sb & (mb > edge_z + tolerance(edge_z))).sum())
    nodata = int((~sb).sum())
    total = int(band.sum())
    bound = (behind + nodata) / total if total else 0.0
    return cover * bound * bound, cover, bound


# --- offline view rendering (m2) ------------------------------------------

def icosphere_directions(subdivisions):
    """Near-uniform directions on the sphere. 12 / 42 / 162 / 642 at 0..3.

    Uniform matters: a lat/lon grid piles views at the poles, so the template
    bank would be dense where the part is least likely to be and sparse where
    it is most likely to be.
    """
    import open3d as o3d
    mesh = o3d.geometry.TriangleMesh.create_sphere(radius=1.0, resolution=4)
    mesh = o3d.geometry.TriangleMesh.create_icosahedron(radius=1.0)
    for _ in range(subdivisions):
        mesh = mesh.subdivide_loop(1)
    v = np.asarray(mesh.vertices)
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def look_at(direction, distance, up=(0.0, 0.0, 1.0)):
    """Pose putting the CAD centred at `distance` along the camera +Z axis,
    viewed from `direction` in the model frame."""
    d = np.asarray(direction, float)
    d = d / max(np.linalg.norm(d), 1e-12)
    z = -d                                        # camera looks along its +Z
    up = np.asarray(up, float)
    if abs(float(z @ up)) > 0.95:
        up = np.array([0.0, 1.0, 0.0])
    x = np.cross(up, z)
    x /= max(np.linalg.norm(x), 1e-12)
    y = np.cross(z, x)
    R_cam_model = np.stack([x, y, z], axis=0)     # rows: model axes in camera
    T = np.eye(4)
    T[:3, :3] = R_cam_model
    T[:3, 3] = np.array([0.0, 0.0, distance])
    return T


def synthetic_intrinsics(width, height, fov_scale, real_intr):
    """A camera with the real one's angular scale at a chosen raster size."""
    s = width / real_intr["width"]
    return {"width": width, "height": height,
            "fx": real_intr["fx"] * s * fov_scale,
            "fy": real_intr["fy"] * s * fov_scale,
            "ppx": (width - 1) * 0.5, "ppy": (height - 1) * 0.5}


def render_template(cad, T, intr):
    """One offline view: depth, normal-bin and edge-bin maps plus the mask.

    Quantised rather than continuous because the runtime match is a table
    lookup over bins. Storing floats here and quantising at match time would
    move work from the offline half to the online half, which is exactly
    backwards for this deployment.
    """
    box = (0, intr["height"], 0, intr["width"])
    Z, N, _, hit = cad.raycast(T, box, intr)
    nb = imaging.normal_bins(np.where(hit[..., None], N, np.nan))
    edges = render_edges(Z, hit)
    _, ang = imaging.gradient_orientation(np.where(hit, Z, 0.0))
    eb = np.where(edges, imaging.quantise(ang, cfg.M2_EDGE_BINS), -1).astype(np.int16)
    return {"depth": Z, "hit": hit, "normal_bin": nb, "edge_bin": eb,
            "edges": edges}


def feature_points(path=None):
    """CAD-frame points of the physical features the task has to hit.

    The acceptance metric is the worst error over THESE, not the object-origin
    error. A 0.3 mm origin error with a 0.4 deg rotation error is a 1.4 mm miss
    200 mm away, and the robot feels the second number.
    """
    import json
    from pathlib import Path

    p = Path(path) if path else cfg.FEATURES_JSON
    if not p.exists():
        return [], np.zeros((0, 3)), np.zeros((0, 3))
    with open(p) as fh:
        data = json.load(fh)
    holes = data.get("holes", [])
    names = [h["name"] for h in holes]
    pts = np.array([h["p"] for h in holes], float).reshape(-1, 3)
    axes = np.array([h.get("axis", [0.0, 0.0, 1.0]) for h in holes],
                    float).reshape(-1, 3)
    return names, pts, axes


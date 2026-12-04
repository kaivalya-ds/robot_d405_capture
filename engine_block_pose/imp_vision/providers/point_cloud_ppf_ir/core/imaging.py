"""Organized-image primitives. Everything here works on (H, W) arrays.

The lab's frame primitive is the DEPTH IMAGE, not a point cloud, because every
method in the architecture is pixel-indexed: r1 associates by pixel, m2 matches
normal and edge maps, and the stereo refiner warps rows. A cloud throws away
the neighbourhood that all three depend on and forces a KD-tree to rebuild it.

NaN is the only invalid marker. Do not use 0.0 -- 0.0 is a legal depth in a
subtraction and silently becomes a 450 mm error.
"""

import numpy as np

from . import config as cfg

_EPS = 1e-12


def scale_intrinsics(intr, s):
    """Intrinsics of the same camera at scale s, using the pixel-centre
    convention (a pixel spans [i, i+1), its centre is i+0.5)."""
    return {"fx": intr["fx"] * s, "fy": intr["fy"] * s,
            "ppx": (intr["ppx"] + 0.5) * s - 0.5,
            "ppy": (intr["ppy"] + 0.5) * s - 0.5,
            "width": int(round(intr["width"] * s)),
            "height": int(round(intr["height"] * s))}


def deproject(depth, intr):
    """(H, W) metres -> (H, W, 3) camera-frame points. NaN carries through."""
    h, w = depth.shape
    v, u = np.mgrid[0:h, 0:w]
    x = (u - intr["ppx"]) / intr["fx"] * depth
    y = (v - intr["ppy"]) / intr["fy"] * depth
    return np.stack([x, y, depth], axis=-1)


def project(xyz, intr):
    """(..., 3) -> (u, v, z, ok). ok is False behind the camera."""
    z = xyz[..., 2]
    ok = z > 1e-6
    zs = np.where(ok, z, 1.0)
    u = xyz[..., 0] / zs * intr["fx"] + intr["ppx"]
    v = xyz[..., 1] / zs * intr["fy"] + intr["ppy"]
    return u, v, z, ok


def organize(points, intr):
    """(N, 3) cloud -> (H, W) nearest-surface depth image.

    Only for reading data recorded as a cloud. A live capture must take the
    depth image directly; this round trip loses every point that shares a pixel
    with a nearer one, and cannot invent the ones the cloud already dropped.
    """
    u, v, z, ok = project(points, intr)
    h, w = intr["height"], intr["width"]
    ui, vi = np.round(u).astype(np.int64), np.round(v).astype(np.int64)
    good = ok & (ui >= 0) & (ui < w) & (vi >= 0) & (vi < h)
    buf = np.full(h * w, np.inf)
    np.minimum.at(buf, vi[good] * w + ui[good], z[good])
    buf[~np.isfinite(buf)] = np.nan
    return buf.reshape(h, w)


def _box(a, r):
    """Box sum over a (2r+1) window, edge-replicated. Separable cumsum."""
    k = 2 * r + 1
    c = np.cumsum(np.pad(a, ((r + 1, r), (0, 0)), mode="edge"), 0)
    a = c[k:] - c[:-k]
    c = np.cumsum(np.pad(a, ((0, 0), (r + 1, r)), mode="edge"), 1)
    return c[:, k:] - c[:, :-k]


def _smallest_eigvec_sym3(a00, a01, a02, a11, a12, a22):
    """Eigenvector of the smallest eigenvalue of a symmetric 3x3, per pixel.

    Smith's trigonometric form for the eigenvalue, then the null space of
    B = A - lambda I from B's ADJUGATE: for a simple eigenvalue every nonzero
    column of adj(B) spans that null space, and adj of a symmetric matrix is
    symmetric, so the three candidate row-cross-products collapse into six
    distinct entries. Picking the column with the largest diagonal picks the
    numerically strongest one.

    Measured on 1280x720: np.linalg.eigh over the 921600 matrices is 1.9 s, the
    three-cross-product form was 358 ms, this is 42 ms. Same answer to 1e-15.
    """
    q = (a00 + a11 + a22) / 3.0
    b00, b11, b22 = a00 - q, a11 - q, a22 - q
    p2 = b00 * b00 + b11 * b11 + b22 * b22 \
        + 2.0 * (a01 * a01 + a02 * a02 + a12 * a12)
    p = np.sqrt(np.maximum(p2 / 6.0, _EPS))
    ip = 1.0 / p
    c00, c01, c02 = b00 * ip, a01 * ip, a02 * ip
    c11, c12, c22 = b11 * ip, a12 * ip, b22 * ip
    det = (c00 * (c11 * c22 - c12 * c12)
           - c01 * (c01 * c22 - c12 * c02)
           + c02 * (c01 * c12 - c11 * c02))
    phi = np.arccos(np.clip(det * 0.5, -1.0, 1.0)) / 3.0
    lo = q + 2.0 * p * np.cos(phi + 2.0 * np.pi / 3.0)

    b00, b11, b22 = a00 - lo, a11 - lo, a22 - lo
    d0 = b11 * b22 - a12 * a12
    d1 = b00 * b22 - a02 * a02
    d2 = b00 * b11 - a01 * a01
    o01 = a02 * a12 - a01 * b22
    o02 = a01 * a12 - a02 * b11
    o12 = a01 * a02 - b00 * a12

    pick = np.argmax(np.stack([np.abs(d0), np.abs(d1), np.abs(d2)], 0), axis=0)
    nx = np.where(pick == 0, d0, np.where(pick == 1, o01, o02))
    ny = np.where(pick == 0, o01, np.where(pick == 1, d1, o12))
    nz = np.where(pick == 0, o02, np.where(pick == 1, o12, d2))
    n = np.stack([nx, ny, nz], -1)
    return n / np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), _EPS)


def organized_normals(xyz, radius_px=None, max_step_m=None, roi=None):
    """(H, W, 3) points -> (H, W, 3) unit normals facing the camera.

    PCA over a pixel window, not a tangent cross product: the cross product uses
    two samples and inherits their noise directly, while the window's covariance
    averages its members. Both cost one pass; only one is 1/sqrt(N).

    THE WINDOW HAS TO BE BIG. Cost is O(1) in the window (box filters are
    cumsum differences), so a small one is pure loss -- and a normal is only as
    determined as the ratio of the patch's in-plane extent to the sensor's
    depth noise. Measured against a 140k-point plane fit (0.77 mm rms) on a
    recorded frame:

        radius   support    median     p90     p99     cost
          2 px    1.5 mm     4.22    8.20   12.26   246 ms
          4 px    3.0 mm     6.71   12.78   20.13   250 ms
          8 px    6.0 mm     4.44    7.99   11.10   246 ms
         16 px   11.9 mm     2.27    3.88    5.67   246 ms
         24 px   17.8 mm     1.33    2.42    3.05   251 ms
         32 px   23.8 mm     0.94    1.68    1.94   266 ms

    16 px is the default because the part carries features at ~10 mm and a
    24 mm support smooths them into their neighbours. A method that only wants
    coarse orientation -- m2's normal bins are 45 deg wide -- should ask for a
    bigger one explicitly.

    The window is masked to points within `max_step_m` of the local mean depth.
    At a silhouette an unmasked window straddles a 100 mm step and returns a
    normal describing the step, not either surface.

    Coordinates are centred before accumulating so the covariance is a
    difference of small numbers rather than of ~0.25; that is what makes float32
    safe here, and float32 is what makes it 120 ms instead of 250.
    """
    r = cfg.NORMAL_WINDOW_PX if radius_px is None else radius_px
    step = cfg.NORMAL_MAX_STEP_M if max_step_m is None else max_step_m
    if roi is not None:
        y0, y1, x0, x1 = roi
        pad = r + 1
        sub = xyz[max(0, y0 - pad):y1 + pad, max(0, x0 - pad):x1 + pad]
        out = np.full(xyz.shape, np.nan)
        got = organized_normals(sub, r, step)
        oy, ox = max(0, y0 - pad), max(0, x0 - pad)
        out[oy:oy + got.shape[0], ox:ox + got.shape[1]] = got
        return out

    z = xyz[..., 2]
    valid = np.isfinite(z)
    if not valid.any():
        return np.full(xyz.shape, np.nan)
    zc = np.where(valid, z, 0.0).astype(np.float32)

    # Far members are rejected as a band around the box mean rather than a true
    # per-window mask, which would cost a gather. The mean is inside the band
    # whenever the window is mostly one surface, which is the case that matters.
    cnt0 = _box(valid.astype(np.float32), r)
    mean_z = _box(zc, r) / np.maximum(cnt0, 1.0)
    near = valid & (np.abs(zc - mean_z) < step)

    origin = np.array([np.nanmedian(xyz[..., i][valid]) for i in range(3)],
                      np.float32)
    p = np.where(near[..., None], xyz - origin, 0.0).astype(np.float32)
    n = _box(near.astype(np.float32), r)
    inv_n = (1.0 / np.maximum(n, 1.0)).astype(np.float32)
    m = [_box(p[..., i], r) * inv_n for i in range(3)]

    c = {}
    for i in range(3):
        for j in range(i, 3):
            c[(i, j)] = _box(p[..., i] * p[..., j], r) * inv_n - m[i] * m[j]

    nrm = _smallest_eigvec_sym3(c[(0, 0)], c[(0, 1)], c[(0, 2)],
                                c[(1, 1)], c[(1, 2)], c[(2, 2)]).astype(np.float64)
    flip = np.einsum("ijk,ijk->ij", nrm, xyz) > 0.0
    nrm[flip] *= -1.0
    nrm[n < 6] = np.nan
    nrm[~valid] = np.nan
    return nrm


def depth_edges(depth, rel=None):
    """Pixels on a depth discontinuity, including the valid/invalid boundary.

    Relative to local depth because the sensor's own noise scales with z: a
    fixed 4 mm threshold is 3 sigma at 250 mm and inside the noise at 700 mm.
    """
    rel = cfg.DEPTH_EDGE_REL if rel is None else rel
    valid = np.isfinite(depth)
    z = np.where(valid, depth, 0.0)
    d = np.zeros_like(z)
    for dy, dx in ((0, 1), (1, 0)):
        a = np.roll(z, dy, 0) if dy else np.roll(z, dx, 1)
        m = np.roll(valid, dy, 0) if dy else np.roll(valid, dx, 1)
        gap = np.abs(z - a)
        d = np.maximum(d, np.where(valid & m, gap, 0.0))
        a = np.roll(z, -dy, 0) if dy else np.roll(z, -dx, 1)
        m = np.roll(valid, -dy, 0) if dy else np.roll(valid, -dx, 1)
        gap = np.abs(z - a)
        d = np.maximum(d, np.where(valid & m, gap, 0.0))
    edge = valid & (d > rel * np.maximum(z, 1e-6))
    # A silhouette against no-data is an edge too, and often the only one.
    grown = np.zeros_like(valid)
    for ax, sh in ((0, 1), (0, -1), (1, 1), (1, -1)):
        grown |= ~np.roll(valid, sh, ax)
    return edge | (valid & grown)


def gradient_orientation(a):
    """(H, W) -> (magnitude, angle in [0, pi)). Sobel, undirected."""
    gx = np.zeros_like(a, float)
    gy = np.zeros_like(a, float)
    gx[:, 1:-1] = a[:, 2:] - a[:, :-2]
    gy[1:-1, :] = a[2:, :] - a[:-2, :]
    return np.hypot(gx, gy), np.mod(np.arctan2(gy, gx), np.pi)


def quantise(angle, bins):
    """Angle in [0, pi) -> bin index, wrapping the last bin onto the first."""
    return np.mod(np.floor(angle / (np.pi / bins)).astype(np.int8), bins)


def normal_bins(normals, bins=None):
    """Quantised normal direction: azimuth of the in-plane component.

    Azimuth alone, not the full sphere, because the elevation is nearly fixed by
    the fact that a visible surface faces the camera -- spending bins on it
    wastes most of the table. Grazing normals get bin -1: their azimuth is
    determined by noise.
    """
    bins = cfg.M2_NORMAL_BINS if bins is None else bins
    ok = np.isfinite(normals[..., 0])
    az = np.mod(np.arctan2(np.where(ok, normals[..., 1], 0.0),
                           np.where(ok, normals[..., 0], 0.0)), 2.0 * np.pi)
    q = np.floor(az / (2.0 * np.pi / bins)).astype(np.int16)
    tilt = np.hypot(normals[..., 0], normals[..., 1])
    return np.where(ok & (tilt > 0.20), np.mod(q, bins), -1).astype(np.int16)


def halve(img):
    """2x2 mean, NaN-aware. Halves the pattern frequency for a coarse level."""
    h, w = img.shape[0] // 2 * 2, img.shape[1] // 2 * 2
    a = img[:h, :w].astype(np.float64)
    ok = np.isfinite(a)
    a = np.where(ok, a, 0.0)
    s = a[0::2, 0::2] + a[1::2, 0::2] + a[0::2, 1::2] + a[1::2, 1::2]
    n = (ok[0::2, 0::2].astype(np.int8) + ok[1::2, 0::2] +
         ok[0::2, 1::2] + ok[1::2, 1::2])
    out = np.where(n > 0, s / np.maximum(n, 1), np.nan)
    return out


def halve_depth(img):
    """2x2 NEAREST-surface reduction, not a mean.

    Averaging across a silhouette invents a surface halfway between the part and
    the background. min() keeps the nearer real one, which is also what the
    sensor would have reported.
    """
    h, w = img.shape[0] // 2 * 2, img.shape[1] // 2 * 2
    a = img[:h, :w]
    stack = np.stack([a[0::2, 0::2], a[1::2, 0::2], a[0::2, 1::2], a[1::2, 1::2]])
    with np.errstate(invalid="ignore"):
        out = np.nanmin(np.where(np.isfinite(stack), stack, np.inf), axis=0)
    out[~np.isfinite(out)] = np.nan
    return out


def normalize(img, r=None, eps=None):
    """Local mean/contrast normalisation. r0's photometric transform.

    The two imagers differ in gain and vignetting, so a raw intensity difference
    is not zero even at the true pose.
    """
    r = cfg.R0_NORM_RADIUS if r is None else r
    eps = cfg.R0_NORM_EPS if eps is None else eps
    a = img.astype(np.float64)
    k = (2 * r + 1) ** 2
    m = _box(a, r) / k
    v = _box(a * a, r) / k - m * m
    return (a - m) / np.sqrt(np.maximum(v, 1.0) + eps ** 2)


def census(img, r=None, eps=None):
    """Soft census: signed, saturating comparisons against the ring neighbours.

    Binary census is not differentiable, and the refiners are Gauss-Newton. A
    tanh-like saturation keeps census's ordinal robustness while leaving a
    usable gradient, and it stacks the ring into channels so the residual is a
    vector per pixel rather than a Hamming distance.
    """
    r = cfg.R2_CENSUS_RADIUS if r is None else r
    eps = cfg.R2_CENSUS_EPS if eps is None else eps
    a = img.astype(np.float64)
    out = []
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            if dy == 0 and dx == 0:
                continue
            n = np.roll(np.roll(a, dy, 0), dx, 1)
            out.append(np.tanh((a - n) / eps))
    return np.stack(out, -1)


def sample_bilinear(img, x, y):
    """Bilinear value, x-gradient and in-bounds mask. img may be (H, W, C)."""
    h, w = img.shape[:2]
    ok = (x >= 0) & (x <= w - 2) & (y >= 0) & (y <= h - 2) & np.isfinite(x) \
        & np.isfinite(y)
    xi = np.clip(np.floor(np.where(ok, x, 0.0)).astype(np.int64), 0, w - 2)
    yi = np.clip(np.floor(np.where(ok, y, 0.0)).astype(np.int64), 0, h - 2)
    fx, fy = x - xi, y - yi
    if img.ndim == 3:
        fx, fy = fx[..., None], fy[..., None]
    a = img[yi, xi] * (1 - fx) + img[yi, xi + 1] * fx
    b = img[yi + 1, xi] * (1 - fx) + img[yi + 1, xi + 1] * fx
    val = a * (1 - fy) + b * fy
    dx = ((img[yi, xi + 1] - img[yi, xi]) * (1 - fy)
          + (img[yi + 1, xi + 1] - img[yi + 1, xi]) * fy)
    m = ok[..., None] if img.ndim == 3 else ok
    return np.where(m, val, 0.0), np.where(m, dx, 0.0), ok


def distance_to_edge(edge_mask):
    """Euclidean distance in pixels to the nearest True. For the edge residual."""
    from scipy import ndimage
    if not edge_mask.any():
        return np.full(edge_mask.shape, 1e6)
    return ndimage.distance_transform_edt(~edge_mask)


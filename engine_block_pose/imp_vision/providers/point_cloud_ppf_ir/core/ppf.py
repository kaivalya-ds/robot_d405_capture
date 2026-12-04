"""Point-pair features (Drost et al., CVPR 2010). FROZEN PORT of pose/ppf.py.

Do not tune this file. It is the baseline every other acquisition method is
measured against, so a change here silently invalidates every recorded
comparison. Only the config prefix (PPF_ -> M0_) and the scene interface
(organized depth instead of a re-projected cloud) differ from the original.

Global 6-DOF pose from a CAD model, no segmentation and no assumption about
what the part is resting on. Each scene point pair votes for a (model point,
rotation) cell; on-part pairs pile into one cell while clutter spreads, so the
cost does not blow up with background the way 3-point RANSAC does.

Offline: hash every ordered model pair by its quantised feature
    F = (|d|, angle(n_r,d), angle(n_i,d), angle(n_r,n_i))
Online: for each scene reference point, vote over all other scene points, take
the accumulator peak, then cluster and refine.
"""

import hashlib
import time

import numpy as np
import open3d as o3d

from . import config as cfg

_EPS = 1e-12


def local_frames(normals):
    """Rotations taking each normal onto +x. Drost's T_{p->g}, rotation part."""
    n = normals / np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), _EPS)
    # axis = n x e_x, |axis| = sin(theta), n . e_x = cos(theta)
    v = np.stack([np.zeros(len(n)), n[:, 2], -n[:, 1]], axis=1)
    s2 = np.einsum("ij,ij->i", v, v)
    c = n[:, 0]

    K = np.zeros((len(n), 3, 3))
    K[:, 0, 1], K[:, 0, 2] = -v[:, 2], v[:, 1]
    K[:, 1, 0], K[:, 1, 2] = v[:, 2], -v[:, 0]
    K[:, 2, 0], K[:, 2, 1] = -v[:, 1], v[:, 0]

    R = np.broadcast_to(np.eye(3), (len(n), 3, 3)).copy()
    good = s2 > _EPS
    if good.any():
        factor = ((1.0 - c[good]) / s2[good])[:, None, None]
        R[good] += K[good] + factor * (K[good] @ K[good])
    # n already on +/- x: identity, or a 180 deg flip about z.
    flip = ~good & (c < 0.0)
    if flip.any():
        R[flip] = np.diag([-1.0, -1.0, 1.0])
    return R


def _angle(a, b):
    """Angle between row vectors, via atan2 so it stays stable near 0 and pi."""
    cross = np.linalg.norm(np.cross(a, b), axis=-1)
    return np.arctan2(cross, np.einsum("...i,...i->...", a, b))


def _quantise(dist, a1, a2, a3, step, bins):
    span = np.pi / bins
    dq = np.minimum((dist / step).astype(np.int64), cfg.M0_MAX_DIST_BINS - 1)
    q1 = np.minimum((a1 / span).astype(np.int64), bins - 1)
    q2 = np.minimum((a2 / span).astype(np.int64), bins - 1)
    q3 = np.minimum((a3 / span).astype(np.int64), bins - 1)
    return ((dq * bins + q1) * bins + q2) * bins + q3


class PPFModel:
    """Hashed model pairs plus the alpha each pair votes for."""

    def __init__(self, points, normals, step, bins, keys, offsets, index, alpha):
        self.points = points
        self.normals = normals
        self.step = step
        self.bins = bins
        self.keys = keys          # sorted unique feature keys
        self.offsets = offsets    # CSR offsets into index/alpha
        self.index = index        # model reference point of each entry
        self.alpha = alpha        # alpha_m of each entry
        self.frames = local_frames(normals)

    @property
    def n_points(self):
        return len(self.points)


def _pair_features(points, normals, frames, ref_idx, step, bins):
    """Features and alpha from every ref point to every point. Returns flat."""
    pr = points[ref_idx]
    nr = normals[ref_idx]
    d = points[None, :, :] - pr[:, None, :]
    dist = np.linalg.norm(d, axis=2)

    nr_b = np.broadcast_to(nr[:, None, :], d.shape)
    ni_b = np.broadcast_to(normals[None, :, :], d.shape)
    a1 = _angle(nr_b, d)
    a2 = _angle(ni_b, d)
    a3 = _angle(nr_b, ni_b)
    keys = _quantise(dist, a1, a2, a3, step, bins)

    # alpha: rotate the pair into the local frame, measure about +x.
    local = np.einsum("rij,rkj->rki", frames[ref_idx], d)
    alpha = np.arctan2(-local[:, :, 2], local[:, :, 1])
    return keys, alpha, dist


def normal_support(step):
    """Radius for normal estimation, tied to the descriptor's own scale.

    Three of the four descriptor terms are angles between normals, so a normal
    error above one angular bin randomises the hash. Measured on a flat plane:
    a 12 mm radius capped at max_nn=50 gives 5.9 deg median and 15 deg p90
    against a 6 deg bin -- half of every hash landed in the wrong bucket. The
    cap was the real fault: at 2 mm spacing, 50 neighbours fill an 8 mm disc,
    so the radius had no effect at all.

    A fixed radius is also wrong in principle. Normals must be estimated at the
    scale the descriptor describes geometry at, which is the sampling step, and
    the step is CAD-derived -- so this holds for any part.
    """
    return step * cfg.M0_NORMAL_SCALE


def sample(cloud, step, reference_normals=None):
    """Points and normals for PPF. Identical treatment for model and scene.

    Normals are estimated on the dense cloud and then averaged down, so the two
    sides describe the same smoothed surface. Orientation comes from the CAD
    normals when given, otherwise from the camera at the origin.
    """
    dense = o3d.geometry.PointCloud()
    dense.points = cloud.points
    # Orientation reference rides along as the cloud's normals so that thinning
    # keeps it aligned with the points; voxel_down_sample averages them.
    if reference_normals is not None:
        dense.normals = o3d.utility.Vector3dVector(reference_normals)
    # Estimating normals over ~450k raw points at max_nn=800 cost 2.7 s, and
    # most of those points are redundant: normal error falls as 1/sqrt(n) in
    # the support radius, so thinning to a fraction of the step keeps plenty.
    if cfg.M0_SAMPLE_PREVOXEL:
        dense = dense.voxel_down_sample(step * cfg.M0_SAMPLE_PREVOXEL)
    ref = np.asarray(dense.normals).copy() if reference_normals is not None else None

    dense.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(
        radius=normal_support(step), max_nn=cfg.M0_NORMAL_MAX_NN))
    n = np.asarray(dense.normals)
    if ref is not None:
        n[np.einsum("ij,ij->i", n, ref) < 0.0] *= -1.0
        dense.normals = o3d.utility.Vector3dVector(n)
    else:
        dense.orient_normals_towards_camera_location([0.0, 0.0, 0.0])

    down = dense.voxel_down_sample(step)
    points = np.asarray(down.points).copy()
    normals = np.asarray(down.normals).copy()
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), _EPS)
    return points, normals


def sample_organized(cloud, step, depth, intr, reference_normals=None):
    """The same normals as sample(), found through the image instead of a tree.

    sample() estimates a normal at every one of ~450k raw points and then
    averages them down to the ~3.3k the descriptor uses. That is 450k radius
    searches, 2.9 s, and 135x more work than the answer needs. Here the query
    points come first and each one gathers its neighbours from the pixel window
    it projects into -- the depth map is already an organised neighbourhood.

    The 3-D ball mask is what makes it correct rather than merely fast. A bare
    pixel window at the part's silhouette swallows background a hundred mm
    behind it; measured against the tree that way, normals disagreed by 62 deg
    at p90. Masking to the same radius the tree used restores an exact ball.
    """
    down = cloud.voxel_down_sample(step)
    q = np.asarray(down.points)
    if len(q) < 3:
        return q, np.zeros_like(q)

    r = normal_support(step)
    u = q[:, 0] / q[:, 2] * intr["fx"] + intr["ppx"]
    v = q[:, 1] / q[:, 2] * intr["fy"] + intr["ppy"]

    # Window sized for the nearest points, strided so the sample count stays
    # bounded; the ball mask trims whatever the window over-reaches.
    z_near = max(np.percentile(q[:, 2], 2), 1e-3)
    half = int(np.clip(np.ceil(r * intr["fx"] / z_near), 2, 90))
    stride = max(1, int(round(half / 12)))
    off = np.arange(-half, half + 1, stride)
    du, dv = np.meshgrid(off, off)
    du, dv = du.ravel(), dv.ravel()

    ui = np.round(u)[:, None] + du
    vi = np.round(v)[:, None] + dv
    inside = ((ui >= 0) & (ui < intr["width"]) & (vi >= 0) & (vi < intr["height"]))
    ui = np.clip(ui, 0, intr["width"] - 1).astype(np.int32)
    vi = np.clip(vi, 0, intr["height"] - 1).astype(np.int32)

    zc = depth[vi, ui]
    ok = inside & np.isfinite(zc)
    zc = np.where(ok, zc, 0.0)
    px = (ui - intr["ppx"]) / intr["fx"] * zc
    py = (vi - intr["ppy"]) / intr["fy"] * zc
    d = np.stack([px - q[:, 0:1], py - q[:, 1:2], zc - q[:, 2:3]], -1)
    ok &= np.einsum("ijk,ijk->ij", d, d) <= r * r

    cnt = ok.sum(1)
    w = ok.astype(np.float64)
    mean = np.einsum("ij,ijk->ik", w, d) / np.maximum(cnt, 1)[:, None]
    dc = (d - mean[:, None, :]) * w[..., None]
    cov = np.einsum("ijk,ijl->ikl", dc, dc) / np.maximum(cnt - 1, 1)[:, None, None]
    _, vec = np.linalg.eigh(cov)
    n = vec[:, :, 0]

    if reference_normals is not None:
        ref = np.asarray(down.normals) if down.has_normals() else None
        if ref is not None and len(ref) == len(n):
            n[np.einsum("ij,ij->i", n, ref) < 0.0] *= -1.0
    n[np.einsum("ij,ij->i", n, q) > 0.0] *= -1.0
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), _EPS)

    thin = cnt < cfg.M0_ORGANIZED_MIN_NEIGHBOURS
    if thin.any():
        n[thin] = 0.0
    return q, n


def build(cad, step=None):
    """Hash every ordered model pair. Cached: this is the slow offline half."""
    bins = cfg.M0_ANGLE_BINS
    step = step if step is not None else cad.diameter * cfg.M0_TAU
    # Every input to sample() must be in the key. Model and scene normals have
    # to be the same quantity; a stale table silently reintroduces the mismatch
    # that put the two sides 45 deg apart.
    tag = hashlib.sha256(
        f"{len(cad.points)}|{cad.diameter:.6f}|{step:.6f}|{bins}|"
        f"{normal_support(step):.6f}|{cfg.M0_NORMAL_MAX_NN}|"
        f"{cfg.M0_SAMPLE_PREVOXEL}".encode()
    ).hexdigest()[:16]
    path = cfg.CACHE_DIR / f"ppf_{tag}.npz"

    if path.exists():
        d = np.load(path)
        print(f"[ppf] cache hit {path.name}: {len(d['points'])} model points, "
              f"{len(d['index'])} pairs, step {step * 1e3:.1f} mm")
        return PPFModel(d["points"], d["normals"], step, bins,
                        d["keys"], d["offsets"], d["index"], d["alpha"])

    dense = cad.cloud(cfg.M0_VOXEL)
    points, normals = sample(dense, step, np.asarray(dense.normals))
    frames = local_frames(normals)
    n = len(points)
    print(f"[ppf] training on {n} model points at {step * 1e3:.1f} mm "
          f"({n * (n - 1)} pairs)")

    t0 = time.perf_counter()
    all_keys, all_alpha, all_ref = [], [], []
    for lo in range(0, n, 256):
        hi = min(lo + 256, n)
        ref = np.arange(lo, hi)
        keys, alpha, dist = _pair_features(points, normals, frames, ref, step, bins)
        keep = dist > _EPS
        rep = np.broadcast_to(ref[:, None], keys.shape)
        all_keys.append(keys[keep])
        all_alpha.append(alpha[keep])
        all_ref.append(rep[keep])
    keys = np.concatenate(all_keys)
    alpha = np.concatenate(all_alpha)
    ref = np.concatenate(all_ref).astype(np.int32)

    order = np.argsort(keys, kind="stable")
    keys, alpha, ref = keys[order], alpha[order], ref[order]
    unique, starts = np.unique(keys, return_index=True)
    offsets = np.append(starts, len(keys))
    print(f"[ppf] {len(keys)} pairs into {len(unique)} buckets in "
          f"{time.perf_counter() - t0:.1f} s "
          f"(mean {len(keys) / len(unique):.1f}, max {np.diff(offsets).max()})")

    np.savez_compressed(path, points=points, normals=normals, keys=unique,
                        offsets=offsets, index=ref, alpha=alpha)
    print(f"[ppf] wrote {path.name}")
    return PPFModel(points, normals, step, bins, unique, offsets, ref, alpha)


def surface_variation(points, radius):
    """lambda0 / sum(lambda) per point. Flat panels ~0, edges and relief high."""
    cloud = o3d.geometry.PointCloud()
    cloud.points = o3d.utility.Vector3dVector(points)
    tree = o3d.geometry.KDTreeFlann(cloud)
    out = np.zeros(len(points))
    for i, p in enumerate(points):
        k, idx, _ = tree.search_hybrid_vector_3d(p, radius, 40)
        if k < 5:
            continue
        eig = np.linalg.eigvalsh(np.cov(points[list(idx)], rowvar=False))
        total = eig.sum()
        if total > _EPS:
            out[i] = eig[0] / total
    return out


def select_references(points, max_refs, radius):
    """Reference points, biased to structure. A flat panel votes for nothing.

    Falls back to an even stride if the scene has no relief to speak of.
    """
    if len(points) <= max_refs:
        return np.arange(len(points))
    if not cfg.M0_REF_CURVATURE:
        return np.arange(0, len(points), max(1, len(points) // max_refs))
    var = surface_variation(points, radius)
    keep = np.flatnonzero(var >= np.percentile(var, cfg.M0_CURVATURE_PERCENTILE))
    if len(keep) < max_refs:
        keep = np.argsort(-var)[:max_refs]
    stride = max(1, len(keep) // max_refs)
    return keep[::stride][:max_refs]


def _pose_from_vote(scene_point, scene_frame, model, model_idx, alpha):
    """T = T_{s->g}^-1 . R_x(alpha) . T_{m->g}"""
    Rx = np.eye(4)
    ca, sa = np.cos(alpha), np.sin(alpha)
    Rx[1, 1], Rx[1, 2], Rx[2, 1], Rx[2, 2] = ca, -sa, sa, ca

    Tm = np.eye(4)
    Tm[:3, :3] = model.frames[model_idx]
    Tm[:3, 3] = -model.frames[model_idx] @ model.points[model_idx]

    Ts_inv = np.eye(4)
    Ts_inv[:3, :3] = scene_frame.T
    Ts_inv[:3, 3] = scene_point
    return Ts_inv @ Rx @ Tm


def vote(model, scene_points, scene_normals, ref_idx):
    """Accumulate votes and return one pose hypothesis per reference point."""
    bins = model.bins
    frames = local_frames(scene_normals)
    n_model = model.n_points
    cells = n_model * bins
    bucket_size = np.diff(model.offsets)

    poses, votes = [], []
    for lo in range(0, len(ref_idx), cfg.M0_REF_CHUNK):
        chunk = ref_idx[lo:lo + cfg.M0_REF_CHUNK]
        keys, alpha_s, dist = _pair_features(
            scene_points, scene_normals, frames, chunk, model.step, bins)
        valid = dist > _EPS

        pos = np.searchsorted(model.keys, keys)
        pos_clipped = np.minimum(pos, len(model.keys) - 1)
        hit = valid & (model.keys[pos_clipped] == keys)
        counts = np.where(hit, bucket_size[pos_clipped], 0)
        # Buckets this large come from flat regions and carry no pose
        # information; they only cost memory.
        counts = np.where(counts > cfg.M0_MAX_BUCKET, 0, counts)
        total = int(counts.sum())
        if total == 0:
            continue

        flat_counts = counts.ravel()
        entry_start = model.offsets[pos_clipped].ravel()
        alpha_s_flat = alpha_s.ravel()
        row = np.repeat(np.arange(len(chunk)), counts.sum(axis=1))
        take = np.repeat(entry_start, flat_counts) + _ranges(flat_counts)
        alpha_m = model.alpha[take]
        m_idx = model.index[take].astype(np.int64)
        alpha = alpha_m - np.repeat(alpha_s_flat, flat_counts)

        abin = np.floor((alpha + np.pi) / (2.0 * np.pi) * bins).astype(np.int64)
        np.mod(abin, bins, out=abin)
        acc = np.bincount(row * cells + m_idx * bins + abin,
                          minlength=len(chunk) * cells).reshape(len(chunk), cells)

        # One peak per reference throws away most of the accumulator. Under
        # clutter the true pose is often the second or third peak for a
        # reference that genuinely sits on the part, and the accumulator is
        # already built -- extra peaks cost a partition, not another vote.
        npk = max(1, int(cfg.M0_PEAKS_PER_REF))
        if npk == 1:
            top = acc.argmax(axis=1)[:, None]
        else:
            npk = min(npk, acc.shape[1])
            top = np.argpartition(-acc, npk - 1, axis=1)[:, :npk]
        peak = acc.max(axis=1)

        for k in range(len(chunk)):
            floor = max(cfg.M0_MIN_VOTES, cfg.M0_PEAK_RATIO * peak[k])
            s = chunk[k]
            for cell in top[k]:
                count = acc[k, cell]
                if count < floor:
                    continue
                m_i, a_i = divmod(int(cell), bins)
                a = (a_i + 0.5) * (2.0 * np.pi / bins) - np.pi
                poses.append(_pose_from_vote(scene_points[s], frames[s], model, m_i, a))
                votes.append(int(count))
    return poses, np.array(votes, dtype=float)


def _ranges(counts):
    """[0..c0-1, 0..c1-1, ...] for repeat-based CSR expansion."""
    nz = counts[counts > 0]
    total = int(nz.sum())
    if total == 0:
        return np.zeros(0, dtype=np.int64)
    out = np.ones(total, dtype=np.int64)
    out[0] = 0
    if len(nz) > 1:
        out[np.cumsum(nz)[:-1]] = 1 - nz[:-1]
    return np.cumsum(out)


def cluster(poses, votes, diameter):
    """Greedy pose clustering, ranked by how many reference points agree.

    Summed votes are not the right statistic under clutter: one reference point
    on a large flat panel out-votes a dozen that genuinely see the part. How
    many independent references land on the same pose is what separates them.
    """
    if not poses:
        return [], np.zeros(0), np.zeros(0)
    order = np.argsort(-votes)
    dist_thr = cfg.M0_CLUSTER_DIST * diameter
    cos_thr = np.cos(np.radians(cfg.M0_CLUSTER_ANGLE_DEG))

    # Compared against every centre at once rather than in a Python loop. Do
    # NOT cap the hypothesis list by vote rank to save time here: the true
    # pose's hypotheses come from references on the part and carry FEW votes,
    # so truncating by votes deletes them first. Tried it -- recall went to 0.
    centres, weights, counts = [], [], []
    cen_t = np.zeros((0, 3))
    cen_R = np.zeros((0, 3, 3))
    for i in order:
        T = poses[i]
        hit = -1
        if len(cen_t):
            near = np.flatnonzero(
                np.linalg.norm(cen_t - T[:3, 3], axis=1) <= dist_thr)
            if len(near):
                tr = np.einsum("ij,kij->k", T[:3, :3], cen_R[near])
                good = near[(tr - 1.0) * 0.5 >= cos_thr]
                if len(good):
                    hit = int(good[0])
        if hit >= 0:
            weights[hit] += votes[i]
            counts[hit] += 1
        else:
            centres.append(T)
            weights.append(float(votes[i]))
            counts.append(1)
            cen_t = np.vstack([cen_t, T[None, :3, 3]])
            cen_R = np.concatenate([cen_R, T[None, :3, :3]])
    weights = np.array(weights)
    counts = np.array(counts, dtype=float)
    order = np.lexsort((weights, counts))[::-1]
    return [centres[i] for i in order], weights[order], counts[order]


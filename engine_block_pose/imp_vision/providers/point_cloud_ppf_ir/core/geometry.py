"""SE(3) and the small amount of linear algebra everything shares.

Twist convention throughout: xi = [v (3), omega (3)], LEFT-multiplied, i.e. a
pose update is T <- exp(xi) T, so the twist acts in the CAMERA frame. Both the
photometric and the depth Jacobians below are derived that way; mixing a right
update into one of them is a sign error that looks like slow convergence.
"""

import numpy as np


def skew(w):
    return np.array([[0.0, -w[2], w[1]],
                     [w[2], 0.0, -w[0]],
                     [-w[1], w[0], 0.0]])


def exp_se3(xi):
    v, w = np.asarray(xi[:3], float), np.asarray(xi[3:], float)
    th = float(np.linalg.norm(w))
    W = skew(w)
    if th < 1e-9:
        R = np.eye(3) + W
        V = np.eye(3) + 0.5 * W
    else:
        R = (np.eye(3) + np.sin(th) / th * W
             + (1.0 - np.cos(th)) / th ** 2 * (W @ W))
        V = (np.eye(3) + (1.0 - np.cos(th)) / th ** 2 * W
             + (th - np.sin(th)) / th ** 3 * (W @ W))
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = V @ v
    return T


def log_se3(T):
    R, t = T[:3, :3], T[:3, 3]
    c = np.clip((np.trace(R) - 1.0) * 0.5, -1.0, 1.0)
    th = float(np.arccos(c))
    if th < 1e-9:
        return np.concatenate([t, np.zeros(3)])
    W = (R - R.T) * (th / (2.0 * np.sin(th)))
    w = np.array([W[2, 1], W[0, 2], W[1, 0]])
    A = np.eye(3) - 0.5 * skew(w) + \
        (1.0 / th ** 2) * (1.0 - th * np.sin(th) / (2.0 * (1.0 - np.cos(th)))) \
        * (skew(w) @ skew(w))
    return np.concatenate([A @ t, w])


def rotation_angle_deg(Ra, Rb):
    c = (np.trace(Ra.T @ Rb) - 1.0) * 0.5
    return float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))


def pose_delta(Ta, Tb):
    """(mm, deg) between two poses. The scalar summary, never the metric."""
    return (float(np.linalg.norm(Ta[:3, 3] - Tb[:3, 3]) * 1e3),
            rotation_angle_deg(Ta[:3, :3], Tb[:3, :3]))


def make(R=None, t=None):
    T = np.eye(4)
    if R is not None:
        T[:3, :3] = R
    if t is not None:
        T[:3, 3] = t
    return T


def inv(T):
    out = np.eye(4)
    out[:3, :3] = T[:3, :3].T
    out[:3, 3] = -T[:3, :3].T @ T[:3, 3]
    return out


def quat_wxyz(R):
    m = np.asarray(R, float)
    tr = m[0, 0] + m[1, 1] + m[2, 2]
    if tr > 0.0:
        s = np.sqrt(tr + 1.0) * 2.0
        q = [0.25 * s, (m[2, 1] - m[1, 2]) / s,
             (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s]
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = np.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2.0
        q = [(m[2, 1] - m[1, 2]) / s, 0.25 * s,
             (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s]
    elif m[1, 1] > m[2, 2]:
        s = np.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2.0
        q = [(m[0, 2] - m[2, 0]) / s, (m[0, 1] + m[1, 0]) / s,
             0.25 * s, (m[1, 2] + m[2, 1]) / s]
    else:
        s = np.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2.0
        q = [(m[1, 0] - m[0, 1]) / s, (m[0, 2] + m[2, 0]) / s,
             (m[1, 2] + m[2, 1]) / s, 0.25 * s]
    q = np.array(q, float)
    return q / np.linalg.norm(q)


def quat_to_R(q_wxyz):
    w, x, y, z = np.asarray(q_wxyz, float) / np.linalg.norm(q_wxyz)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def orthonormalise(R):
    u, _, vt = np.linalg.svd(R)
    out = u @ vt
    if np.linalg.det(out) < 0.0:
        u[:, -1] *= -1.0
        out = u @ vt
    return out


def mean_rotation(rotations):
    """Chordal L2 mean: the SVD projection of the arithmetic mean."""
    return orthonormalise(np.mean(np.stack(rotations), axis=0))


def random_pose_perturbation(trans_m, rot_deg, rng):
    """A perturbation of exactly the requested magnitude, uniform in direction.

    Exact rather than sampled-then-scaled, because the basin table's rows and
    columns ARE the magnitudes -- a spread inside a cell would blur the very
    boundary the table exists to find.
    """
    def unit(n):
        v = rng.normal(size=n)
        return v / max(np.linalg.norm(v), 1e-12)

    T = np.eye(4)
    if rot_deg > 0.0:
        T[:3, :3] = exp_se3(np.concatenate(
            [np.zeros(3), unit(3) * np.radians(rot_deg)]))[:3, :3]
    if trans_m > 0.0:
        T[:3, 3] = unit(3) * trans_m
    return T


def perturb_about_centroid(T, delta, centroid_local):
    """Apply `delta` about the object's own centroid, not the camera origin.

    Perturbing about the origin couples rotation into translation by the whole
    standoff -- 5 deg at 450 mm is 39 mm of position, so a "5 deg" basin cell
    would silently also be a 39 mm cell and the table would measure nothing.
    """
    c = T[:3, :3] @ centroid_local + T[:3, 3]
    A = np.eye(4)
    A[:3, 3] = c
    B = np.eye(4)
    B[:3, 3] = -c
    return A @ delta @ B @ T


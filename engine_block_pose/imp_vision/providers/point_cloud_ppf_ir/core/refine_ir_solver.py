"""Direct CAD-to-IR-stereo pose refinement. The optimiser r0 and r2 share.

The depth map cannot reach sub-mm. At 480 mm one disparity pixel is 7.10 mm, so
the ASIC's 0.1-0.25 px subpixel-interpolation bias is 0.7-1.8 mm, and its
correlation window assumes a fronto-parallel surface so slanted faces bias
further. Both are systematic: averaging 25k points removed the random part
(0.15 mm) and left -1.12 mm normal / -1.99 mm slant untouched.

So skip the depth map. The CAD at a pose predicts, for every pixel, the exact
disparity that pixel should have -- including the surface slant, which is what
the ASIC gets wrong. Warp the right image by that prediction and drive the
photometric residual against the left image to zero over the 6 pose DOF.

Nothing is discretised: no disparity search, no parabola fit, so no pixel
locking. IR1/IR2 are factory-rectified with zero distortion and a pure X
baseline, so the warp is a shift along the row.

The PHOTOMETRIC TRANSFORM is a parameter, not a constant. r0 is this solver
under "normalized"; r2 is the same solver under raw / gradient / census. Making
them one function is what makes that comparison mean anything -- two objectives
compared through two optimisers measure the optimisers.

Derivation of the depth Jacobian. A pixel's ray is X = Z r_hat with
r_hat = ((u-ppx)/fx, (v-ppy)/fy, 1). Move the object by twist xi, so a surface
point P with normal n goes to P + v + w x P. The ray's intersection with the
moved tangent plane satisfies n.(Z r_hat - P - dP) = 0, giving

    dZ/dxi = [n ; P x n] / (n . r_hat)

and d = fx*b/Z contributes dd/dZ = -fx*b/Z^2. The residual is
r = L(u,v) - R(u - d, v), so dr/dxi = +gx * dd/dxi with gx the x-gradient of the
transformed right image at the warped point.
"""

import numpy as np

from . import config as cfg
from . import geometry, imaging


def transform(name, img):
    """Photometric transform. Adding one here adds it to r2's tournament."""
    if name == "raw":
        return img.astype(np.float64)
    if name == "normalized":
        return imaging.normalize(img)
    if name == "gradient":
        n = imaging.normalize(img)
        g = np.zeros_like(n)
        g[:, 1:-1] = n[:, 2:] - n[:, :-2]
        return g
    if name == "census":
        return imaging.census(img)
    raise ValueError(f"unknown photometric transform {name!r}")


def _right_slab(cad, pose, box, intr, fxb):
    """Only the strip of the right image the warp can reach gets transformed.

    Transforming all 1280x720 cost 38 ms a call; the sampled column is the crop
    shifted by the disparity range, which the CAD's own extent bounds.
    """
    y0, y1, x0, x1 = box
    half = 0.5 * cad.diameter
    z = pose[2, 3]
    d_hi = fxb / max(z - half, 1e-3)
    d_lo = fxb / (z + half)
    pad = cfg.R0_NORM_RADIUS + 3
    xa = int(np.clip(x0 - d_hi - pad, 0, intr["width"] - 2))
    xb = int(np.clip(x1 - d_lo + pad, xa + 2, intr["width"]))
    ya = int(np.clip(y0 - pad, 0, intr["height"] - 2))
    yb = int(np.clip(y1 + pad, ya + 2, intr["height"]))
    return xa, ya, (xa, xb, ya, yb)


def _level(cad, pose, L, Rn, intr, iterations, fxb, objective, stats):
    box = cad.window(pose, intr)
    y0, y1, x0, x1 = box
    st = max(1, int(cfg.R0_PIXEL_STRIDE))
    # Precision falls as 1/sqrt(pixels), so thinning is a cheap principled
    # trade: measured over 10 frames, stride 1 = 129688 px / 279 ms / 0.025 mm,
    # stride 2 = 32336 px / 100 ms / 0.093 mm and only 0.04 mm from the
    # full-resolution answer. Do not exceed 4 -- stride 6 shifted Y by 1 mm.
    Lc = transform(objective, L[y0:y1, x0:x1])[::st, ::st]
    v_grid, u_grid = np.mgrid[y0:y1:st, x0:x1:st].astype(np.float64)
    ox, oy, (xa, xb, ya, yb) = _right_slab(cad, pose, box, intr, fxb)
    Rc = transform(objective, Rn[ya:yb, xa:xb])
    u_grid -= ox
    v_grid -= oy

    for _ in range(iterations):
        Z, N, P, hit = cad.raycast(pose, box, intr, st)
        rhat = cad._pixel_rays(box, intr, st)
        ndr = np.einsum("ijk,ijk->ij", N, rhat)

        with np.errstate(divide="ignore", invalid="ignore"):
            d = fxb / np.where(hit, Z, np.inf)
        Rv, gx, inb = imaging.sample_bilinear(Rc, u_grid - d, v_grid)

        good = hit & inb & (np.abs(ndr) > cfg.R0_MIN_FACING)
        gmag = np.abs(gx) if gx.ndim == 2 else np.abs(gx).max(-1)
        good &= gmag > cfg.R0_MIN_GRAD
        if good.sum() < cfg.R0_MIN_PIXELS:
            stats["reason"] = f"only {int(good.sum())} usable pixels"
            break

        r = (Lc - Rv)[good]
        dZ = np.concatenate([N[good], np.cross(P[good], N[good])], -1) \
            / ndr[good][:, None]
        base = (-fxb / Z[good] ** 2)[:, None] * dZ
        if r.ndim == 1:
            J = gx[good][:, None] * base
        else:
            # One residual per census channel: stack them, so the solve sees
            # C times as many equations over the same 6 unknowns.
            c = r.shape[1]
            J = (gx[good][:, :, None] * base[:, None, :]).reshape(-1, 6)
            r = r.reshape(-1)

        # Huber: specularities and pixels the model does not explain must not
        # dominate a least-squares solve.
        s = max(cfg.R0_HUBER * 1.4826 * np.median(np.abs(r - np.median(r))), 1e-3)
        w = np.minimum(1.0, s / np.maximum(np.abs(r), 1e-12))

        H = J.T @ (w[:, None] * J)
        g = J.T @ (w * r)
        H += np.eye(6) * (cfg.R0_DAMPING * np.trace(H) / 6 + 1e-12)
        try:
            step = np.linalg.solve(H, -g)
        except np.linalg.LinAlgError:
            stats["reason"] = "singular normal equations"
            break

        step = np.clip(step, -cfg.R0_MAX_STEP, cfg.R0_MAX_STEP)
        pose = geometry.exp_se3(step) @ pose
        stats.update(pixels=int(good.sum()),
                     rms=float(np.sqrt(np.mean(r ** 2))),
                     step_mm=float(np.linalg.norm(step[:3]) * 1e3),
                     step_deg=float(np.degrees(np.linalg.norm(step[3:]))))
        stats["iterations"] = stats.get("iterations", 0) + 1
        if stats["step_mm"] < cfg.R0_CONVERGED_MM:
            stats["converged"] = True
            break
    return pose


def solve(frame, cad, T_init, objective="normalized", iterations=None,
          levels=None):
    """Coarse-to-fine direct alignment. Returns (pose, stats).

    At full resolution this is precise to 0.04 mm but its basin is under 2 mm:
    the projector pattern is quasi-periodic, so the cost has a local minimum
    every pattern period and Gauss-Newton falls into whichever one it starts in.
    Halving the image halves the pattern's pixel frequency, so coarse levels see
    one broad basin and hand the fine level a start inside it.
    """
    iterations = cfg.R0_ITERATIONS if iterations is None else iterations
    levels = cfg.R0_LEVELS if levels is None else levels
    intr = frame.ir_intr if frame.ir_intr else frame.depth_intr
    b = frame.baseline_m or cfg.IR_BASELINE

    pyr_l = [frame.ir_left.astype(np.float64)]
    pyr_r = [frame.ir_right.astype(np.float64)]
    pyr_i = [intr]
    for k in range(1, levels):
        pyr_l.append(imaging.halve(pyr_l[-1]))
        pyr_r.append(imaging.halve(pyr_r[-1]))
        pyr_i.append(imaging.scale_intrinsics(intr, 0.5 ** k))

    # The public pose is depth_optical <- object, while this solver renders and
    # updates in left_ir1_optical.  They happen to coincide on the D435I but do
    # not on the D405, so cross the factory extrinsic explicitly at the solver
    # boundary and return in the public depth frame.
    T_depth_ir = np.asarray(frame.T_depth_ir, float)
    pose = T_depth_ir @ np.asarray(T_init, float)
    stats = {}
    for k in range(levels - 1, -1, -1):
        ik = pyr_i[k]
        pose = _level(cad, pose, pyr_l[k], pyr_r[k], ik, iterations,
                      ik["fx"] * b, objective, stats)
    return np.linalg.inv(T_depth_ir) @ pose, stats


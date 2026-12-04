#!/usr/bin/env python3
"""Ground truth for a recorded D435F clip, and tools to adjust it.

    python gt_from_capture.py captures/clip_001                  # tag GT + checks
    python gt_from_capture.py captures/clip_001 --icp            # + depth-ICP correction
    python gt_from_capture.py captures/clip_001 --adjust         # + interactive nudge window
    python gt_from_capture.py captures/clip_001 --icp --write-config   # save adjusted jig config

1. Tag GT: AprilTag jig pose in every colour frame (pose_gt/live_overlay solver),
   robust average over the clip (static scene), spread reported.
2. Moved into the depth camera frame with the recorded T_depth_from_color: this
   is the frame run_pose.py reports T_camera_from_object in.
3. Checks, both against measured depth (temporal median over the clip):
   - tag-plane check: depth on the printed tags vs the depth the tag GT predicts.
     It is independent of how the part sits in the jig, so an offset here is a
     depth-bias / colour-depth extrinsic error, not a jig error.
   - CAD residual: the mesh ray-cast at the GT pose vs measured depth, per pixel.
4. Adjustment Δ (object frame, T_true = T_tags · Δ): how the real part sits
   relative to the nominal jig CAD. From depth ICP (--icp) and/or by hand
   (--adjust). --write-config writes <jig>_adjusted.json whose tag poses are
   Δ⁻¹·T_obj_tag, so the live overlay and every later capture include Δ.
   Δ fitted to depth also absorbs depth bias: compare it with the tag-plane check
   before trusting it, and fit it once per jig placement, not per frame.

Outputs in the clip folder: gt.json, gt_color_overlay.png, gt_depth_residual.png.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO / "pose_gt"))
import live_overlay as LO  # noqa: E402


# ---------------------------------------------------------------- small SE(3) helpers

def T_of(R, t) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, t
    return T


def rot_err_deg(Ra, Rb) -> float:
    return float(np.degrees(np.arccos(np.clip((np.trace(Ra.T @ Rb) - 1) / 2, -1, 1))))


def mean_rotation(Rs) -> np.ndarray:
    u, _, vt = np.linalg.svd(np.sum(Rs, axis=0))
    R = u @ vt
    if np.linalg.det(R) < 0:
        u[:, -1] *= -1
        R = u @ vt
    return R


def delta_str(D) -> str:
    rpy = np.degrees(LO.rot_to_rpy(D[:3, :3]))
    return (f"t=[{D[0, 3]*1000:+.2f} {D[1, 3]*1000:+.2f} {D[2, 3]*1000:+.2f}] mm  "
            f"rpy=[{rpy[0]:+.2f} {rpy[1]:+.2f} {rpy[2]:+.2f}] deg")


def K_of(i) -> np.ndarray:
    return np.array([[i["fx"], 0, i["ppx"]], [0, i["fy"], i["ppy"]], [0, 0, 1.0]])


# ---------------------------------------------------------------- clip

class Clip:
    def __init__(self, root: Path):
        self.root = root
        self.cal = json.loads((root / "calibration.json").read_text())
        self.n = len(self.cal["frames"])
        self.Kc = K_of(self.cal["color_intrinsics"])
        self.distc = np.array(self.cal["color_intrinsics"]["coeffs"], dtype=np.float64)
        self.Kd = K_of(self.cal["depth_intrinsics"])
        self.T_d_c = np.asarray(self.cal["T_depth_from_color"])
        self.scale = self.cal["depth_scale_m"]

    def color(self, i):
        return cv2.imread(str(self.root / "color" / f"{i:06d}.png"))

    def ir(self, i):
        return cv2.imread(str(self.root / "ir_left" / f"{i:06d}.png"), cv2.IMREAD_GRAYSCALE)

    def depth_median_m(self) -> np.ndarray:
        """Per-pixel median over the clip, ignoring holes (static scene: less noise, fewer holes)."""
        st = np.stack([np.load(self.root / "depth" / f"{i:06d}.npy").astype(np.float32) for i in range(self.n)])
        st[st == 0] = np.nan
        with np.errstate(all="ignore"):
            import warnings
            warnings.simplefilter("ignore", RuntimeWarning)
            d = np.nanmedian(st, axis=0) * self.scale
        d[~np.isfinite(d)] = 0
        return d


# ---------------------------------------------------------------- tag GT

def tag_gt(clip: Clip, cfg: LO.JigConfig) -> dict:
    co = cfg.tag_corners_obj()
    det = LO.make_detector(cfg.dict_name)
    per = []
    for i in range(clip.n):
        g = cv2.cvtColor(clip.color(i), cv2.COLOR_BGR2GRAY)
        dets = LO.detect_tags(g, det)
        sol = LO.solve_object_pose(dets, co, clip.Kc, clip.distc, cfg.corner_shift) if dets else None
        if sol is None:
            per.append({"index": i, "ok": False, "tags": [t for t, _ in dets]})
            continue
        R, t, err, ids = sol
        per.append({"index": i, "ok": bool(err <= cfg.reproj_err_max_px), "tags": sorted(ids), "reproj_px": err,
                    "R": R, "t_mm": t})
    good = [p for p in per if p["ok"]]
    if not good:
        raise SystemExit("no frame gave a tag pose under reproj_err_max_px; see per-frame tags/reproj in the log")
    t_med = np.median([p["t_mm"] for p in good], axis=0)
    R_mean = mean_rotation([p["R"] for p in good])
    T_c_o = T_of(R_mean, t_med / 1000.0)
    dt = [float(np.linalg.norm(p["t_mm"] - t_med)) for p in good]
    dr = [rot_err_deg(p["R"], R_mean) for p in good]
    return {"T_color_from_object": T_c_o, "T_depth_from_object": clip.T_d_c @ T_c_o,
            "frames_used": len(good), "frames_total": clip.n,
            "tags_seen": sorted({t for p in good for t in p["tags"]}),
            "reproj_px_median": float(np.median([p["reproj_px"] for p in good])),
            "spread_t_mm": {"median": float(np.median(dt)), "max": float(np.max(dt))},
            "spread_rot_deg": {"median": float(np.median(dr)), "max": float(np.max(dr))},
            "per_frame": [{k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in p.items() if k != "R"} for p in per]}


# ---------------------------------------------------------------- depth checks

class Model:
    """Mesh in metres (object frame) for ray casting, sampling and drawing."""

    def __init__(self, cfg: LO.JigConfig):
        import open3d as o3d
        self.o3d = o3d
        verts_mm, tris = LO.load_cad(cfg)
        self.verts_mm, self.tris = verts_mm, tris
        m = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(verts_mm / 1000.0), o3d.utility.Vector3iVector(tris))
        m.compute_triangle_normals()
        self.mesh = m
        self.tmesh = o3d.t.geometry.TriangleMesh.from_legacy(m)
        pc = m.sample_points_uniformly(40000)
        pc.estimate_normals()
        self.pts = np.asarray(pc.points)
        self.diameter_m = float(np.linalg.norm(verts_mm.max(0) - verts_mm.min(0)) / 1000.0)

    def render_depth(self, T_cam_obj, K, w, h) -> np.ndarray:
        """Exact z-depth (m) of the mesh at pose T in a pinhole camera; 0 where it misses."""
        o3d = self.o3d
        sc = o3d.t.geometry.RaycastingScene()
        sc.add_triangles(self.tmesh)
        Kt = o3d.core.Tensor(K, o3d.core.Dtype.Float64)
        Et = o3d.core.Tensor(T_cam_obj, o3d.core.Dtype.Float64)          # extrinsic = world(object) -> camera
        rays = sc.create_rays_pinhole(Kt, Et, int(w), int(h))
        hit = sc.cast_rays(rays)["t_hit"].numpy()
        dirs = rays.numpy()[..., 3:]                                      # object-frame ray directions
        z = hit * (dirs @ T_cam_obj[2, :3])                               # camera z of each hit
        z[~np.isfinite(z)] = 0
        return z.astype(np.float32)


def tag_plane_check(clip: Clip, cfg: LO.JigConfig, T_d_o: np.ndarray, depth: np.ndarray) -> dict:
    """Measured depth on each printed tag vs the tag-GT prediction (depth frame, mm)."""
    di = clip.cal["depth_intrinsics"]
    h = cfg.tag_size_mm / 2000.0 * 0.85
    g = np.linspace(-h, h, 25)
    uu, vv = np.meshgrid(g, g)
    local = np.c_[uu.ravel(), vv.ravel(), np.zeros(uu.size)]
    out, allr = {}, []
    for tid, (t_ot, R_ot) in cfg.tag_pose.items():
        P = (R_ot @ local.T).T + t_ot / 1000.0
        Pc = (T_d_o[:3, :3] @ P.T).T + T_d_o[:3, 3]
        uv = (clip.Kd @ (Pc / Pc[:, 2:3]).T).T[:, :2]
        ui, vi = np.rint(uv[:, 0]).astype(int), np.rint(uv[:, 1]).astype(int)
        ok = (ui >= 0) & (vi >= 0) & (ui < di["width"]) & (vi < di["height"])
        meas = np.zeros(len(P))
        meas[ok] = depth[vi[ok], ui[ok]]
        ok &= meas > 0
        if ok.sum() < 20:
            out[str(tid)] = None
            continue
        r = (meas[ok] - Pc[ok, 2]) * 1000.0
        allr.append(r)
        out[str(tid)] = {"median_mm": float(np.median(r)), "mad_mm": float(np.median(np.abs(r - np.median(r)))), "n": int(ok.sum())}
    a = np.concatenate(allr) if allr else np.zeros(0)
    return {"per_tag": out, "median_mm": float(np.median(a)) if len(a) else None,
            "_doc": "measured - predicted depth on the printed tags; + = surface measured farther than the tag GT says"}


def cad_residual(clip: Clip, model: Model, T_d_o: np.ndarray, depth: np.ndarray, gate_m=0.02):
    di = clip.cal["depth_intrinsics"]
    zr = model.render_depth(T_d_o, clip.Kd, di["width"], di["height"])
    both = (zr > 0) & (depth > 0)
    res = np.zeros_like(zr)
    res[both] = depth[both] - zr[both]
    r = res[both & (np.abs(res) < gate_m)] * 1000.0
    stats = {"model_pixels": int((zr > 0).sum()), "with_depth": int(both.sum()),
             "inlier_frac_5mm": float(np.mean(np.abs(res[both]) < 0.005)) if both.any() else 0.0,
             "median_mm": float(np.median(r)) if len(r) else None,
             "abs_median_mm": float(np.median(np.abs(r))) if len(r) else None}
    return zr, res, both, stats


def icp_delta(clip: Clip, model: Model, T_d_o: np.ndarray, depth: np.ndarray, dof: str = "full", rounds: int = 4) -> np.ndarray:
    """Point-to-plane ICP of measured depth onto the mesh near the GT pose -> Δ (object frame)."""
    o3d = model.o3d
    di = clip.cal["depth_intrinsics"]
    v, u = np.mgrid[0:di["height"], 0:di["width"]]
    tgt = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(model.pts))
    tgt.estimate_normals()
    T = T_d_o.copy()
    for k, gate in enumerate(np.linspace(0.015, 0.006, rounds)):
        zr = model.render_depth(T, clip.Kd, di["width"], di["height"])
        m = cv2.dilate((zr > 0).astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
        m &= depth > 0
        z = depth[m]
        P = np.c_[(u[m] - clip.Kd[0, 2]) * z / clip.Kd[0, 0], (v[m] - clip.Kd[1, 2]) * z / clip.Kd[1, 1], z]
        Tinv = np.linalg.inv(T)
        Po = (Tinv[:3, :3] @ P.T).T + Tinv[:3, 3]                  # scene in the current object frame
        src = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(Po)).voxel_down_sample(0.002)
        reg = o3d.pipelines.registration.registration_icp(
            src, tgt, float(gate), np.eye(4), o3d.pipelines.registration.TransformationEstimationPointToPlane(),
            o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=60))
        A = reg.transformation                                     # scene_obj -> model
        if dof == "trans":
            A = T_of(np.eye(3), A[:3, 3])
        T = T @ np.linalg.inv(A)                                   # object really sits at T·A⁻¹
        print(f"  icp round {k+1}: gate {gate*1000:.1f} mm  fitness {reg.fitness:.3f}  rmse {reg.inlier_rmse*1000:.2f} mm")
    return np.linalg.inv(T_d_o) @ T


# ---------------------------------------------------------------- pictures

def color_overlay(clip: Clip, model: Model, T_c_o: np.ndarray, frame=0, label="") -> np.ndarray:
    img = clip.color(frame)
    R, t = T_c_o[:3, :3], T_c_o[:3, 3] * 1000.0
    LO.draw_model_mesh(img, R, t, clip.Kc, clip.distc, model.verts_mm, model.tris, 0.4)
    LO.draw_axes(img, R, t, clip.Kc, clip.distc, L=50, thick=4)
    zr = model.render_depth(T_c_o, clip.Kc, img.shape[1], img.shape[0])
    edges = cv2.Canny((zr > 0).astype(np.uint8) * 255, 50, 150)
    img[edges > 0] = (0, 0, 255)
    if label:
        cv2.putText(img, label, (15, 45), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 0, 0), 5, cv2.LINE_AA)
        cv2.putText(img, label, (15, 45), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (60, 255, 60), 2, cv2.LINE_AA)
    return img


def residual_image(clip: Clip, res, both, zr, label="") -> np.ndarray:
    base = cv2.cvtColor(clip.ir(0), cv2.COLOR_GRAY2BGR) // 2
    lim = 0.01
    col = cv2.applyColorMap(np.clip((res + lim) / (2 * lim) * 255, 0, 255).astype(np.uint8), cv2.COLORMAP_JET)
    out = base.copy()
    out[both] = col[both]
    out[(zr > 0) & ~both] = (255, 0, 255)          # model visible, no measured depth
    ys, xs = np.nonzero(zr > 0)
    if len(xs):
        x0, x1, y0, y1 = max(xs.min() - 60, 0), xs.max() + 60, max(ys.min() - 60, 0), ys.max() + 60
        out = out[y0:y1, x0:x1]
    out = cv2.resize(out, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)
    bar = np.zeros((70, out.shape[1], 3), np.uint8)
    cv2.putText(bar, f"depth - CAD: blue -10mm .. green 0 .. red +10mm, magenta = no depth  {label}", (8, 44),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    return np.vstack([out, bar])


# ---------------------------------------------------------------- interactive adjust

KEYS = {ord("1"): (0, -1), ord("2"): (0, 1), ord("3"): (1, -1), ord("4"): (1, 1), ord("5"): (2, -1), ord("6"): (2, 1),
        ord("7"): (3, -1), ord("8"): (3, 1), ord("9"): (4, -1), ord("0"): (4, 1), ord("-"): (5, -1), ord("="): (5, 1)}


def adjust(clip: Clip, model: Model, gt: dict, depth: np.ndarray, D0: np.ndarray) -> np.ndarray:
    T_c, T_d = gt["T_color_from_object"], gt["T_depth_from_object"]
    D = D0.copy()
    step_t, step_r = 0.5, 0.25
    win = "adjust GT  (1/2 X  3/4 Y  5/6 Z  7/8 roll  9/0 pitch  -/= yaw  [/] step  i ICP  r reset  s accept  q quit)"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win, 1700, 720)
    while True:
        zr, res, both, st = cad_residual(clip, model, T_d @ D, depth)
        left = color_overlay(clip, model, T_c @ D, label=delta_str(D))
        right = residual_image(clip, res, both, zr, f"|r| med {st['abs_median_mm']:.2f}mm  in5mm {st['inlier_frac_5mm']:.2f}"
                               if st["abs_median_mm"] is not None else "")
        h = 720
        L = cv2.resize(left, (int(left.shape[1] * h / left.shape[0]), h))
        Rr = cv2.resize(right, (int(right.shape[1] * h / right.shape[0]), h))
        hud = np.zeros((40, L.shape[1] + Rr.shape[1], 3), np.uint8)
        cv2.putText(hud, f"step {step_t:.2f} mm / {step_r:.2f} deg   (object-frame delta; GT = tags * delta)", (10, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.imshow(win, np.vstack([np.hstack([L, Rr]), hud]))
        k = cv2.waitKey(0) & 0xFF
        if k in (ord("q"), 27):
            cv2.destroyWindow(win)
            return D0
        if k == ord("s"):
            cv2.destroyWindow(win)
            return D
        if k == ord("r"):
            D = np.eye(4)
        elif k == ord("i"):
            D = icp_delta(clip, model, T_d, depth)
        elif k == ord("["):
            step_t, step_r = step_t / 2, step_r / 2
        elif k == ord("]"):
            step_t, step_r = step_t * 2, step_r * 2
        elif k in KEYS:
            ax, s = KEYS[k]
            inc = np.eye(4)
            if ax < 3:
                inc[ax, 3] = s * step_t / 1000.0
            else:
                rpy = np.zeros(3)
                rpy[ax - 3] = np.radians(s * step_r)
                inc[:3, :3] = LO.rpy_to_rot(rpy)
            D = D @ inc


# ---------------------------------------------------------------- adjusted config

def write_adjusted_config(cfg: LO.JigConfig, D: np.ndarray) -> Path:
    raw = json.loads(cfg.path.read_text())
    Dinv = np.linalg.inv(D)
    for k, v in raw["object_to_tag"].items():
        T_ot = T_of(LO.rpy_to_rot(np.radians(v.get("rpy_deg", [90, 0, 0]))), np.asarray(v["xyz_mm"]) / 1000.0)
        Tn = Dinv @ T_ot
        v["xyz_mm"] = [round(float(x) * 1000.0, 4) for x in Tn[:3, 3]]
        v["rpy_deg"] = [round(float(np.degrees(a)), 4) for a in LO.rot_to_rpy(Tn[:3, :3])]
    raw["jig_name"] = raw.get("jig_name", "jig") + "_adjusted"
    raw["_adjusted_from"] = {"config": cfg.path.name, "delta_object_frame": D.tolist(), "delta": delta_str(D)}
    out = cfg.path.with_name(cfg.path.stem + "_adjusted.json")
    out.write_text(json.dumps(raw, indent=2) + "\n")
    return out


# ---------------------------------------------------------------- main

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("clip", type=Path)
    ap.add_argument("--jig-config", type=Path, help="default: the one recorded in calibration.json")
    ap.add_argument("--icp", action="store_true", help="fit Δ by point-to-plane ICP against the clip's median depth")
    ap.add_argument("--icp-dof", choices=["full", "trans"], default="full")
    ap.add_argument("--adjust", action="store_true", help="interactive window to nudge Δ (starts from the ICP Δ if --icp)")
    ap.add_argument("--write-config", action="store_true", help="write <jig>_adjusted.json with Δ folded into the tag poses")
    ap.add_argument("--no-bias-correction", action="store_true",
                    help="fit Δ to raw depth (default: first remove the depth offset measured on the printed tags)")
    args = ap.parse_args()

    clip = Clip(args.clip.resolve())
    cfg = LO.JigConfig(args.jig_config or clip.cal["jig_config"])
    print(f"clip {clip.root.name}: {clip.n} frames, jig {cfg.path.name}")
    gt = tag_gt(clip, cfg)
    print(f"tag GT: {gt['frames_used']}/{gt['frames_total']} frames, tags {gt['tags_seen']}, reproj {gt['reproj_px_median']:.2f}px, "
          f"spread t {gt['spread_t_mm']['median']:.2f}/{gt['spread_t_mm']['max']:.2f} mm, "
          f"rot {gt['spread_rot_deg']['median']:.3f}/{gt['spread_rot_deg']['max']:.3f} deg (median/max)")
    model = Model(cfg)
    depth = clip.depth_median_m()
    T_d = gt["T_depth_from_object"]
    print(f"object origin in depth frame: {np.round(T_d[:3, 3]*1000, 1)} mm")

    tp = tag_plane_check(clip, cfg, T_d, depth)
    print(f"tag-plane depth check (measured - tag GT): median {tp['median_mm']:+.2f} mm  " +
          " ".join(f"{k}:{v['median_mm']:+.1f}" for k, v in tp["per_tag"].items() if v))
    zr, res, both, st = cad_residual(clip, model, T_d, depth)
    print(f"CAD vs depth at tag GT: {st['with_depth']}/{st['model_pixels']} px with depth, "
          f"median {st['median_mm']:+.2f} mm, |median| {st['abs_median_mm']:.2f} mm, within 5 mm {st['inlier_frac_5mm']:.2f}")

    # Depth used for fitting delta: remove the bias the printed tags reveal, so delta is the part's seating in
    # the jig and not the D435F depth offset (which is the same for every object at this distance).
    bias_m = 0.0 if args.no_bias_correction or tp["median_mm"] is None else tp["median_mm"] / 1000.0
    depth_fit = np.where(depth > 0, depth - bias_m, 0).astype(np.float32)
    if bias_m:
        _, _, _, stc = cad_residual(clip, model, T_d, depth_fit)
        print(f"CAD vs bias-corrected depth ({-bias_m*1000:+.2f} mm): median {stc['median_mm']:+.2f} mm, "
              f"|median| {stc['abs_median_mm']:.2f} mm, within 5 mm {stc['inlier_frac_5mm']:.2f}")

    D = np.eye(4)
    if args.icp:
        print("depth ICP:")
        D = icp_delta(clip, model, T_d, depth_fit, args.icp_dof)
        print(f"  delta (object frame) {delta_str(D)}")
    if args.adjust:
        D = adjust(clip, model, gt, depth_fit, D)
        print(f"accepted delta {delta_str(D)}")

    out = {"clip": clip.root.name, "jig_config": str(cfg.path), "units": "metres; T_a_from_b maps b-frame points into a",
           "object_frame": "pose_gt/objects/engine_block/frame_definition.json",
           "tag_gt": {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in gt.items()},
           "checks_at_tag_gt": {"tag_plane_depth": tp, "cad_vs_depth": st},
           "depth_bias_removed_for_fit_mm": bias_m * 1000.0}
    final_c, final_d = gt["T_color_from_object"], T_d
    if not np.allclose(D, np.eye(4)):
        final_c, final_d = gt["T_color_from_object"] @ D, T_d @ D
        zr, res, both, st2 = cad_residual(clip, model, final_d, depth_fit)
        print(f"CAD vs bias-corrected depth after delta: median {st2['median_mm']:+.2f} mm, |median| {st2['abs_median_mm']:.2f} mm, "
              f"within 5 mm {st2['inlier_frac_5mm']:.2f}")
        out["adjustment"] = {"delta_object_frame": D.tolist(), "delta": delta_str(D), "cad_vs_depth_after": st2,
                             "source": ("icp+" if args.icp else "") + ("manual" if args.adjust else "")}
        if args.write_config:
            p = write_adjusted_config(cfg, D)
            out["adjustment"]["written_config"] = str(p)
            print(f"wrote {p}")
    out["T_color_from_object"] = final_c.tolist()
    out["T_depth_from_object"] = final_d.tolist()
    out["model_diameter_m"] = model.diameter_m
    (clip.root / "gt.json").write_text(json.dumps(out, indent=2) + "\n")
    cv2.imwrite(str(clip.root / "gt_color_overlay.png"), color_overlay(clip, model, final_c, label="GT" + (" (adjusted)" if "adjustment" in out else "")))
    cv2.imwrite(str(clip.root / "gt_depth_residual.png"), residual_image(clip, res, both, zr))
    print(f"wrote {clip.root / 'gt.json'} and overlays")
    return 0


if __name__ == "__main__":
    sys.exit(main())

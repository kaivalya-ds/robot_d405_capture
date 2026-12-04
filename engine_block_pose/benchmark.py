#!/usr/bin/env python3
"""Run the pose methods on a recorded D435F clip and score them against its GT.

    python benchmark.py captures/clip_001                       # frame 0, every method
    python benchmark.py captures/clip_001 --frames 0,10,20 --methods ppf_voting,ppf_opencv
    python benchmark.py captures/clip_001 --frames all

Needs gt.json in the clip (gt_from_capture.py). Each frame is one run_pose.py
call (single-shot, raw depth of that frame) with the bore-frame mesh
pose_gt/objects/engine_block/engine_block.stl, so method poses and the jig GT are
in the same object frame and the same depth camera frame.

Per returned pose: translation error (mm, also per depth-camera axis), rotation
error (deg), ADD and ADD-S (mm) and ADD < 10 % of the diameter. "top" is the
method's first pose; "best" is the best of all it returned (hypothesis quality
regardless of ranking). --then-icp results are scored as <method>+icp.

Outputs: <clip>/benchmark/summary.json, summary.csv, frame_NNNNNN/result.json and
one overlay PNG per method (GT outline green, estimate orange).
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO / "pose_gt"))
import live_overlay as LO  # noqa: E402

MESH = REPO / "pose_gt" / "objects" / "engine_block" / "engine_block.stl"
METHODS = ["point_cloud_ppf_ir", "ppf_voting", "ppf_opencv", "ppf_icp_pose_6d"]


def model_points(n=5000) -> np.ndarray:
    import trimesh
    m = trimesh.load(str(MESH), force="mesh")
    return np.asarray(trimesh.sample.sample_surface(m, n, seed=3)[0]) / 1000.0


def score(T: np.ndarray, G: np.ndarray, pts: np.ndarray, diameter: float) -> dict:
    from scipy.spatial import cKDTree
    pe, pg = pts @ T[:3, :3].T + T[:3, 3], pts @ G[:3, :3].T + G[:3, 3]
    add = float(np.mean(np.linalg.norm(pe - pg, axis=1)))
    adds = float(np.mean(cKDTree(pe).query(pg, k=1)[0]))
    dt = T[:3, 3] - G[:3, 3]
    c = np.clip((np.trace(T[:3, :3].T @ G[:3, :3]) - 1) / 2, -1, 1)
    return {"t_err_mm": float(np.linalg.norm(dt) * 1000), "t_err_xyz_mm": (dt * 1000).round(2).tolist(),
            "rot_err_deg": float(np.degrees(np.arccos(c))), "add_mm": add * 1000, "adds_mm": adds * 1000,
            "add_pass_10pct": bool(add < 0.1 * diameter)}


def collect(result: dict) -> dict[str, list]:
    """{method label: [pose dict, ...]} from one run_pose.py result."""
    out = {}
    for m, r in result["methods"].items():
        if r.get("poses") is not None:
            out[m] = r["poses"]
        if r.get("refined", {}).get("poses") is not None:
            out[m + "+icp"] = r["refined"]["poses"]
        if "skipped" in r or "error" in r:
            out.setdefault(m, [])
            out[m + "::note"] = r.get("skipped") or r.get("error")
    return out


def overlay(color, Kc, distc, T_c_from_d, G, T, verts_mm, tris, label):
    img = color.copy()
    if T is not None:
        Tc = T_c_from_d @ T
        LO.draw_model_mesh(img, Tc[:3, :3], Tc[:3, 3] * 1000, Kc, distc, verts_mm, tris, 0.45, base=(0, 140, 255))
    Gc = T_c_from_d @ G
    p, _ = cv2.projectPoints(verts_mm, cv2.Rodrigues(Gc[:3, :3])[0], Gc[:3, 3] * 1000, Kc, distc)
    hull = cv2.convexHull(p.reshape(-1, 2).astype(np.float32)).astype(np.int32)
    cv2.polylines(img, [hull], True, (0, 255, 0), 2, cv2.LINE_AA)
    LO.draw_axes(img, Gc[:3, :3], Gc[:3, 3] * 1000, Kc, distc, L=40, thick=2)
    cv2.putText(img, label, (15, 45), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 5, cv2.LINE_AA)
    cv2.putText(img, label, (15, 45), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (60, 255, 60), 2, cv2.LINE_AA)
    return img


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("clip", type=Path)
    ap.add_argument("--frames", default="0", help="'all' or comma list of frame indices")
    ap.add_argument("--methods", default=",".join(METHODS), help="comma list of run_pose.py methods")
    ap.add_argument("--params", type=Path, default=HERE / "params" / "engine_block.json")
    ap.add_argument("--no-icp", action="store_true", help="do not also refine ppf_voting / ppf_opencv with icp_opencv")
    ap.add_argument("--seg-weights", help="YOLO-seg / SAM weights for ppf_icp_pose_6d")
    ap.add_argument("--rerun", action="store_true", help="run frames that already have a result.json again")
    args = ap.parse_args()

    clip = args.clip.resolve()
    cal = json.loads((clip / "calibration.json").read_text())
    gt = json.loads((clip / "gt.json").read_text())
    G = np.asarray(gt["T_depth_from_object"])
    diameter = float(gt["model_diameter_m"])
    n = len(cal["frames"])
    frames = list(range(n)) if args.frames == "all" else [int(x) for x in args.frames.split(",")]
    scale = cal["depth_scale_m"]
    if abs(scale - 1e-3) > 1e-6:
        raise SystemExit(f"depth scale {scale} is not 1 mm; convert the depth before running run_pose.py")

    gz = G[2, 3]
    prm = json.loads(args.params.read_text())
    lo, hi = prm["point_cloud_ppf_ir"]["depth_min_m"], prm["point_cloud_ppf_ir"]["depth_max_m"]
    if not (lo + 0.07 < gz < hi - 0.07):
        print(f"WARNING: object is at {gz:.3f} m but params depth range is [{lo}, {hi}] m; it may be cut off")

    out_root = clip / "benchmark"
    out_root.mkdir(exist_ok=True)
    pts = model_points()
    verts_mm, tris = LO.load_cad(LO.JigConfig(gt["jig_config"]))
    ci = cal["color_intrinsics"]
    Kc = np.array([[ci["fx"], 0, ci["ppx"]], [0, ci["fy"], ci["ppy"]], [0, 0, 1.0]])
    distc = np.array(ci["coeffs"], dtype=np.float64)
    T_c_d = np.asarray(cal["T_color_from_depth"])
    env = dict(os.environ, PYTHONIOENCODING="utf-8")

    rows = []
    for f in frames:
        fd = out_root / f"frame_{f:06d}"
        fd.mkdir(exist_ok=True)
        res_path = fd / "result.json"
        if args.rerun or not res_path.exists():
            cmd = [sys.executable, str(HERE / "run_pose.py"), "--method", "all", "--mesh", str(MESH),
                   "--params", str(args.params), "--depth", str(clip / "depth" / f"{f:06d}.npy"), "--depth-units", "mm",
                   "--intrinsics", str(clip / "intrinsics_depth.json"),
                   "--ir-left", str(clip / "ir_left" / f"{f:06d}.png"), "--ir-right", str(clip / "ir_right" / f"{f:06d}.png"),
                   "--rgb", str(clip / "color" / f"{f:06d}.png"), "--out", str(res_path)]
            if not args.no_icp:
                cmd.append("--then-icp")
            if args.seg_weights:
                cmd += ["--seg-weights", args.seg_weights]
            print(f"frame {f}: running run_pose.py ...", flush=True)
            p = subprocess.run(cmd, cwd=HERE, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")
            (fd / "run_pose.log").write_text(p.stderr)
            if p.returncode != 0 or not res_path.exists():
                print(f"  run_pose.py failed (exit {p.returncode}); see {fd / 'run_pose.log'}")
                continue
        result = json.loads(res_path.read_text())
        wanted = set(args.methods.split(","))
        got = collect(result)
        color = cv2.imread(str(clip / "color" / f"{f:06d}.png"))
        for label, poses in got.items():
            if label.endswith("::note") or label.split("+")[0] not in wanted:
                continue
            note = got.get(label + "::note")
            t_s = result["methods"][label.split("+")[0]].get("time_s")
            if not poses:
                rows.append({"frame": f, "method": label, "n_poses": 0, "time_s": t_s, "note": note or "no pose"})
                cv2.imwrite(str(fd / f"{label}.png"), overlay(color, Kc, distc, T_c_d, G, None, verts_mm, tris, f"{label}: no pose"))
                continue
            sc = [score(np.asarray(p["T_camera_from_object"]), G, pts, diameter) for p in poses]
            best = int(np.argmin([s["add_mm"] for s in sc]))
            top = sc[0]
            rows.append({"frame": f, "method": label, "n_poses": len(poses), "time_s": t_s, "score": poses[0].get("score"),
                         "accepted": poses[0].get("accepted"), **{f"top_{k}": v for k, v in top.items()},
                         "best_add_mm": sc[best]["add_mm"], "best_index": best, "note": note})
            T0 = np.asarray(poses[0]["T_camera_from_object"])
            cv2.imwrite(str(fd / f"{label}.png"), overlay(color, Kc, distc, T_c_d, G, T0, verts_mm, tris,
                        f"{label}: t {top['t_err_mm']:.1f}mm  R {top['rot_err_deg']:.1f}deg  ADD {top['add_mm']:.1f}mm"))

    summary = {"clip": clip.name, "gt": "gt.json T_depth_from_object", "diameter_mm": diameter * 1000,
               "depth_bias_on_tags_mm": gt["checks_at_tag_gt"]["tag_plane_depth"]["median_mm"], "rows": rows}
    (out_root / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    keys = sorted({k for r in rows for k in r}, key=lambda k: (k not in ("frame", "method"), k))
    with open(out_root / "summary.csv", "w", newline="") as fp:
        w = csv.DictWriter(fp, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)

    print(f"\n{'frame':>5} {'method':<22} {'n':>2} {'t_err mm':>9} {'rot deg':>8} {'ADD mm':>8} {'ADD-S':>7} {'pass':>5} {'bestADD':>8} {'time s':>7}")
    for r in rows:
        if r["n_poses"]:
            print(f"{r['frame']:>5} {r['method']:<22} {r['n_poses']:>2} {r['top_t_err_mm']:>9.2f} {r['top_rot_err_deg']:>8.2f} "
                  f"{r['top_add_mm']:>8.2f} {r['top_adds_mm']:>7.2f} {str(r['top_add_pass_10pct']):>5} {r['best_add_mm']:>8.2f} "
                  f"{r['time_s'] if r['time_s'] is not None else '-':>7}")
        else:
            print(f"{r['frame']:>5} {r['method']:<22}  0  -- {str(r.get('note'))[:70]}")
    print(f"\nADD pass threshold = 10% of diameter = {diameter*100:.1f} mm.  wrote {out_root / 'summary.csv'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

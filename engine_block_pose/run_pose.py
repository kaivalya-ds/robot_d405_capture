#!/usr/bin/env python3
"""Standalone engine-block pose estimation: every IMP Vision method that works from the CAD mesh alone.

Methods (--method):
  point_cloud_ppf_ir  depth + IR pair: bin removal, PPF voting, depth refine, IR (stereo) refine, verification. The TVS application's method.
  ppf_voting          depth only: point_cloud_ppf_ir's PPF voting + verification, no IR refinement.
  ppf_opencv          OpenCV ppf_match_3d detector on the scene cloud (opencv-contrib), no ICP.
  icp_opencv          OpenCV ICP refining a start pose (--init-pose JSON, or chained: --then-icp after ppf_voting / ppf_opencv).
  ppf_icp_pose_6d     segmentation (YOLO-seg / SAM weights, --seg-weights) -> per-mask cloud -> OpenCV PPF -> ICP.
  all                 every method above that its inputs allow.

The mesh is NOT shipped: give --mesh <model_surface.stl> (millimetres, CAD origin = object frame).
Output: JSON on stdout (and --out), poses as T_camera_from_object 4x4 in metres in the depth camera's optical frame.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

UNITS = {"mm": 1e-3, "m": 1.0, "cm": 1e-2}


# ---------------------------------------------------------------- inputs

def load_array(path: str | None) -> np.ndarray | None:
    if not path:
        return None
    p = Path(path)
    if p.suffix == ".npy":
        return np.load(p)
    import cv2
    img = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise SystemExit(f"cannot read image {p}")
    return img


def depth_metres(raw: np.ndarray, units: str) -> np.ndarray:
    d = np.asarray(raw, dtype=np.float64) * UNITS[units]
    d[~np.isfinite(d) | (d <= 0)] = np.nan
    return d


def intrinsics(args: argparse.Namespace, shape: tuple[int, int]) -> dict:
    data = json.loads(Path(args.intrinsics).read_text()) if args.intrinsics else {}
    if "intrinsics" in data:                      # a capture.json-like wrapper
        data = data["intrinsics"]
    fx, fy = data.get("fx"), data.get("fy")
    cx, cy = data.get("cx", data.get("ppx")), data.get("cy", data.get("ppy"))
    if None in (fx, fy, cx, cy):
        raise SystemExit("intrinsics need fx, fy, cx (ppx), cy (ppy)")
    return {"fx": float(fx), "fy": float(fy), "ppx": float(cx), "ppy": float(cy), "width": int(data.get("width", shape[1])),
            "height": int(data.get("height", shape[0])), "ir_baseline_m": data.get("ir_baseline_m"), "T_depth_ir": data.get("T_depth_ir")}


def K_of(intr: dict) -> np.ndarray:
    return np.array([[intr["fx"], 0, intr["ppx"]], [0, intr["fy"], intr["ppy"]], [0, 0, 1]], dtype=np.float64)


# ---------------------------------------------------------------- small geometry helpers (as imp_vision.kit.poses)

def orthonormal(T: np.ndarray) -> np.ndarray:
    T = np.asarray(T, dtype=np.float64).copy()
    u, _, vt = np.linalg.svd(T[:3, :3])
    R = u @ vt
    if np.linalg.det(R) < 0:
        u[:, -1] *= -1
        R = u @ vt
    T[:3, :3] = R
    return T


def model_points(mesh_path: Path, metres_per_unit: float, count: int) -> tuple[np.ndarray, np.ndarray]:
    import trimesh
    mesh = trimesh.load(str(mesh_path), force="mesh")
    pts, faces = trimesh.sample.sample_surface(mesh, int(count), seed=7)
    nrm = np.asarray(mesh.face_normals[faces], dtype=np.float64)
    nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-12)
    return np.asarray(pts, dtype=np.float64) * metres_per_unit, nrm


def placed(pts: np.ndarray, T: np.ndarray) -> np.ndarray:
    return pts @ T[:3, :3].T + T[:3, 3]


def support(model_at: np.ndarray, observed: np.ndarray, dist: float, normals_at: np.ndarray | None = None) -> float:
    """Share of observed points within `dist` of the model surface (point-to-plane when normals are given)."""
    from scipy.spatial import cKDTree
    if len(observed) == 0 or len(model_at) == 0:
        return 0.0
    tree = cKDTree(model_at)
    d, i = tree.query(observed, k=1)
    if normals_at is None:
        return float(np.mean(d <= dist))
    plane = np.abs(np.einsum("ij,ij->i", observed - model_at[i], normals_at[i]))
    step = float(np.median(tree.query(model_at, k=2)[0][:, 1]))
    return float(np.mean((plane <= dist) & (d <= dist + step)))


def rms(model_at: np.ndarray, observed: np.ndarray, normals_at: np.ndarray) -> float | None:
    from scipy.spatial import cKDTree
    if len(observed) == 0:
        return None
    _, i = cKDTree(model_at).query(observed, k=1)
    plane = np.einsum("ij,ij->i", observed - model_at[i], normals_at[i])
    return float(np.sqrt(np.mean(plane ** 2)))


def scene_cloud(depth_m: np.ndarray, intr: dict, zmin: float, zmax: float, voxel: float, radius: float) -> tuple[np.ndarray, np.ndarray]:
    """Depth -> camera-frame cloud in [zmin, zmax], voxel-downsampled, normals facing the camera."""
    import open3d as o3d
    h, w = depth_m.shape
    v, u = np.mgrid[0:h, 0:w]
    z = depth_m
    ok = np.isfinite(z) & (z >= zmin) & (z <= zmax)
    x = (u[ok] - intr["ppx"]) * z[ok] / intr["fx"]
    y = (v[ok] - intr["ppy"]) * z[ok] / intr["fy"]
    pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(np.stack([x, y, z[ok]], axis=1)))
    if voxel > 0:
        pc = pc.voxel_down_sample(voxel)
    pc.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=radius, max_nn=30))
    pc.orient_normals_towards_camera_location(np.zeros(3))
    return np.asarray(pc.points), np.asarray(pc.normals)


def pose_out(T: np.ndarray, method: str, score: float | None, **extra) -> dict:
    T = orthonormal(T)
    return {"method": method, "T_camera_from_object": T.tolist(), "position_m": T[:3, 3].tolist(), "score": score, **extra}


# ---------------------------------------------------------------- methods

def run_point_cloud_ppf_ir(cfg: dict, mesh: Path, depth_raw: np.ndarray, units: str, intr: dict, ir_left, ir_right) -> dict:
    if ir_left is None or ir_right is None:
        return {"skipped": "point_cloud_ppf_ir needs --ir-left and --ir-right"}
    baseline = intr.get("ir_baseline_m")
    if not baseline:
        return {"skipped": "point_cloud_ppf_ir needs ir_baseline_m in the intrinsics JSON"}
    from imp_vision.providers.point_cloud_ppf_ir import runtime
    p = {k: v for k, v in cfg.items() if not k.startswith("_")}
    p["object_folder"] = str(mesh.parent)
    p["cad_file"] = mesh.name
    cam = {k: intr[k] for k in ("fx", "fy", "ppx", "ppy")}
    cam["resolution"] = {"width": intr["width"], "height": intr["height"]}
    p["camera_data"] = {"depth_intrinsics": cam, "ir_intrinsics": cam, "ir_baseline_m": float(baseline),
                        "T_depth_ir": intr.get("T_depth_ir") or np.eye(4).tolist()}
    depth = depth_metres(depth_raw, units)
    depth[np.isnan(depth)] = 0.0
    res = runtime.estimate_once(depth=depth, ir_left=np.asarray(ir_left, np.uint8), ir_right=np.asarray(ir_right, np.uint8),
                                timestamp_ns=time.time_ns(), sequence_id=0, params=p)
    poses = []
    for m in res.get("matches") or []:
        T = m.get("pose_matrix_depth_camera_from_object") or m.get("pose_matrix")
        if T is not None:
            poses.append(pose_out(np.asarray(T), "point_cloud_ppf_ir", m.get("confidence"),
                                  **{k: m.get(k) for k in ("depth_fit", "coverage") if k in m}))
    return {"poses": poses, "raw": {k: v for k, v in res.items() if k not in ("matches",)}}


def run_ppf_voting(cfg: dict, mesh: Path, mpu: float, depth_raw: np.ndarray, units: str, intr: dict) -> dict:
    from imp_vision.providers.point_cloud_ppf_ir import kit_model
    from imp_vision.providers.point_cloud_ppf_ir.core import acquire_ppf
    p = {k: v for k, v in cfg.items() if not k.startswith("_")}
    depth = depth_metres(depth_raw, units)
    out = []
    with kit_model.session({k: v for k, v in p.items() if k != "min_confidence"}):
        cad, compiled = kit_model.model(mesh, mpu)
        for c in acquire_ppf.detect(kit_model.frame(depth, K_of(intr)), compiled, cad, top_k=int(p["ppf_return_poses"])):
            if float(c.confidence) >= float(p.get("min_confidence", 0.0)):
                out.append(pose_out(np.asarray(c.T), "ppf_voting", float(c.confidence)))
    return {"poses": out}


def _ppf_detector_params(p: dict, mpu: float) -> dict:
    return {"mesh_units": "m", "mesh_scale": float(mpu), "ppf_model_sample_points": p["model_sample_points"],
            "ppf_relative_sampling_step": p["relative_sampling_step"], "ppf_relative_distance_step": p["relative_distance_step"],
            "ppf_num_angles": p["num_angles"], "ppf_search_position_threshold": p["search_position_threshold"],
            "ppf_search_rotation_threshold": p["search_rotation_threshold"], "ppf_weighted_clustering": p["weighted_clustering"],
            "ppf_scene_sample_step": p["scene_sample_step"], "ppf_scene_distance": p["scene_distance"], "ppf_max_hypotheses": p["max_hypotheses"],
            "ppf_min_vote_ratio": p["min_vote_ratio"], "ppf_min_votes": p["min_votes"], "ppf_orthonormalize_pose": True, "icp_enabled": False}


def run_ppf_opencv(cfg: dict, mesh: Path, mpu: float, depth_raw: np.ndarray, units: str, intr: dict) -> dict:
    import threading
    from imp_vision.providers.ppf_icp_pose_6d import runtime as ppf
    api = ppf._lookup_ppf_api()
    if api is None:
        return {"skipped": "OpenCV ppf_match_3d missing: install opencv-contrib-python"}
    p = cfg
    params = _ppf_detector_params(p, mpu)
    pts_m, nrm_m = model_points(mesh, mpu, p["model_sample_points"])
    model_pc = np.ascontiguousarray(np.concatenate([pts_m, nrm_m], axis=1), dtype=np.float32)
    detector = ppf._make_ppf_detector(api, params)
    detector.trainModel(model_pc)
    bundle = ppf.PpfModelBundle(detector=detector, model_pc=model_pc, mesh_path=mesh, mesh_units="m", mesh_scale=float(mpu),
                                cache_key=("standalone",), lock=threading.Lock())
    pts, nrm = scene_cloud(depth_metres(depth_raw, units), intr, p["scene_depth_min_m"], p["scene_depth_max_m"], p["scene_voxel_m"],
                           p["scene_normal_radius_m"])
    if len(pts) < p["min_points"]:
        return {"poses": [], "reason": f"scene cloud has {len(pts)} points"}
    scene = np.ascontiguousarray(np.concatenate([pts, nrm], axis=1), dtype=np.float32)
    hyp = ppf._run_ppf_icp(bundle=bundle, scene_pc=scene, params=params, stage_label="standalone")
    if hyp is None:
        return {"poses": []}
    T = orthonormal(np.asarray(hyp.pose_matrix))
    model_at = placed(pts_m, T)
    near = _near(pts, model_at, 0.01)
    score = support(model_at, pts[near], p["inlier_distance_m"], nrm_m @ T[:3, :3].T)
    return {"poses": [pose_out(T, "ppf_opencv", score, votes=float(hyp.votes) if hyp.votes is not None else None)]}


def _near(pts: np.ndarray, model_at: np.ndarray, dist: float) -> np.ndarray:
    from scipy.spatial import cKDTree
    d, _ = cKDTree(model_at).query(pts, k=1)
    return d <= dist


def run_icp_opencv(cfg: dict, mesh: Path, mpu: float, depth_raw: np.ndarray, units: str, intr: dict, starts: list[np.ndarray],
                   scene_cfg: dict) -> dict:
    from imp_vision.providers.ppf_icp_pose_6d import runtime as ppf
    if ppf._lookup_ppf_api() is None:
        return {"skipped": "OpenCV ppf_match_3d missing: install opencv-contrib-python"}
    if not starts:
        return {"skipped": "icp_opencv needs a start pose (--init-pose, or --then-icp)"}
    p = cfg
    params = {"icp_enabled": True, "icp_coarse_iterations": p["coarse_iterations"], "icp_coarse_rejection_scale": p["coarse_rejection_scale"],
              "icp_coarse_num_levels": p["coarse_levels"], "icp_coarse_tolerance": p["coarse_tolerance"], "icp_iterations": p["iterations"],
              "icp_tolerance": p["tolerance"], "icp_rejection_scale": p["rejection_scale"], "icp_num_levels": p["levels"],
              "icp_sample_type": p["sample_type"], "icp_num_max_corr": p["max_correspondences"], "icp_max_residual_m": 0.0}
    pts_m, nrm_m = model_points(mesh, mpu, p["model_sample_points"])
    model_pc = np.ascontiguousarray(np.concatenate([pts_m, nrm_m], axis=1), dtype=np.float32)
    all_pts, all_nrm = scene_cloud(depth_metres(depth_raw, units), intr, scene_cfg["scene_depth_min_m"], scene_cfg["scene_depth_max_m"],
                                   scene_cfg["scene_voxel_m"], scene_cfg["scene_normal_radius_m"])
    from scipy.spatial import cKDTree
    step = float(np.median(cKDTree(pts_m).query(pts_m, k=2)[0][:, 1]))
    out = []
    for i, T0 in enumerate(starts):
        T0 = orthonormal(T0)
        keep = _near(all_pts, placed(pts_m, T0), p["scene_crop_m"] + step)
        pts, nrm = all_pts[keep], all_nrm[keep]
        if len(pts) < p["min_points"]:
            out.append(pose_out(T0, "icp_opencv", None, accepted=False, reason=f"{len(pts)} scene points near the start pose"))
            continue
        # scene (partial view) registered ONTO the model, in the model frame at the start pose; pose = T0 D^-1
        inv = np.linalg.inv(T0)
        local = np.concatenate([pts @ inv[:3, :3].T + inv[:3, 3], nrm @ inv[:3, :3].T], axis=1)
        hyp = ppf.PpfPoseHypothesis(index=i, pose_matrix=np.eye(4, dtype=np.float32), votes=0.0, residual=None, angle=None)
        (done,) = ppf._refine_hypotheses_with_icp([hyp], model_pc=np.ascontiguousarray(local, dtype=np.float32),
                                                  scene_pc=np.ascontiguousarray(model_pc, dtype=np.float32), params=params)
        if not done.icp_applied:
            out.append(pose_out(T0, "icp_opencv", None, accepted=False, reason="icp did not converge"))
            continue
        T = orthonormal(T0 @ np.linalg.inv(np.asarray(done.pose_matrix, dtype=np.float64)))
        at, n_at = placed(pts_m, T), nrm_m @ T[:3, :3].T
        res = rms(at, pts, n_at)
        start = rms(placed(pts_m, T0), pts, nrm_m @ T0[:3, :3].T)
        score = support(at, pts, p["inlier_distance_m"], n_at)
        accepted = res is not None and res <= p["max_residual_m"] and score >= p["min_support"] and (start is None or res <= start)
        out.append(pose_out(T, "icp_opencv", score, accepted=bool(accepted), residual_m=res, start_residual_m=start))
    return {"poses": out}


def run_ppf_icp_pose_6d(cfg: dict, mesh: Path, rgb, depth_raw: np.ndarray, units: str, intr: dict, seg_weights: str | None) -> dict:
    if not seg_weights:
        return {"skipped": "ppf_icp_pose_6d needs segmentation weights for the engine block (--seg-weights); none exist in IMP today"}
    if rgb is None:
        return {"skipped": "ppf_icp_pose_6d needs --rgb"}
    from imp_vision.providers.ppf_icp_pose_6d import runtime as ppf
    p = {k: v for k, v in cfg.items() if not k.startswith("_")}
    p.update({"object_folder": str(mesh.parent), "segmentation_model_path": str(Path(seg_weights).resolve()),
              "depth_scale": UNITS[units], "intrinsics": {k: intr[k] for k in ("fx", "fy")} | {"cx": intr["ppx"], "cy": intr["ppy"],
                                                         "resolution": {"width": intr["width"], "height": intr["height"]}}})
    bgr = rgb if rgb.ndim == 3 else np.repeat(rgb[:, :, None], 3, axis=2)
    res = ppf.run_ppf_icp_pose_6d(bgr=bgr, depth=np.asarray(depth_raw), params=p, request_id="standalone")
    poses = []
    for m in res.get("matches") or []:
        T = m.get("pose_matrix") or m.get("pose_matrix_camera_from_object")
        if T is not None:
            poses.append(pose_out(np.asarray(T), "ppf_icp_pose_6d", m.get("score", m.get("confidence"))))
    return {"poses": poses, "raw": {k: v for k, v in res.items() if k != "matches"}}


# ---------------------------------------------------------------- main

METHODS = ["point_cloud_ppf_ir", "ppf_voting", "ppf_opencv", "icp_opencv", "ppf_icp_pose_6d"]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--method", default="all", choices=METHODS + ["all"])
    ap.add_argument("--mesh", required=True, help="engine block mesh (STL/PLY/OBJ); not shipped")
    ap.add_argument("--mesh-units", default=None, help="mm | m | cm (default: params mesh_units)")
    ap.add_argument("--params", default=str(HERE / "params" / "engine_block.json"))
    ap.add_argument("--depth", required=True, help="depth .npy or 16-bit .png")
    ap.add_argument("--depth-units", default="mm", choices=list(UNITS), help="units of the depth values (RealSense z16: mm)")
    ap.add_argument("--intrinsics", required=True, help="JSON with fx, fy, cx, cy [, width, height, ir_baseline_m, T_depth_ir]")
    ap.add_argument("--ir-left"), ap.add_argument("--ir-right"), ap.add_argument("--rgb")
    ap.add_argument("--init-pose", help="JSON 4x4 (or list of 4x4) start pose(s) for icp_opencv, metres, camera frame")
    ap.add_argument("--then-icp", action="store_true", help="refine ppf_voting / ppf_opencv poses with icp_opencv")
    ap.add_argument("--seg-weights", help="YOLO-seg / SAM weights for ppf_icp_pose_6d")
    ap.add_argument("--out", help="write the JSON result here too")
    args = ap.parse_args()

    mesh = Path(args.mesh).resolve()
    if not mesh.is_file():
        raise SystemExit(f"mesh not found: {mesh}")
    # The vendored code reads every file inside one data root: make it the mesh's folder; caches go to a temp folder.
    os.environ.setdefault("IMP_DATA_ROOT", str(mesh.parent))
    os.environ.setdefault("IMP_VISION_CACHE_DIR", str(Path(tempfile.gettempdir()) / "engine-block-pose-cache"))

    params = json.loads(Path(args.params).read_text())
    mpu = UNITS[args.mesh_units or params.get("mesh_units", "mm")]
    depth_raw = load_array(args.depth)
    if depth_raw.ndim == 3:
        depth_raw = depth_raw[..., 0]
    intr = intrinsics(args, depth_raw.shape[:2])
    ir_l, ir_r, rgb = load_array(args.ir_left), load_array(args.ir_right), load_array(args.rgb)
    starts = []
    if args.init_pose:
        v = np.asarray(json.loads(Path(args.init_pose).read_text()), dtype=np.float64)
        starts = [v] if v.ndim == 2 else list(v)

    todo = METHODS if args.method == "all" else [args.method]
    scene_cfg = params["ppf_opencv"]
    result: dict = {"mesh": mesh.name, "depth": Path(args.depth).name, "methods": {}}
    real_stdout, sys.stdout = sys.stdout, sys.stderr   # the vendored code prints progress; stdout stays JSON only
    for m in todo:
        t0 = time.perf_counter()
        try:
            if m == "point_cloud_ppf_ir":
                cfg = dict(params[m]); cfg.setdefault("cad_units", args.mesh_units or params.get("mesh_units", "mm"))
                r = run_point_cloud_ppf_ir(cfg, mesh, depth_raw, args.depth_units, intr, ir_l, ir_r)
            elif m == "ppf_voting":
                r = run_ppf_voting(params[m], mesh, mpu, depth_raw, args.depth_units, intr)
            elif m == "ppf_opencv":
                r = run_ppf_opencv(params[m], mesh, mpu, depth_raw, args.depth_units, intr)
            elif m == "icp_opencv":
                r = run_icp_opencv(params[m], mesh, mpu, depth_raw, args.depth_units, intr, starts, scene_cfg)
            else:
                r = run_ppf_icp_pose_6d(params[m], mesh, rgb, depth_raw, args.depth_units, intr, args.seg_weights)
            if args.then_icp and m in ("ppf_voting", "ppf_opencv") and r.get("poses"):
                r["refined"] = run_icp_opencv(params["icp_opencv"], mesh, mpu, depth_raw, args.depth_units, intr,
                                              [np.asarray(x["T_camera_from_object"]) for x in r["poses"]], scene_cfg)
        except Exception as exc:  # report and go on with the next method
            r = {"error": f"{type(exc).__name__}: {exc}"}
        r["time_s"] = round(time.perf_counter() - t0, 3)
        result["methods"][m] = r
    sys.stdout = real_stdout
    text = json.dumps(result, indent=2, default=lambda o: o.tolist() if isinstance(o, np.ndarray) else str(o))
    print(text)
    if args.out:
        Path(args.out).write_text(text + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())

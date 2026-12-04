"""Generic one-frame PPF -> depth ICP -> stereo-IR pose estimation."""

from __future__ import annotations

from imp_vision.runtime.legacy_param_keys import param as _param

try:  # POSIX file lock; Windows falls back to msvcrt (standalone-runner change)
    import fcntl

    def _lock_exclusive(stream) -> None:
        fcntl.flock(stream.fileno(), fcntl.LOCK_EX)
except ImportError:
    import msvcrt

    def _lock_exclusive(stream) -> None:
        stream.seek(0)
        while True:
            try:
                msvcrt.locking(stream.fileno(), msvcrt.LK_LOCK, 1)
                return
            except OSError:
                continue
import hashlib
import json
import os
import shutil
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from .core import acquire_ppf, cad, config as cfg, geometry, refine_depth, refine_ir, render
from .core.types import Frame
from . import bin_removal, filters
from imp_vision import paths as _paths
from imp_vision.adapters.object_library import object_name

SCHEMA_VERSION = 1
_RUNTIME_LOCK = threading.RLock()
_MEMORY_CACHE: dict[str, tuple[cad.CAD, Any, dict[str, Any]]] = {}

# Every supported tuning knob. Uppercase keys are the frozen core names;
# lowercase keys are the public task parameters.
KNOBS: dict[str, tuple[str, Any]] = {
    "model_spacing_m": ("MODEL_SPACING", 0.002),
    "model_normals_from_cad": ("MODEL_NORMALS_FROM_CAD", True),
    "normal_window_px": ("NORMAL_WINDOW_PX", 16),
    "normal_max_step_m": ("NORMAL_MAX_STEP_M", 0.004),
    "depth_edge_relative": ("DEPTH_EDGE_REL", 0.02),
    "ppf_model_voxel_m": ("M0_VOXEL", 0.002),
    "ppf_search_scale_m": ("M0_SEARCH_SCALE", 0.005),
    "ppf_normal_radius_m": ("M0_NORMAL_RADIUS", 0.010),
    "ppf_distance_step_ratio": ("M0_TAU", 0.04),
    "ppf_angle_bins": ("M0_ANGLE_BINS", 30),
    "ppf_max_distance_bins": ("M0_MAX_DIST_BINS", 64),
    "ppf_scene_step_scale": ("M0_SCENE_STEP_SCALE", 1.0),
    "ppf_normal_scale": ("M0_NORMAL_SCALE", 2.2),
    "ppf_normal_max_neighbors": ("M0_NORMAL_MAX_NN", 800),
    "ppf_max_references": ("M0_MAX_REFS", 400),
    "ppf_reference_chunk": ("M0_REF_CHUNK", 32),
    "ppf_reference_curvature": ("M0_REF_CURVATURE", True),
    "ppf_curvature_percentile": ("M0_CURVATURE_PERCENTILE", 70),
    "ppf_max_bucket": ("M0_MAX_BUCKET", 2000),
    "ppf_min_votes": ("M0_MIN_VOTES", 8),
    "ppf_peaks_per_reference": ("M0_PEAKS_PER_REF", 5),
    "ppf_peak_ratio": ("M0_PEAK_RATIO", 0.6),
    "ppf_cluster_distance_ratio": ("M0_CLUSTER_DIST", 0.1),
    "ppf_cluster_angle_deg": ("M0_CLUSTER_ANGLE_DEG", 15.0),
    "ppf_top_clusters": ("M0_TOP_CLUSTERS", 40),
    "ppf_verify_clusters": ("M0_VERIFY_CLUSTERS", 6),
    "ppf_verify_voxel_m": ("M0_VERIFY_VOXEL", 0.005),
    "ppf_verify_iterations": ("M0_VERIFY_ITERATIONS", 20),
    "ppf_sample_prevoxel_m": ("M0_SAMPLE_PREVOXEL", None),
    "ppf_organized_min_neighbors": ("M0_ORGANIZED_MIN_NEIGHBOURS", 12),
    "ppf_return_poses": ("M0_RETURN_POSES", 5),
    "freespace_tolerance_ratio": ("FREESPACE_TOL_K", 0.028),
    "freespace_tolerance_min_m": ("FREESPACE_TOL_MIN", 0.003),
    "boundary_ring_px": ("BOUNDARY_RING", 4),
    "hidden_point_removal": ("HIDDEN_POINT_REMOVAL", True),
    "hidden_point_radius_multiplier": ("HPR_RADIUS_MULT", 1000.0),
    "depth_refine_pixel_stride": ("R1_PIXEL_STRIDE", 2),
    "depth_refine_iterations": ("R1_ITERATIONS", 30),
    "depth_refine_trust_start_m": ("R1_TRUST_START_M", 0.030),
    "depth_refine_trust_end_m": ("R1_TRUST_END_M", 0.004),
    "depth_refine_trust_decay": ("R1_TRUST_DECAY", 0.80),
    "depth_refine_min_facing": ("R1_MIN_FACING", 0.15),
    "depth_refine_min_pixels": ("R1_MIN_PIXELS", 300),
    "depth_refine_huber_k": ("R1_HUBER_K", 1.5),
    "depth_refine_damping": ("R1_DAMPING", 1e-4),
    "depth_refine_max_step_m": ("R1_MAX_STEP_M", 0.03),
    "depth_refine_max_step_deg": ("R1_MAX_STEP_DEG", 5.0),
    "depth_refine_converged_mm": ("R1_CONVERGED_MM", 0.02),
    "depth_refine_levels": ("R1_LEVELS", 3),
    "ir_normalization_radius_px": ("R0_NORM_RADIUS", 4),
    "ir_normalization_epsilon": ("R0_NORM_EPS", 3.0),
    "ir_refine_pixel_stride": ("R0_PIXEL_STRIDE", 2),
    "ir_refine_iterations": ("R0_ITERATIONS", 12),
    "ir_refine_levels": ("R0_LEVELS", 1),
    "ir_refine_min_facing": ("R0_MIN_FACING", 0.15),
    "ir_refine_min_gradient": ("R0_MIN_GRAD", 0.01),
    "ir_refine_min_pixels": ("R0_MIN_PIXELS", 500),
    "ir_refine_huber_k": ("R0_HUBER", 1.5),
    "ir_refine_damping": ("R0_DAMPING", 1e-3),
    "ir_refine_max_step_m": ("R0_MAX_STEP", 0.02),
    "ir_refine_converged_mm": ("R0_CONVERGED_MM", 0.002),
}

# Only these knobs alter the model-side sampled surface or PPF table.
PREPROCESS_KEYS = {
    "model_spacing_m", "model_normals_from_cad", "ppf_model_voxel_m",
    "ppf_normal_radius_m",
    "ppf_distance_step_ratio", "ppf_angle_bins", "ppf_max_distance_bins",
    "ppf_normal_scale", "ppf_normal_max_neighbors", "ppf_sample_prevoxel_m",
}


def _apply_knobs(params: dict[str, Any]) -> None:
    for public, (internal, default) in KNOBS.items():
        value = params.get(public, default)
        if default is None:
            value = None if value in (None, "", 0, 0.0) else float(value)
        elif isinstance(default, bool):
            value = bool(value)
        elif isinstance(default, int):
            value = int(value)
        elif isinstance(default, float):
            value = float(value)
        setattr(cfg, internal, value)
    cfg.MIN_DEPTH = float(params.get("depth_min_m", 0.07))
    cfg.MAX_DEPTH = float(params.get("depth_max_m", 0.40))
    cfg.ACCEPT_CONFIDENCE = float(params.get("accept_confidence", 0.10))


def _resolve_object_folder(raw: Any) -> Path:
    if not str(raw or "").strip():
        raise ValueError("point_cloud_ppf_ir_object_folder_required")
    folder = _paths.resolve_data_path(raw, code="point_cloud_ppf_ir_object_folder_not_found")
    if not folder.is_dir():
        raise _paths.DataPathError("point_cloud_ppf_ir_object_folder_not_found", raw, _paths.data_root())
    return folder


def _resolve_cad(object_folder: Path, raw: Any) -> Path:
    if str(raw or "").strip():
        candidate = _paths.resolve_data_path(
            raw, code="point_cloud_ppf_ir_cad_file_not_found", base=object_folder
        )
        if candidate.is_file() and candidate.suffix.lower() in {".stl", ".step", ".stp"}:
            return candidate
        raise FileNotFoundError("point_cloud_ppf_ir_cad_file_not_found")
    preferred = [object_folder / "model_surface.stl", object_folder / f"{object_name(object_folder)}.stl"]
    for path in preferred:
        if path.is_file():
            return path.resolve()
    found = sorted(
        (p for p in object_folder.iterdir() if p.is_file() and p.suffix.lower() in {".stl", ".step", ".stp"}),
        key=lambda p: ({".stl": 0, ".step": 1, ".stp": 1}[p.suffix.lower()], p.name.lower()),
    )
    if not found:
        raise FileNotFoundError("point_cloud_ppf_ir_cad_file_not_found")
    return found[0].resolve()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _preprocess_spec(params: dict[str, Any], cad_path: Path) -> dict[str, Any]:
    units = str(params.get("cad_units", "auto")).strip().lower()
    if units not in {"auto", "mm", "m"}:
        raise ValueError("point_cloud_ppf_ir_invalid_cad_units")
    return {
        "schema": SCHEMA_VERSION,
        "source_sha256": _sha256_file(cad_path),
        "cad_units": units,
        "cad_scale": float(params.get("cad_scale", 1.0)),
        "step_mesh_min": float(params.get("step_mesh_min", 0.3)),
        "step_mesh_max": float(params.get("step_mesh_max", 1.5)),
        "step_curvature_points": int(params.get("step_curvature_points", 12)),
        "knobs": {key: params.get(key, KNOBS[key][1]) for key in sorted(PREPROCESS_KEYS)},
    }


def _infer_units_to_m(mesh: Any, requested: str) -> float:
    if requested == "mm":
        return 0.001
    if requested == "m":
        return 1.0
    vertices = np.asarray(mesh.vertices)
    if not len(vertices):
        raise ValueError("point_cloud_ppf_ir_empty_cad_mesh")
    span = float(np.max(np.ptp(vertices, axis=0)))
    if span > 10.0:
        return 0.001
    if span < 0.005:
        raise ValueError("point_cloud_ppf_ir_ambiguous_cad_units")
    return 1.0


def _step_to_stl(source: Path, destination: Path, params: dict[str, Any]) -> None:
    try:
        import gmsh
    except ImportError as exc:
        raise ModuleNotFoundError("point_cloud_ppf_ir_gmsh_required_for_step") from exc
    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.option.setNumber("Mesh.Binary", 1)
        gmsh.model.occ.importShapes(str(source))
        gmsh.model.occ.synchronize()
        gmsh.option.setNumber("Mesh.MeshSizeMin", float(params.get("step_mesh_min", 0.3)))
        gmsh.option.setNumber("Mesh.MeshSizeMax", float(params.get("step_mesh_max", 1.5)))
        gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", int(params.get("step_curvature_points", 12)))
        gmsh.option.setNumber("Mesh.Algorithm", 6)
        gmsh.model.mesh.generate(2)
        gmsh.write(str(destination))
    finally:
        gmsh.finalize()


def _adopt_library_bundle(candidates: list[Path], bundle_dir: Path, cache_root: Path, key: str) -> None:
    """Copy the first complete bundle of `candidates` (a manifest.json of this key) into the cache as `bundle_dir`, atomically; nothing when none is."""
    for found in candidates:
        if not (found / "manifest.json").is_file():
            continue
        temp_dir = Path(tempfile.mkdtemp(prefix=f".{key}-", dir=cache_root))
        try:
            shutil.copytree(found, temp_dir, dirs_exist_ok=True)
            os.replace(temp_dir, bundle_dir)
        except Exception:
            shutil.rmtree(temp_dir, ignore_errors=True)
            raise
        return


def _build_or_load(params: dict[str, Any]) -> tuple[cad.CAD, Any, dict[str, Any]]:
    import open3d as o3d

    object_folder = _resolve_object_folder(params.get("object_folder"))
    source = _resolve_cad(object_folder, params.get("cad_file"))
    spec = _preprocess_spec(params, source)
    key = hashlib.sha256(json.dumps(spec, sort_keys=True, separators=(",", ":")).encode()).hexdigest()[:20]
    cache_name = Path(str(params.get("cache_dir_name", "vision_cache")))
    if cache_name.is_absolute() or ".." in cache_name.parts:
        raise ValueError("point_cloud_ppf_ir_invalid_cache_dir_name")
    # New bundles are written to Vision's writable cache (imp_vision.paths.cache_dir), never into the library tree, which a service may only read
    # (r3-vision-3). A bundle an earlier version left inside the object folder (per-module or flat layout) is still read: it is copied into the
    # cache once, because loading it writes its sampled-surface and PPF tables beside it.
    cache_root = _paths.cache_dir("point_cloud_ppf_ir")
    bundle_dir = cache_root / key
    library_bundles = [object_folder / "vision" / "point_cloud_ppf_ir" / cache_name / "point_cloud_ppf_ir" / key,
                       object_folder / cache_name / "point_cloud_ppf_ir" / key]
    memory_key = str(bundle_dir)
    if memory_key in _MEMORY_CACHE:
        model, compiled, cached_manifest = _MEMORY_CACHE[memory_key]
        return model, compiled, {
            **cached_manifest, "cache_hit": True, "cache_level": "memory"
        }

    cache_root.mkdir(parents=True, exist_ok=True)
    lock_path = cache_root / f"{key}.lock"
    with lock_path.open("a+b") as lock_stream:
        _lock_exclusive(lock_stream)
        manifest_path = bundle_dir / "manifest.json"
        if not manifest_path.is_file():
            _adopt_library_bundle(library_bundles, bundle_dir, cache_root, key)
        cache_hit = manifest_path.is_file()
        if not cache_hit:
            temp_dir = Path(tempfile.mkdtemp(prefix=f".{key}-", dir=cache_root))
            try:
                source_stl = temp_dir / "source.stl"
                if source.suffix.lower() in {".step", ".stp"}:
                    _step_to_stl(source, source_stl, params)
                else:
                    shutil.copy2(source, source_stl)
                mesh = o3d.io.read_triangle_mesh(str(source_stl))
                if len(mesh.vertices) == 0 or len(mesh.triangles) == 0:
                    raise ValueError("point_cloud_ppf_ir_empty_cad_mesh")
                unit_scale = _infer_units_to_m(mesh, spec["cad_units"]) * spec["cad_scale"]
                mesh.scale(unit_scale, center=(0.0, 0.0, 0.0))
                mesh.compute_vertex_normals()
                metric_stl = temp_dir / "model_surface_m.stl"
                if not o3d.io.write_triangle_mesh(str(metric_stl), mesh):
                    raise RuntimeError("point_cloud_ppf_ir_metric_mesh_write_failed")
                manifest = {
                    "schema_version": SCHEMA_VERSION,
                    "cache_key": key,
                    "source_cad": str(source),
                    "source_sha256": spec["source_sha256"],
                    "source_units_to_m": unit_scale,
                    "preprocessing": spec,
                    "pose_convention": "T_depth_camera_from_object",
                    "created_ns": time.time_ns(),
                }
                (temp_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
                os.replace(temp_dir, bundle_dir)
            except Exception:
                shutil.rmtree(temp_dir, ignore_errors=True)
                raise

        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        _apply_knobs(params)
        cfg.CAD_STL = bundle_dir / "model_surface_m.stl"
        cfg.CAD_UNITS_TO_M = 1.0
        cfg.CACHE_DIR = bundle_dir
        cad._loaded = None
        model = cad.load()
        compiled = acquire_ppf.compile(model)
        manifest["cache_hit"] = cache_hit
        manifest["cache_level"] = "disk" if cache_hit else "built"
        manifest["bundle_dir"] = str(bundle_dir)
        manifest["surface_points"] = int(len(model.points))
        manifest["ppf_model_points"] = int(len(compiled.payload.points))
        manifest["ppf_pairs"] = int(len(compiled.payload.index))
        _MEMORY_CACHE[memory_key] = (model, compiled, manifest)
        return _MEMORY_CACHE[memory_key]


def _intrinsics(raw: Any, shape: tuple[int, int], error: str) -> dict[str, Any]:
    value = dict(raw) if isinstance(raw, dict) else {}
    resolution = value.get("resolution") if isinstance(value.get("resolution"), dict) else {}
    result = {
        "fx": value.get("fx"), "fy": value.get("fy"),
        "ppx": value.get("ppx", value.get("cx")),
        "ppy": value.get("ppy", value.get("cy")),
        "width": int(resolution.get("width", shape[1])),
        "height": int(resolution.get("height", shape[0])),
    }
    if any(result[key] is None for key in ("fx", "fy", "ppx", "ppy")):
        raise ValueError(error)
    if (result["height"], result["width"]) != shape:
        raise ValueError(f"{error}_resolution_mismatch")
    return {key: float(value) if key not in {"width", "height"} else value for key, value in result.items()}


def _mask_outside_bin(depth_array: np.ndarray, depth_intr: dict[str, Any], params: dict[str, Any]) -> None:
    """Zero out (set NaN) every depth pixel outside the bin's 3D interior.

    PPF votes on whatever survives into the scene cloud; a table edge, the
    mount plate or a neighbouring fixture in frame can out-vote the real part.
    The orchestrator resolves the bin's eight box corners (base frame, floor
    to rim) and T_base_cam once per capture -- this projects them into the
    depth camera frame and rejects any pixel whose back-projected point falls
    outside that box, in place, before the frozen PPF core ever sees it.

    Absent inputs (no bin geometry, no hand-eye edge) leave depth_array
    untouched: the crop is a precision improvement, not a correctness
    requirement of estimation.
    """
    corners_base = _param(params, "container_box_corners_base_m")
    cam_pose = params.get("base_cam_pose")
    if not corners_base or not cam_pose:
        return
    try:
        position = np.asarray(cam_pose["position_m"], dtype=np.float64)
        quat_xyzw = np.asarray(cam_pose["quaternion_xyzw"], dtype=np.float64)
        corners = np.asarray(corners_base, dtype=np.float64)
    except (KeyError, TypeError, ValueError):
        return
    if corners.shape != (8, 3) or position.shape != (3,) or quat_xyzw.shape != (4,):
        return
    x, y, z, w = quat_xyzw
    rotation = np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])
    # T_base_cam rotates/translates camera -> base; points need the inverse.
    corners_cam = (corners - position) @ rotation
    box_min = corners_cam.min(axis=0)
    box_max = corners_cam.max(axis=0)
    if np.any(box_max <= box_min):
        return

    height, width = depth_array.shape
    us, vs = np.meshgrid(np.arange(width, dtype=np.float64), np.arange(height, dtype=np.float64))
    z_cam = depth_array
    x_cam = (us - depth_intr["ppx"]) * z_cam / depth_intr["fx"]
    y_cam = (vs - depth_intr["ppy"]) * z_cam / depth_intr["fy"]
    inside = (
        np.isfinite(z_cam)
        & (x_cam >= box_min[0]) & (x_cam <= box_max[0])
        & (y_cam >= box_min[1]) & (y_cam <= box_max[1])
        & (z_cam >= box_min[2]) & (z_cam <= box_max[2])
    )
    depth_array[~inside] = np.nan


def prewarm(params: dict[str, Any]) -> dict[str, Any]:
    with _RUNTIME_LOCK:
        _apply_knobs(params)
        _, _, manifest = _build_or_load(params)
        return {"valid": True, "prepared": True, **manifest}


def _cache_summary(manifest: dict[str, Any]) -> dict[str, Any]:
    return {
        key: manifest.get(key)
        for key in (
            "cache_key", "cache_hit", "cache_level", "bundle_dir",
            "source_cad", "source_sha256", "surface_points",
            "ppf_model_points", "ppf_pairs",
        )
    }


def estimate_once(*, depth: np.ndarray, ir_left: np.ndarray, ir_right: np.ndarray,
                  timestamp_ns: int, sequence_id: int, params: dict[str, Any]) -> dict[str, Any]:
    with _RUNTIME_LOCK:
        started = time.perf_counter()
        _apply_knobs(params)
        model, compiled, manifest = _build_or_load(params)
        cfg.CAD_STL = Path(manifest["bundle_dir"]) / "model_surface_m.stl"     # a memory-cache hit does not set it
        camera_data = params.get("camera_data") if isinstance(params.get("camera_data"), dict) else {}
        depth_array = np.asarray(depth, dtype=np.float64).copy()
        if np.issubdtype(np.asarray(depth).dtype, np.integer):
            depth_array *= float(params.get("depth_scale", camera_data.get("depth_scale_m_per_unit", 0.001)))
        camera_intr = camera_data.get("depth_intrinsics") or camera_data.get("intrinsics")
        if bool(params.get("bin_removal", True)):
            # Planes larger than the part can be (bin floor and walls, table) are deleted before the pose search.
            depth_array, _, _ = bin_removal.remove_bin(
                depth_array, _intrinsics(camera_intr, depth_array.shape, "point_cloud_ppf_ir_depth_intrinsics_missing"),
                float(np.max(model.extent_mm)) * 1e-3, max_depth_m=cfg.MAX_DEPTH,
                **{key: type(default)(params.get(f"bin_{name}", default)) for key, name, default in (
                    (k, k_name, bin_removal.DEFAULTS[f"bin_{k_name}"]) for k, k_name in (
                        ("tolerance_m", "plane_tolerance_m"), ("extent_factor", "patch_extent_factor"),
                        ("max_planes", "max_planes"), ("min_patch_px", "min_patch_px")))})
        # The depth-fit gate reads this: not cut by the near limit or the crop, so see-through pixels stay visible.
        raw_depth = np.where(np.isfinite(depth_array) & (depth_array > 0), depth_array, np.nan)
        valid_depth = np.isfinite(depth_array) & (depth_array >= cfg.MIN_DEPTH) & (depth_array <= cfg.MAX_DEPTH)
        depth_array[~valid_depth] = np.nan
        if not valid_depth.any():
            raise ValueError("point_cloud_ppf_ir_depth_empty")
        left = np.asarray(ir_left, dtype=np.uint8)
        right = np.asarray(ir_right, dtype=np.uint8)
        if left.ndim != 2 or right.shape != left.shape:
            raise ValueError("point_cloud_ppf_ir_invalid_ir_pair")
        depth_intr = _intrinsics(camera_data.get("depth_intrinsics") or camera_data.get("intrinsics"), depth_array.shape, "point_cloud_ppf_ir_depth_intrinsics_missing")
        ir_intr = _intrinsics(camera_data.get("ir_intrinsics") or camera_data.get("depth_intrinsics"), left.shape, "point_cloud_ppf_ir_ir_intrinsics_missing")
        _mask_outside_bin(depth_array, depth_intr, params)
        transform = np.asarray(camera_data.get("T_depth_ir", np.eye(4)), dtype=np.float64)
        if transform.shape != (4, 4):
            raise ValueError("point_cloud_ppf_ir_invalid_depth_ir_extrinsic")
        baseline = float(camera_data.get("ir_baseline_m", params.get("ir_baseline_m", 0.0)))
        if baseline <= 0.0:
            raise ValueError("point_cloud_ppf_ir_ir_baseline_missing")
        def make_frame(depth_m: np.ndarray) -> Frame:
            return Frame(
                frame_number=int(sequence_id), camera_timestamp_ns=int(timestamp_ns),
                host_recv_ns=time.time_ns(), depth=depth_m, ir_left=left,
                ir_right=right, depth_intr=depth_intr, ir_intr=ir_intr,
                T_depth_ir=transform, baseline_m=baseline,
            )

        frame = make_frame(depth_array)
        stages = {"ppf": 0.0, "depth_refine": 0.0, "ir_refine": 0.0, "verify": 0.0}
        stage = time.perf_counter()
        segmented = bool(params.get("segment_regions", False))
        if segmented:
            masks, _ = filters._segment_regions(depth_array, depth_intr, float(model.diameter), params,
                                                np.asarray(model.extent_mm, dtype=float) * 1e-3)
            # One region is about one part: a small reference and verification budget per region.
            cfg.M0_MAX_REFS = int(params.get("region_max_references", 150))
            cfg.M0_VERIFY_CLUSTERS = int(params.get("region_verify_clusters", 3))
            cfg.M0_TOP_CLUSTERS = int(params.get("region_top_clusters", 6))
            frames = [make_frame(np.where(mask, depth_array, np.nan)) for mask in masks]
            workers = max(1, int(params.get("region_workers", min(6, os.cpu_count() or 1))))
            with ThreadPoolExecutor(max_workers=workers) as pool:
                detected = list(pool.map(lambda f: acquire_ppf.detect(f, compiled, model), frames))
        else:
            frames, detected = [frame], [acquire_ppf.detect(frame, compiled, model)]
        stages["ppf"] = (time.perf_counter() - stage) * 1000.0
        if not any(detected):
            # Nothing in a measured scene votes for the model: a valid measurement with no match. Every later refusal is a rejection.
            return {"valid": True, "matches": [], "match_count": 0, "reason": "no_hypothesis",
                    "cache": _cache_summary(manifest), "stages_ms": stages, "total_ms": (time.perf_counter() - started) * 1000.0}
        threshold = cfg.ACCEPT_CONFIDENCE
        min_coarse = float(params.get("region_min_coarse_confidence", 0.35)) if segmented else 0.0
        min_fit = float(params.get("min_depth_fit", 0.6))
        max_see_through = float(params.get("max_see_through", 0.15))
        budget = float(params.get("max_total_time_s", 30.0) or 0.0)
        max_instances = max(1, int(params.get("max_instances", 1)))
        separation = float(params.get("instance_min_separation_m", 0.0) or 0.0) or 0.5 * float(model.diameter)
        accepted: list[dict[str, Any]] = []
        # The refusal reported when nothing passes is the one of the hypothesis that got furthest.
        furthest: tuple[int, str, str, dict[str, Any]] = (-1, "confidence_rejected", "", {})

        def refuse(rank: int, code: str, reason: str = "", details: dict[str, Any] | None = None) -> None:
            nonlocal furthest
            if rank > furthest[0]:
                furthest = (rank, code, reason, details or {})

        attempted = 0
        for region_frame, hypotheses in zip(frames, detected):
            for index, coarse in enumerate(hypotheses):
                if attempted and budget > 0.0 and time.perf_counter() - started > budget:
                    break
                if coarse.confidence < min_coarse:
                    refuse(0, "confidence_rejected", "region_min_coarse_confidence")
                    continue
                attempted += 1
                stage = time.perf_counter()
                depth_pose = refine_depth.refine(region_frame, model, coarse.T)
                stages["depth_refine"] += (time.perf_counter() - stage) * 1000.0
                if not depth_pose.supported:
                    refuse(1, "depth_refine_failed", depth_pose.reason)
                    continue
                stage = time.perf_counter()
                ir_pose = refine_ir.refine(region_frame, model, depth_pose.T)
                stages["ir_refine"] += (time.perf_counter() - stage) * 1000.0
                if not ir_pose.supported:
                    refuse(2, "ir_refine_failed", ir_pose.reason)
                    continue
                pose = np.asarray(ir_pose.T, dtype=np.float64)
                stage = time.perf_counter()
                confidence, cover, boundary = render.verify(model, pose, frame)
                diagnostics = {
                    "confidence": float(confidence), "coverage": float(cover),
                    "boundary": float(boundary), "accept_confidence": threshold,
                    "coarse_confidence": float(coarse.confidence),
                    "runner_up_confidence": float(hypotheses[index + 1].confidence) if index + 1 < len(hypotheses) else 0.0,
                }
                if confidence < threshold:
                    stages["verify"] += (time.perf_counter() - stage) * 1000.0
                    refuse(3, "confidence_rejected", details=diagnostics)
                    continue
                if bool(params.get("depth_fit_enabled", True)):
                    fit = filters._depth_fit(pose, raw_depth, depth_intr, float(params.get("depth_fit_inlier_m", 0.005)),
                                             float(params.get("depth_fit_see_through_m", 0.010)))
                    diagnostics.update(depth_fit=fit["fit"], see_through=fit["see_through"])
                    if fit["fit"] < min_fit or fit["see_through"] > max_see_through:
                        stages["verify"] += (time.perf_counter() - stage) * 1000.0
                        refuse(4, "depth_fit_rejected", details=diagnostics)
                        continue
                stages["verify"] += (time.perf_counter() - stage) * 1000.0
                accepted.append({"pose": pose, "diagnostics": diagnostics})
        total_ms = (time.perf_counter() - started) * 1000.0
        if not accepted:
            _, code, reason, details = furthest
            result = _rejected(code, stages, started, manifest, reason)
            result["details"].update(details)
            return result
        object_id = str(params.get("object_id") or Path(str(params.get("object_folder"))).name)
        matches: list[dict[str, Any]] = []
        for item in sorted(accepted, key=lambda a: (a["diagnostics"]["confidence"], a["diagnostics"].get("depth_fit", 0.0)), reverse=True):
            pose = item["pose"]
            if any(np.linalg.norm(pose[:3, 3] - np.asarray(m["center_xyz_m"])) < separation for m in matches):
                continue
            quaternion_wxyz = geometry.quat_wxyz(pose[:3, :3])
            quaternion_xyzw = [float(quaternion_wxyz[1]), float(quaternion_wxyz[2]),
                               float(quaternion_wxyz[3]), float(quaternion_wxyz[0])]
            matches.append({
                "object_id": object_id, "pose_matrix": pose.tolist(),
                "score": item["diagnostics"]["confidence"], "method": "render_verify_confidence",
                "center_xyz_m": pose[:3, 3].astype(float).tolist(),
                "pose_origin_xyz_m": pose[:3, 3].astype(float).tolist(),
                "quaternion_xyzw": quaternion_xyzw, "pose_quat_xyzw": quaternion_xyzw,
                "pose_convention": "T_depth_camera_from_object",
                **item["diagnostics"], "stages_ms": stages, "total_ms": total_ms,
            })
            if len(matches) >= max_instances:
                break
        return {"valid": True, "matches": matches, "match_count": len(matches),
                "model_name": "point_cloud(ppf+ir)", "object_folder": str(_resolve_object_folder(params.get("object_folder"))),
                "cache": _cache_summary(manifest), "stages_ms": stages, "total_ms": total_ms}


def _rejected(code: str, stages: dict[str, float], started: float, manifest: dict[str, Any], detail: str = "") -> dict[str, Any]:
    details: dict[str, Any] = {"stages_ms": stages, "total_ms": (time.perf_counter() - started) * 1000.0, "cache": _cache_summary(manifest)}
    if detail:
        details["reason"] = detail
    return {"valid": False, "matches": [], "terminal": True,
            "error": f"point_cloud_ppf_ir_{code}", "details": details}

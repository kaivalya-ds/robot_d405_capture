"""Neutral capture, segmentation, geometry and diagnostic helpers shared by retained estimators (no application vocabulary: R12)."""
from __future__ import annotations
import json
import math
import os
import shutil
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Optional
import cv2
import numpy as np
from imp_vision import paths as _paths
from imp_vision.adapters.object_library import object_name
from imp_vision.paths import DATA_ROOT, MODELS_DIR, REPO_ROOT, THIRD_PARTY_DIR

_YOLO_CACHE_LOCK = threading.Lock()
_YOLO_MODELS: dict[str, Any] = {}
_YOLO_INFER_LOCK = threading.Lock()
_SAM_CACHE_LOCK = threading.Lock()
_SAM_MODELS: dict[str, Any] = {}
_SAM_INFER_LOCK = threading.Lock()
_MESH_ANNOTATION_CACHE_LOCK = threading.Lock()
_MESH_ANNOTATION_CACHE: dict[tuple[str, str, float], dict[str, Any]] = {}
DEFAULT_OUTPUT_ROOT = DATA_ROOT / "vision" / "common"

def _runtime_log(request_id: str | None, message: str) -> None:
    print(f"[vision:{request_id}] {message}", flush=True)

def _scaled_rgb_mask_dilation_px(
    image_shape: tuple[int, int] | tuple[int, int, int],
    base_pixels: float = 5.0,
    reference_width: float = 1280.0,
    reference_height: float = 720.0,
) -> int:
    if not image_shape or len(image_shape) < 2:
        return max(0, int(round(base_pixels)))
    height = max(1.0, float(image_shape[0]))
    width = max(1.0, float(image_shape[1]))
    scale_x = width / max(1.0, float(reference_width))
    scale_y = height / max(1.0, float(reference_height))
    scale = math.sqrt(max(1e-8, scale_x * scale_y))
    return max(0, int(round(float(base_pixels) * scale)))


def _coerce_float(value: Any, default: float | None = None) -> float | None:
    try:
        if value is None or value == "":
            return default
        num = float(value)
        if not math.isfinite(num):
            return default
        return num
    except (TypeError, ValueError):
        return default


@dataclass(frozen=True)
class ResolvedObjectAssets:
    object_folder: Path
    label: str
    mesh_path: Path
    segmentation_model_path: Path


def _safe_slug(raw: str) -> str:
    value = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in str(raw))
    return value or "object"


def _clean_path_string(raw_path: str | Path | None) -> str:
    value = str(raw_path or "").strip()
    if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
        value = value[1:-1].strip()
    return value


def resolve_data_output_path(raw_path: str | Path) -> Path:
    """A path the service writes (timing log, debug output); relative paths land under the configured data root."""
    return _paths.data_output_path(raw_path)


def _resolve_named_file(
    folder: Path,
    base_names: list[str],
    extensions: list[str],
    subdirs: tuple[str, ...] = (),
) -> Optional[Path]:
    # subdirs is checked after the flat folder so an object not yet moved into
    # the per-module layout (vision/<module>/...) still resolves.
    search_dirs = (folder, *(folder / subdir for subdir in subdirs))
    for search_dir in search_dirs:
        for base_name in base_names:
            for ext in extensions:
                candidate = search_dir / f"{base_name}{ext}"
                if candidate.exists():
                    return candidate
    for search_dir in search_dirs:
        for ext in extensions:
            matches = sorted(search_dir.glob(f"*{ext}"))
            if len(matches) == 1:
                return matches[0]
    return None


def _load_object_runtime_config(object_folder: Path) -> dict[str, Any]:
    config_path = object_folder / "object.json"
    if not config_path.exists():
        return {}
    try:
        loaded = json.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"vision_object_config_invalid: {exc}") from exc
    return loaded if isinstance(loaded, dict) else {}


def resolve_object_assets(
    raw_object_folder: str | Path,
    *,
    data_root: Path | None = None,
    label_override: str | None = None,
    segmentation_model_override: str | Path | None = None,
    mesh_extension_priority: Optional[list[str]] = None,
) -> ResolvedObjectAssets:
    """The object's folder, mesh and segmentation model, all inside the configured data root (or `data_root`).

    Relative names resolve against the root, then against the object folder; nothing is read from the workspace data/
    folder, the current directory or any other root. A missing file is a typed DataPathError naming what is missing.
    """
    object_folder = _paths.resolve_data_path(raw_object_folder, code="vision_object_folder_not_found", root=data_root)
    if not object_folder.is_dir():
        raise NotADirectoryError("vision_object_folder_invalid")

    folder_name = object_name(object_folder)
    label = str(label_override or folder_name).strip() or folder_name
    object_config = _load_object_runtime_config(object_folder)
    mesh_priority = mesh_extension_priority or [".glb", ".obj", ".stl"]
    mesh_priority = [ext if ext.startswith(".") else f".{ext}" for ext in mesh_priority]

    mesh_override = _clean_path_string(object_config.get("mesh_path"))
    if mesh_override:
        mesh_path = _paths.resolve_data_path(
            mesh_override, code="vision_mesh_missing", base=object_folder, root=data_root
        )
    else:
        mesh_path = _resolve_named_file(
            object_folder,
            base_names=["object", folder_name],
            extensions=mesh_priority,
        )
        if mesh_path is None:
            raise FileNotFoundError("vision_mesh_missing")

    segmentation_override = segmentation_model_override
    if segmentation_override in (None, ""):
        config_segmentation_path = _clean_path_string(object_config.get("segmentation_model_path"))
        if config_segmentation_path:
            segmentation_override = config_segmentation_path

    if segmentation_override not in (None, ""):
        seg_model_path = _paths.resolve_data_path(
            segmentation_override, code="vision_segmentation_model_missing", base=object_folder, root=data_root
        )
    else:
        seg_model_path = _resolve_named_file(
            object_folder,
            base_names=["object", folder_name],
            extensions=[".pt"],
            subdirs=(),
        )
        if seg_model_path is None:
            raise FileNotFoundError("vision_segmentation_model_missing")

    return ResolvedObjectAssets(
        object_folder=object_folder,
        label=label,
        mesh_path=mesh_path,
        segmentation_model_path=seg_model_path,
    )


def normalize_depth_map(depth: np.ndarray | None, depth_scale: float) -> np.ndarray | None:
    if depth is None:
        return None
    depth_m = depth.astype(np.float32, copy=False)
    scale = float(depth_scale or 1.0)
    if np.issubdtype(depth.dtype, np.integer):
        return depth_m * scale

    finite = np.isfinite(depth_m) & (depth_m > 0.0)
    if np.any(finite):
        median_depth = float(np.median(depth_m[finite]))
        scaled_median = median_depth * scale
        # Some camera paths publish float32 depth in raw units/mm, not metres.
        # Keep this guard so robot-viz point clouds and pose depth filters stay in metres.
        if median_depth > 10.0 and 0.02 <= scaled_median <= 6.0:
            return depth_m * scale
    return depth_m


def filter_depth_range(
    depth_m: np.ndarray | None,
    *,
    min_depth_m: float | None = None,
    max_depth_m: float | None = None,
) -> np.ndarray | None:
    if depth_m is None:
        return None
    depth = np.asarray(depth_m, dtype=np.float32).copy()
    valid = np.isfinite(depth) & (depth > 0.0)
    if min_depth_m is not None and float(min_depth_m) > 0.0:
        valid &= depth >= float(min_depth_m)
    if max_depth_m is not None and float(max_depth_m) > 0.0:
        valid &= depth <= float(max_depth_m)
    depth[~valid] = 0.0
    return depth


def resize_inputs_for_processing(
    rgb: np.ndarray,
    depth_m: np.ndarray | None,
    *,
    max_width: int,
    max_height: int,
) -> tuple[np.ndarray, np.ndarray | None]:
    src_h, src_w = rgb.shape[:2]
    if max_width <= 0 or max_height <= 0:
        return rgb, depth_m
    scale = min(float(max_width) / float(src_w), float(max_height) / float(src_h), 1.0)
    if scale >= 0.999:
        return rgb, depth_m
    dst_w = max(1, int(round(src_w * scale)))
    dst_h = max(1, int(round(src_h * scale)))
    resized_rgb = cv2.resize(rgb, (dst_w, dst_h), interpolation=cv2.INTER_AREA)
    resized_depth = None
    if depth_m is not None:
        resized_depth = cv2.resize(depth_m, (dst_w, dst_h), interpolation=cv2.INTER_NEAREST)
    return resized_rgb, resized_depth


def _parse_intrinsics_resolution(value: Any) -> tuple[float, float] | None:
    if isinstance(value, dict):
        width = value.get("width")
        height = value.get("height")
        if width and height:
            return float(width), float(height)
    if isinstance(value, (list, tuple)) and len(value) >= 2:
        # vision camera_data.json and the RealSense reference flow store
        # resolution as [height, width].
        return float(value[1]), float(value[0])
    return None


def _parse_camera_matrix(value: Any) -> np.ndarray | None:
    if value is None:
        return None
    matrix = np.asarray(value, dtype=np.float32)
    if matrix.shape != (3, 3):
        return None
    if not np.isfinite(matrix).all():
        return None
    return matrix


def build_camera_data(params: Dict[str, Any], frame_shape: tuple[int, int]) -> dict[str, Any]:
    camera_data = params.get("camera_data") or {}
    if not isinstance(camera_data, dict):
        camera_data = {}
    params_intrinsics = params.get("intrinsics") or {}
    if not isinstance(params_intrinsics, dict):
        params_intrinsics = {}
    camera_intrinsics = camera_data.get("intrinsics") or {}
    if not isinstance(camera_intrinsics, dict):
        camera_intrinsics = {}
    # Application calibration is authoritative: the session calibration (the application's
    # intrinsics.json) arrives as camera_data, so prefer it over any per-task
    # params.intrinsics, which may be a stale/divergent baked-in copy. Fall back to
    # params only when the application calibration didn't supply intrinsics.
    intrinsics = camera_intrinsics or params_intrinsics
    matrix = _parse_camera_matrix(camera_data.get("K") or params.get("K"))

    width = float(frame_shape[1])
    height = float(frame_shape[0])
    src_resolution = (
        # Application-calibration resolution first (matches the authoritative intrinsics).
        _parse_intrinsics_resolution(camera_intrinsics.get("resolution"))
        or _parse_intrinsics_resolution(camera_data.get("resolution"))
        or _parse_intrinsics_resolution(camera_data.get("image_size"))
        or _parse_intrinsics_resolution(params_intrinsics.get("resolution"))
        or _parse_intrinsics_resolution(params.get("intrinsics_resolution"))
        or _parse_intrinsics_resolution(params.get("intrinsics_image_size"))
    )
    if matrix is not None:
        fx_v = float(matrix[0, 0])
        fy_v = float(matrix[1, 1])
        cx_v = float(matrix[0, 2])
        cy_v = float(matrix[1, 2])
    else:
        fx = intrinsics.get("fx", params.get("fx"))
        fy = intrinsics.get("fy", params.get("fy"))
        cx = intrinsics.get("cx", params.get("cx"))
        cy = intrinsics.get("cy", params.get("cy"))
        if fx is None or fy is None or cx is None or cy is None:
            raise ValueError("vision_intrinsics_missing")
        fx_v = float(fx)
        fy_v = float(fy)
        cx_v = float(cx)
        cy_v = float(cy)
    if src_resolution and src_resolution[0] > 0 and src_resolution[1] > 0:
        scale_x = width / float(src_resolution[0])
        scale_y = height / float(src_resolution[1])
        fx_v *= scale_x
        fy_v *= scale_y
        cx_v *= scale_x
        cy_v *= scale_y

    return {
        "K": np.array(
            [
                [fx_v, 0.0, cx_v],
                [0.0, fy_v, cy_v],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float32,
        ),
        "resolution": [int(height), int(width)],
        "intrinsics": {
            "fx": fx_v,
            "fy": fy_v,
            "cx": cx_v,
            "cy": cy_v,
            "resolution": {"width": int(width), "height": int(height)},
        },
    }


def voxel_downsample_points(
    points: np.ndarray,
    voxel_size_m: float,
) -> np.ndarray:
    """Voxel-grid downsample: keep one representative point per voxel cell.

    Used to bound payload size when attaching scene point clouds to match dicts
    that cross the ZMQ/JSON transport to the orchestrator.
    """
    if points is None or len(points) == 0 or voxel_size_m <= 0.0:
        return points if points is not None else np.zeros((0, 3), dtype=np.float32)
    pts = np.asarray(points, dtype=np.float32)
    finite = np.all(np.isfinite(pts), axis=1)
    pts = pts[finite]
    if len(pts) == 0:
        return np.zeros((0, 3), dtype=np.float32)
    keys = np.floor(pts / float(voxel_size_m)).astype(np.int64)
    # Deduplicate voxel keys; take first representative per cell.
    _, unique_idx = np.unique(keys, axis=0, return_index=True)
    return pts[np.sort(unique_idx)]


def depth_to_point_cloud_points(
    depth_m: np.ndarray | None,
    K: np.ndarray,
    mask: np.ndarray | None = None,
    max_depth_m: float | None = None,
) -> np.ndarray:
    if depth_m is None:
        return np.zeros((0, 3), dtype=np.float32)

    valid_mask = np.isfinite(depth_m) & (depth_m > 0)
    if max_depth_m is not None and float(max_depth_m) > 0.0:
        valid_mask &= depth_m <= float(max_depth_m)
    if mask is not None:
        valid_mask &= mask.astype(bool)

    ys, xs = np.where(valid_mask)
    if len(xs) == 0:
        return np.zeros((0, 3), dtype=np.float32)

    z = depth_m[ys, xs].astype(np.float32)
    fx = float(K[0, 0])
    fy = float(K[1, 1])
    cx = float(K[0, 2])
    cy = float(K[1, 2])
    x = (xs.astype(np.float32) - cx) * z / fx
    y = (ys.astype(np.float32) - cy) * z / fy
    return np.column_stack((x, y, z)).astype(np.float32)


def depth_to_point_cloud(
    rgb: np.ndarray,
    depth_m: np.ndarray | None,
    K: np.ndarray,
    mask: np.ndarray | None = None,
    max_depth_m: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    if depth_m is None:
        return (
            np.zeros((0, 3), dtype=np.float32),
            np.zeros((0, 4), dtype=np.uint8),
        )

    valid_mask = np.isfinite(depth_m) & (depth_m > 0)
    if max_depth_m is not None and float(max_depth_m) > 0.0:
        valid_mask &= depth_m <= float(max_depth_m)
    if mask is not None:
        valid_mask &= mask.astype(bool)

    ys, xs = np.where(valid_mask)
    if len(xs) == 0:
        return (
            np.zeros((0, 3), dtype=np.float32),
            np.zeros((0, 4), dtype=np.uint8),
        )

    z = depth_m[ys, xs].astype(np.float32)
    fx = float(K[0, 0])
    fy = float(K[1, 1])
    cx = float(K[0, 2])
    cy = float(K[1, 2])
    x = (xs.astype(np.float32) - cx) * z / fx
    y = (ys.astype(np.float32) - cy) * z / fy
    points = np.column_stack((x, y, z)).astype(np.float32)

    colors_rgb = rgb[ys, xs].astype(np.uint8)
    alpha = np.full((colors_rgb.shape[0], 1), 255, dtype=np.uint8)
    colors_rgba = np.concatenate((colors_rgb, alpha), axis=1)
    return points, colors_rgba


def compute_object_center_world(
    vertices_object: np.ndarray,
    pose_matrix: np.ndarray,
    object_center_object: np.ndarray | None = None,
) -> np.ndarray:
    if object_center_object is None:
        center_object = 0.5 * (vertices_object.min(axis=0) + vertices_object.max(axis=0))
    else:
        center_object = np.asarray(object_center_object, dtype=np.float64).reshape(3)
    center_object_h = np.concatenate((center_object.astype(np.float64), np.array([1.0])))
    center_world_h = pose_matrix.astype(np.float64) @ center_object_h
    return center_world_h[:3]


def _bbox_xyxy_to_xywh(bbox_xyxy: np.ndarray) -> list[float]:
    x1, y1, x2, y2 = bbox_xyxy.tolist()
    return [float(x1), float(y1), float(max(0.0, x2 - x1)), float(max(0.0, y2 - y1))]


def _bbox_from_mask(mask: np.ndarray) -> np.ndarray | None:
    ys, xs = np.where(mask.astype(bool))
    if len(xs) == 0 or len(ys) == 0:
        return None
    return np.array([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1], dtype=np.float32)


def resolve_segmentation_backend(backend: str | None, model_path: Path) -> str:
    raw_backend = str(backend or "auto").strip().lower()
    if raw_backend in {"", "auto"}:
        stem = model_path.stem.strip().lower()
        return "sam" if stem.startswith("sam") or "sam2" in stem or "sam3" in stem else "yolo"
    if raw_backend in {"yolo", "yolov8", "yolov11"}:
        return "yolo"
    if raw_backend in {"sam", "sam2", "sam3", "ultralytics_sam"}:
        return "sam"
    raise ValueError(f"unsupported_segmentation_backend:{backend}")


def get_yolo_model(model_path: Path) -> Any:
    key = str(model_path.resolve())
    with _YOLO_CACHE_LOCK:
        model = _YOLO_MODELS.get(key)
        if model is not None:
            return model
        from ultralytics import YOLO

        model = YOLO(str(model_path))
        _YOLO_MODELS[key] = model
        return model


def get_sam_model(model_path: Path) -> Any:
    key = str(model_path.resolve())
    with _SAM_CACHE_LOCK:
        model = _SAM_MODELS.get(key)
        if model is not None:
            return model
        from ultralytics import SAM

        model = SAM(str(model_path))
        _SAM_MODELS[key] = model
        return model


def run_yolo_segmentation(
    rgb: np.ndarray,
    model_path: Path,
    conf: float,
    device: str | None,
    imgsz: int | None = None,
    retina_masks: bool = True,
) -> list[dict[str, Any]]:
    if not model_path.exists():
        raise FileNotFoundError("vision_segmentation_model_missing")
    model = get_yolo_model(model_path)
    with _YOLO_INFER_LOCK:
        result = model.predict(
            source=rgb,
            conf=float(conf),
            device=device,
            imgsz=int(imgsz) if imgsz else None,
            retina_masks=bool(retina_masks),
            verbose=False,
        )[0]
    if result.boxes is None or len(result.boxes) == 0:
        return []

    scores = result.boxes.conf.detach().cpu().numpy()
    order = np.argsort(-scores)
    detections: list[dict[str, Any]] = []
    for rank, raw_idx in enumerate(order.tolist()):
        idx = int(raw_idx)
        bbox_xyxy = result.boxes.xyxy[idx].detach().cpu().numpy().astype(np.float32)
        mask = None
        if result.masks is not None and result.masks.data is not None:
            mask = result.masks.data[idx].detach().cpu().numpy() > 0.5
            if mask.shape[:2] != rgb.shape[:2]:
                mask = cv2.resize(
                    mask.astype(np.uint8),
                    (int(rgb.shape[1]), int(rgb.shape[0])),
                    interpolation=cv2.INTER_NEAREST,
                ).astype(bool)
            mask_bbox = _bbox_from_mask(mask)
            if mask_bbox is not None:
                bbox_xyxy = mask_bbox
        bbox_xywh = _bbox_xyxy_to_xywh(bbox_xyxy)
        area_px = float(mask.sum()) if mask is not None else float(bbox_xywh[2] * bbox_xywh[3])
        detections.append(
            {
                "bbox_xyxy": bbox_xyxy,
                "bbox_xywh": bbox_xywh,
                "mask": mask,
                "score": float(scores[idx]),
                "area_px": area_px,
                "rank": rank,
            }
        )
    return detections


def run_sam_segmentation(
    rgb: np.ndarray,
    model_path: Path,
    conf: float,
    device: str | None,
    imgsz: int | None = None,
) -> list[dict[str, Any]]:
    if not model_path.exists():
        raise FileNotFoundError("vision_segmentation_model_missing")
    model = get_sam_model(model_path)
    with _SAM_INFER_LOCK:
        result = model.predict(
            source=rgb,
            device=device,
            imgsz=int(imgsz) if imgsz else 1024,
            conf_thres=float(conf),
            verbose=False,
        )[0]

    masks_obj = getattr(result, "masks", None)
    boxes_obj = getattr(result, "boxes", None)
    if masks_obj is None or getattr(masks_obj, "data", None) is None:
        return []

    mask_tensor = masks_obj.data
    if mask_tensor is None or len(mask_tensor) == 0:
        return []

    masks_np = mask_tensor.detach().cpu().numpy() > 0.5
    scores = np.ones((masks_np.shape[0],), dtype=np.float32)
    if boxes_obj is not None and hasattr(boxes_obj, "conf") and boxes_obj.conf is not None:
        try:
            scores = boxes_obj.conf.detach().cpu().numpy().astype(np.float32)
        except Exception:
            scores = np.ones((masks_np.shape[0],), dtype=np.float32)

    order = np.argsort(-scores)
    detections: list[dict[str, Any]] = []
    for rank, raw_idx in enumerate(order.tolist()):
        idx = int(raw_idx)
        mask = masks_np[idx]
        if mask.shape[:2] != rgb.shape[:2]:
            mask = cv2.resize(
                mask.astype(np.uint8),
                (int(rgb.shape[1]), int(rgb.shape[0])),
                interpolation=cv2.INTER_NEAREST,
            ).astype(bool)
        mask_bbox = _bbox_from_mask(mask)
        if mask_bbox is None:
            continue
        bbox_xywh = _bbox_xyxy_to_xywh(mask_bbox)
        detections.append(
            {
                "bbox_xyxy": mask_bbox,
                "bbox_xywh": bbox_xywh,
                "mask": mask,
                "score": float(scores[idx]),
                "area_px": float(mask.sum()),
                "rank": rank,
            }
        )
    return detections


def run_segmentation(
    rgb: np.ndarray,
    model_path: Path,
    backend: str,
    conf: float,
    device: str | None,
    imgsz: int | None = None,
    retina_masks: bool = True,
) -> list[dict[str, Any]]:
    resolved_backend = resolve_segmentation_backend(backend, model_path)
    if resolved_backend == "sam":
        return run_sam_segmentation(rgb=rgb, model_path=model_path, conf=conf, device=device, imgsz=imgsz)
    return run_yolo_segmentation(
        rgb=rgb,
        model_path=model_path,
        conf=conf,
        device=device,
        imgsz=imgsz,
        retina_masks=retina_masks,
    )


def _region_mask_from_payload(
    image_shape: tuple[int, int],
    region: dict[str, Any],
) -> np.ndarray | None:
    h, w = image_shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)
    contour = region.get("segmentation_contour_uv") or region.get("contour_uv")
    if isinstance(contour, list) and len(contour) >= 3:
        try:
            pts = np.asarray(
                [[float(p[0]), float(p[1])] for p in contour],
                dtype=np.float32,
            )
            pts[:, 0] = np.clip(pts[:, 0], 0, w - 1)
            pts[:, 1] = np.clip(pts[:, 1], 0, h - 1)
            cv2.fillPoly(mask, [np.round(pts).astype(np.int32)], 1)
            if int(np.count_nonzero(mask)) > 0:
                return mask.astype(bool)
        except Exception:
            pass
    bbox = region.get("bbox_xywh") or []
    try:
        x, y, bw, bh = [float(v) for v in bbox[:4]]
        x0 = max(0, min(w, int(math.floor(x))))
        y0 = max(0, min(h, int(math.floor(y))))
        x1 = max(0, min(w, int(math.ceil(x + bw))))
        y1 = max(0, min(h, int(math.ceil(y + bh))))
    except Exception:
        return None
    if x1 <= x0 or y1 <= y0:
        return None
    mask[y0:y1, x0:x1] = 1
    return mask.astype(bool)


def _detection_passes_excluded_regions(
    det: dict[str, Any],
    *,
    image_shape: tuple[int, int],
    excluded_regions: list[dict[str, Any]] | None,
    default_max_overlap_ratio: float = 0.10,
) -> bool:
    if not excluded_regions:
        return True
    try:
        det_mask = make_selection_mask(
            image_shape,
            det.get("mask"),
            np.asarray(det.get("bbox_xyxy"), dtype=np.float32),
        ).astype(bool)
    except Exception:
        return True
    det_area = int(np.count_nonzero(det_mask))
    if det_area <= 0:
        return True
    for region in excluded_regions:
        if not isinstance(region, dict):
            continue
        region_mask = _region_mask_from_payload(image_shape, region)
        if region_mask is None:
            continue
        overlap = int(np.count_nonzero(det_mask & region_mask))
        overlap_ratio = overlap / float(det_area)
        max_ratio = float(region.get("max_overlap_ratio", default_max_overlap_ratio))
        if overlap_ratio > max_ratio:
            return False
    return True


def select_detection_candidate(
    detections: list[dict[str, Any]],
    *,
    image_shape: tuple[int, int],
    depth_m: np.ndarray | None = None,
    K: np.ndarray | None = None,
    top_k: int = 5,
    min_confidence: float = 0.5,
    min_area_px: float = 0.0,
    max_area_px: float | None = None,
    selection_mode: str = "highest_segmentation_score",
    high_confidence_gate: float = 0.8,
    accept: Callable[[dict[str, Any]], bool] | None = None,
    excluded_ranks: list[int] | None = None,
    excluded_regions: list[dict[str, Any]] | None = None,
    excluded_max_overlap_ratio: float = 0.10,
) -> dict[str, Any] | None:
    if not detections:
        return None
    excluded_rank_set = {int(rank) for rank in (excluded_ranks or [])}
    min_area = max(0.0, float(min_area_px or 0.0))
    max_area = (
        float(max_area_px)
        if max_area_px is not None and float(max_area_px) > 0.0
        else None
    )
    eligible = [
        det
        for det in detections
        if float(det.get("score", 0.0)) >= float(min_confidence)
        and int(det.get("rank", -1)) not in excluded_rank_set
        and float(det.get("area_px", 0.0)) >= min_area
        and (max_area is None or float(det.get("area_px", 0.0)) <= max_area)
        and (accept is None or accept(det))
        and _detection_passes_excluded_regions(
            det,
            image_shape=image_shape,
            excluded_regions=excluded_regions,
            default_max_overlap_ratio=excluded_max_overlap_ratio,
        )
    ]
    if not eligible:
        return None
    candidate_pool = eligible[: max(1, int(top_k))]

    def _get_region_depth_metrics(det: dict[str, Any]) -> dict[str, Any]:
        if depth_m is None:
            return {
                "closest_region_distance_m": None,
                "robust_region_distance_m": None,
                "z_min_m": None,
                "z_front_m": None,
                "z_max_m": None,
                "valid_depth_points": 0,
                "support_depth_points": 0,
            }
        selection_mask = make_selection_mask(
            image_shape,
            det.get("mask"),
            np.asarray(det.get("bbox_xyxy"), dtype=np.float32),
        )
        if selection_mask.shape != depth_m.shape:
            return {
                "closest_region_distance_m": None,
                "robust_region_distance_m": None,
                "z_min_m": None,
                "z_front_m": None,
                "z_max_m": None,
                "valid_depth_points": 0,
                "support_depth_points": 0,
            }
        valid_mask = selection_mask & np.isfinite(depth_m) & (depth_m > 0.0)
        if not np.any(valid_mask):
            return {
                "closest_region_distance_m": None,
                "robust_region_distance_m": None,
                "z_min_m": None,
                "z_front_m": None,
                "z_max_m": None,
                "valid_depth_points": 0,
                "support_depth_points": 0,
            }

        ys, xs = np.nonzero(valid_mask)
        z_vals = depth_m[ys, xs].astype(np.float64)
        valid_depth_points = int(z_vals.size)
        support_depth_points = max(3, int(math.ceil(valid_depth_points * 0.02)))
        support_depth_points = min(valid_depth_points, support_depth_points)
        sorted_z = np.sort(z_vals)
        z_min_m = float(sorted_z[0])
        z_front_m = float(sorted_z[support_depth_points - 1])
        z_max_m = float(sorted_z[-1])

        if K is None:
            return {
                "closest_region_distance_m": z_min_m,
                "robust_region_distance_m": z_front_m,
                "z_min_m": z_min_m,
                "z_front_m": z_front_m,
                "z_max_m": z_max_m,
                "valid_depth_points": valid_depth_points,
                "support_depth_points": support_depth_points,
            }

        fx = float(K[0, 0])
        fy = float(K[1, 1])
        cx_intr = float(K[0, 2])
        cy_intr = float(K[1, 2])
        x_m = (xs.astype(np.float64) - cx_intr) * z_vals / fx
        y_m = (ys.astype(np.float64) - cy_intr) * z_vals / fy
        dist_vals = np.sqrt((x_m * x_m) + (y_m * y_m) + (z_vals * z_vals))
        sorted_dist = np.sort(dist_vals)
        return {
            "closest_region_distance_m": float(sorted_dist[0]),
            "robust_region_distance_m": float(sorted_dist[support_depth_points - 1]),
            "z_min_m": z_min_m,
            "z_front_m": z_front_m,
            "z_max_m": z_max_m,
            "valid_depth_points": valid_depth_points,
            "support_depth_points": support_depth_points,
        }

    depth_metrics_cache: dict[int, dict[str, Any]] = {}

    def _get_region_depth_metrics_cached(det: dict[str, Any]) -> dict[str, Any]:
        key = id(det)
        metrics = depth_metrics_cache.get(key)
        if metrics is None:
            metrics = _get_region_depth_metrics(det)
            depth_metrics_cache[key] = metrics
        return metrics

    def _get_region_selection_distance(det: dict[str, Any]) -> float | None:
        metrics = _get_region_depth_metrics_cached(det)
        robust_distance = metrics.get("robust_region_distance_m")
        if robust_distance is not None:
            return float(robust_distance)
        closest_distance = metrics.get("closest_region_distance_m")
        if closest_distance is not None:
            return float(closest_distance)
        return None

    def _get_3d_distance(det: dict[str, Any]) -> float:
        """Calculate fallback distance when region-level closest depth is unavailable."""
        if depth_m is not None and K is not None:
            bbox_xywh = det.get("bbox_xywh") or [0.0, 0.0, 0.0, 0.0]
            x, y, w, h = [float(v) for v in bbox_xywh[:4]]
            cx = int(x + w * 0.5)
            cy = int(y + h * 0.5)
            cx = max(0, min(cx, int(depth_m.shape[1]) - 1))
            cy = max(0, min(cy, int(depth_m.shape[0]) - 1))
            z_m = float(depth_m[cy, cx])
            if z_m > 0 and np.isfinite(z_m):
                fx = float(K[0, 0])
                fy = float(K[1, 1])
                cx_intr = float(K[0, 2])
                cy_intr = float(K[1, 2])
                x_m = (float(cx) - cx_intr) * z_m / fx
                y_m = (float(cy) - cy_intr) * z_m / fy
                distance_3d = math.sqrt(x_m * x_m + y_m * y_m + z_m * z_m)
                return distance_3d
        depth = det.get("mean_depth")
        if depth is not None:
            return float(depth)
        area = float(det.get("area_px", 1.0))
        return 1.0 / max(area, 1.0)

    resolved_selection_mode = str(selection_mode or "highest_segmentation_score").strip().lower()
    if resolved_selection_mode == "high_confidence_highest_z":
        high_conf_pool = [
            det for det in eligible if float(det.get("score", 0.0)) >= float(high_confidence_gate)
        ]
        if high_conf_pool:
            selected = min(
                high_conf_pool,
                key=lambda det: (
                    (
                        _get_region_selection_distance(det)
                        if _get_region_selection_distance(det) is not None
                        else _get_3d_distance(det)
                    ),
                    -float(det.get("score", 0.0)),
                    -float(det.get("area_px", 0.0)),
                ),
            )
            candidate_pool = high_conf_pool
        else:
            selected = min(
                candidate_pool,
                key=lambda det: (
                    (
                        _get_region_selection_distance(det)
                        if _get_region_selection_distance(det) is not None
                        else _get_3d_distance(det)
                    ),
                    -float(det.get("score", 0.0)),
                    -float(det.get("area_px", 0.0)),
                ),
            )
    elif resolved_selection_mode == "lowest_z_front":
        def _z_front_key(det: dict[str, Any]) -> float:
            metrics = _get_region_depth_metrics_cached(det)
            zf = metrics.get("z_front_m")
            if zf is None or not math.isfinite(float(zf)):
                return float("inf")
            return float(zf)

        selected = min(
            candidate_pool,
            key=lambda det: (
                _z_front_key(det),
                -float(det.get("score", 0.0)),
                -float(det.get("area_px", 0.0)),
            ),
        )
    elif resolved_selection_mode == "top_k_highest_z":
        selected = min(
            candidate_pool,
            key=lambda det: (
                (
                    _get_region_selection_distance(det)
                    if _get_region_selection_distance(det) is not None
                    else _get_3d_distance(det)
                ),
                -float(det.get("score", 0.0)),
                -float(det.get("area_px", 0.0)),
            ),
        )
    else:
        selected = max(
            candidate_pool,
            key=lambda det: (
                float(det.get("score", 0.0)),
                float(det.get("area_px", 0.0)),
                -(
                    _get_region_selection_distance(det)
                    if _get_region_selection_distance(det) is not None
                    else _get_3d_distance(det)
                ),
            ),
        )
    chosen = dict(selected)

    def _shape_filter_summary(det: dict[str, Any]) -> dict[str, Any] | None:
        shape_filter = det.get("shape_filter")
        if not isinstance(shape_filter, dict):
            return None
        return {
            "passed": bool(shape_filter.get("passed", False)),
            "reason": str(shape_filter.get("reason") or ""),
            "metrics": shape_filter.get("metrics") or {},
        }

    chosen["selection_pool"] = [
        ({
            "rank": int(det.get("rank", 0)),
            "score": float(det.get("score", 0.0)),
            "area_px": float(det.get("area_px", 0.0)),
            "bbox_xywh": [float(v) for v in det.get("bbox_xywh", [])],
            "closest_region_distance_m": _get_region_depth_metrics_cached(det).get(
                "closest_region_distance_m"
            ),
            "robust_region_distance_m": _get_region_depth_metrics_cached(det).get(
                "robust_region_distance_m"
            ),
            "z_min_m": _get_region_depth_metrics_cached(det).get("z_min_m"),
            "z_front_m": _get_region_depth_metrics_cached(det).get("z_front_m"),
            "z_max_m": _get_region_depth_metrics_cached(det).get("z_max_m"),
            "valid_depth_points": int(
                _get_region_depth_metrics_cached(det).get("valid_depth_points", 0)
            ),
            "support_depth_points": int(
                _get_region_depth_metrics_cached(det).get("support_depth_points", 0)
            ),
            "distance_3d_m": float(_get_3d_distance(det)),
            "shape_filter": _shape_filter_summary(det),
        })
        for det in candidate_pool[:10]
    ]
    chosen["selection_mode"] = resolved_selection_mode
    chosen["selection_area_filter"] = {
        "min_area_px": min_area,
        "max_area_px": max_area,
        "eligible_count": len(eligible),
        "input_count": len(detections),
    }
    chosen_metrics = _get_region_depth_metrics_cached(chosen)
    chosen["closest_region_distance_m"] = chosen_metrics.get("closest_region_distance_m")
    chosen["robust_region_distance_m"] = chosen_metrics.get("robust_region_distance_m")
    chosen["z_min_m"] = chosen_metrics.get("z_min_m")
    chosen["z_front_m"] = chosen_metrics.get("z_front_m")
    chosen["z_max_m"] = chosen_metrics.get("z_max_m")
    chosen["valid_depth_points"] = int(chosen_metrics.get("valid_depth_points", 0))
    chosen["support_depth_points"] = int(chosen_metrics.get("support_depth_points", 0))
    chosen["distance_3d_m"] = float(_get_3d_distance(chosen))
    return chosen


def suppress_nested_duplicate_detections(
    detections: list[dict[str, Any]],
    *,
    image_shape: tuple[int, int],
    depth_m: np.ndarray | None = None,
    containment_threshold: float = 0.9,
    max_z_front_delta_m: float = 0.008,
    max_center_offset_ratio: float = 0.25,
    max_area_ratio: float = 4.0,
    dilation_px: int = 3,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if len(detections) <= 1:
        return detections, {
            "enabled": True,
            "input_count": len(detections),
            "kept_count": len(detections),
            "suppressed_count": 0,
            "groups": [],
        }

    h, w = image_shape
    kernel = None
    if dilation_px > 0:
        kernel_size = max(1, (int(dilation_px) * 2) + 1)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))

    mask_cache: dict[int, np.ndarray] = {}
    depth_stats_cache: dict[int, dict[str, float | None]] = {}

    def _mask(det: dict[str, Any]) -> np.ndarray:
        key = id(det)
        cached = mask_cache.get(key)
        if cached is None:
            cached = make_selection_mask(
                image_shape,
                det.get("mask"),
                np.asarray(det.get("bbox_xyxy"), dtype=np.float32),
            ).astype(bool)
            if kernel is not None and np.any(cached):
                cached = cv2.dilate(cached.astype(np.uint8), kernel, iterations=1).astype(bool)
            mask_cache[key] = cached
        return cached

    def _depth_stats(det: dict[str, Any]) -> dict[str, float | None]:
        key = id(det)
        cached = depth_stats_cache.get(key)
        if cached is None:
            cached = _candidate_depth_stats(det, image_shape=image_shape, depth_m=depth_m)
            depth_stats_cache[key] = cached
        return cached

    def _center(det: dict[str, Any]) -> tuple[float, float]:
        bbox = det.get("bbox_xywh") or [0.0, 0.0, 0.0, 0.0]
        x, y, bw, bh = [float(v) for v in bbox[:4]]
        return (x + (bw * 0.5), y + (bh * 0.5))

    # Prefer larger masks first so smaller nested duplicates get suppressed.
    ordered = sorted(
        detections,
        key=lambda det: (
            -float(det.get("area_px", 0.0)),
            -float(det.get("score", 0.0)),
            int(det.get("rank", 0)),
        ),
    )
    suppressed_ids: set[int] = set()
    groups: list[dict[str, Any]] = []

    for i, larger in enumerate(ordered):
        larger_id = id(larger)
        if larger_id in suppressed_ids:
            continue
        larger_area = max(1.0, float(larger.get("area_px", 0.0)))
        larger_mask = _mask(larger)
        larger_stats = _depth_stats(larger)
        larger_z_front = larger_stats.get("z_front_m")
        larger_center_x, larger_center_y = _center(larger)
        bbox = larger.get("bbox_xywh") or [0.0, 0.0, 1.0, 1.0]
        larger_bw = max(1.0, float(bbox[2]))
        larger_bh = max(1.0, float(bbox[3]))
        suppressed_children: list[dict[str, Any]] = []

        for smaller in ordered[i + 1:]:
            smaller_id = id(smaller)
            if smaller_id in suppressed_ids:
                continue
            smaller_area = max(1.0, float(smaller.get("area_px", 0.0)))
            if smaller_area >= larger_area:
                continue
            area_ratio = larger_area / smaller_area
            if area_ratio > float(max_area_ratio):
                continue

            smaller_mask = _mask(smaller)
            intersection = int(np.count_nonzero(larger_mask & smaller_mask))
            contain_small = float(intersection / max(1.0, float(np.count_nonzero(smaller_mask))))
            if contain_small < float(containment_threshold):
                continue

            smaller_stats = _depth_stats(smaller)
            smaller_z_front = smaller_stats.get("z_front_m")
            if (
                larger_z_front is not None
                and smaller_z_front is not None
                and math.isfinite(float(larger_z_front))
                and math.isfinite(float(smaller_z_front))
                and abs(float(larger_z_front) - float(smaller_z_front)) > float(max_z_front_delta_m)
            ):
                continue

            smaller_center_x, smaller_center_y = _center(smaller)
            if (
                abs(smaller_center_x - larger_center_x) > (larger_bw * float(max_center_offset_ratio))
                or abs(smaller_center_y - larger_center_y) > (larger_bh * float(max_center_offset_ratio))
            ):
                continue

            suppressed_ids.add(smaller_id)
            smaller["duplicate_suppressed_by_rank"] = int(larger.get("rank", 0))
            suppressed_children.append(
                {
                    "rank": int(smaller.get("rank", 0)),
                    "score": float(smaller.get("score", 0.0)),
                    "area_px": float(smaller.get("area_px", 0.0)),
                    "containment_in_parent": float(contain_small),
                    "z_front_m": smaller_z_front,
                }
            )

        if suppressed_children:
            groups.append(
                {
                    "kept_rank": int(larger.get("rank", 0)),
                    "kept_score": float(larger.get("score", 0.0)),
                    "kept_area_px": float(larger.get("area_px", 0.0)),
                    "kept_z_front_m": larger_z_front,
                    "suppressed": suppressed_children,
                }
            )

    filtered = [det for det in detections if id(det) not in suppressed_ids]
    return filtered, {
        "enabled": True,
        "input_count": len(detections),
        "kept_count": len(filtered),
        "suppressed_count": len(detections) - len(filtered),
        "containment_threshold": float(containment_threshold),
        "max_z_front_delta_m": float(max_z_front_delta_m),
        "max_center_offset_ratio": float(max_center_offset_ratio),
        "max_area_ratio": float(max_area_ratio),
        "dilation_px": int(dilation_px),
        "groups": groups,
    }


def make_selection_mask(
    image_shape: tuple[int, int],
    mask: np.ndarray | None,
    bbox_xyxy: np.ndarray,
) -> np.ndarray:
    if mask is not None:
        mask_bool = mask.astype(bool)
        h, w = image_shape
        if mask_bool.shape[:2] != (h, w):
            mask_bool = cv2.resize(
                mask_bool.astype(np.uint8),
                (int(w), int(h)),
                interpolation=cv2.INTER_NEAREST,
            ).astype(bool)
        return mask_bool
    h, w = image_shape
    x1, y1, x2, y2 = bbox_xyxy.astype(int).tolist()
    x1 = max(0, min(x1, w - 1))
    y1 = max(0, min(y1, h - 1))
    x2 = max(x1 + 1, min(x2, w))
    y2 = max(y1 + 1, min(y2, h))
    roi_mask = np.zeros((h, w), dtype=bool)
    roi_mask[y1:y2, x1:x2] = True
    return roi_mask


def _shape_filter_thresholds(params: dict[str, Any] | None) -> dict[str, Any]:
    params = params if isinstance(params, dict) else {}
    return {
        "mode": str(params.get("selection_shape_filter_mode", "complete_ellipse")),
        "min_circularity": float(params.get("selection_shape_min_circularity", 0.45) or 0.45),
        "min_ellipse_axis_ratio": float(
            params.get("selection_shape_min_ellipse_axis_ratio", 0.35) or 0.35
        ),
        "min_ellipse_fill_ratio": float(
            params.get("selection_shape_min_ellipse_fill_ratio", 0.55) or 0.55
        ),
        "min_angular_coverage": float(
            params.get("selection_shape_min_angular_coverage", 0.82) or 0.82
        ),
        "max_missing_sector_deg": float(
            params.get("selection_shape_max_missing_sector_deg", 70.0) or 70.0
        ),
        "max_radial_cv": float(params.get("selection_shape_max_radial_cv", 0.20) or 0.20),
    }


def _longest_false_run(values: np.ndarray) -> int:
    if values.size == 0 or bool(np.all(values)):
        return 0
    doubled = np.concatenate([values, values])
    longest = 0
    current = 0
    for occupied in doubled.tolist():
        if occupied:
            current = 0
            continue
        current += 1
        longest = max(longest, current)
        if longest >= values.size:
            return int(values.size)
    return int(min(longest, values.size))


def evaluate_detection_shape_filter(
    det: dict[str, Any],
    *,
    image_shape: tuple[int, int],
    thresholds: dict[str, Any] | None = None,
) -> dict[str, Any]:
    thresholds = thresholds or _shape_filter_thresholds({})
    metrics: dict[str, Any] = {}

    try:
        selection_mask = make_selection_mask(
            image_shape,
            det.get("mask"),
            np.asarray(det.get("bbox_xyxy"), dtype=np.float32),
        ).astype(bool)
    except Exception as exc:
        return {"passed": False, "reason": f"mask_error:{exc}", "metrics": metrics}

    mask_area_px = int(np.count_nonzero(selection_mask))
    metrics["mask_area_px"] = mask_area_px
    if mask_area_px <= 0:
        return {"passed": False, "reason": "empty_mask", "metrics": metrics}

    mask_u8 = (selection_mask.astype(np.uint8) * 255)
    contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return {"passed": False, "reason": "no_external_contour", "metrics": metrics}

    contour = max(contours, key=cv2.contourArea)
    contour_points = int(contour.reshape(-1, 2).shape[0])
    contour_area = float(cv2.contourArea(contour))
    perimeter = float(cv2.arcLength(contour, True))
    metrics.update(
        {
            "contour_points": contour_points,
            "contour_area_px": contour_area,
            "perimeter_px": perimeter,
        }
    )
    if contour_points < 5:
        return {"passed": False, "reason": "insufficient_contour_points", "metrics": metrics}
    if contour_area <= 0.0 or perimeter <= 0.0:
        return {"passed": False, "reason": "degenerate_contour", "metrics": metrics}

    circularity = float((4.0 * math.pi * contour_area) / max(perimeter * perimeter, 1e-9))
    (center_x, center_y), (axis_a, axis_b), angle_deg = cv2.fitEllipse(contour)
    major_axis = float(max(axis_a, axis_b))
    minor_axis = float(min(axis_a, axis_b))
    if major_axis <= 1e-6 or minor_axis <= 1e-6:
        return {"passed": False, "reason": "degenerate_ellipse", "metrics": metrics}

    ellipse_axis_ratio = float(minor_axis / major_axis)
    ellipse_mask = np.zeros(selection_mask.shape, dtype=np.uint8)
    cv2.ellipse(
        ellipse_mask,
        ((float(center_x), float(center_y)), (float(axis_a), float(axis_b)), float(angle_deg)),
        255,
        -1,
    )
    ellipse_area_px = int(np.count_nonzero(ellipse_mask))
    filled_outer_mask = np.zeros(selection_mask.shape, dtype=np.uint8)
    cv2.drawContours(filled_outer_mask, [contour], -1, 255, -1)
    filled_outer_area_px = int(np.count_nonzero(filled_outer_mask))
    ellipse_fill_ratio = float(filled_outer_area_px / max(1, ellipse_area_px))

    pts = contour.reshape(-1, 2).astype(np.float64)
    dx = pts[:, 0] - float(center_x)
    dy = pts[:, 1] - float(center_y)
    theta = math.radians(float(angle_deg))
    cos_t = math.cos(theta)
    sin_t = math.sin(theta)
    x_local = (cos_t * dx) + (sin_t * dy)
    y_local = (-sin_t * dx) + (cos_t * dy)
    radius = np.sqrt(
        ((x_local / max(float(axis_a) * 0.5, 1e-6)) ** 2)
        + ((y_local / max(float(axis_b) * 0.5, 1e-6)) ** 2)
    )
    finite_radius = radius[np.isfinite(radius)]
    if finite_radius.size == 0:
        return {"passed": False, "reason": "invalid_radial_profile", "metrics": metrics}
    radial_mean = float(np.mean(finite_radius))
    # Use robust radial spread instead of plain stddev so rectangles and flat-sided
    # blobs fail even when their fitted ellipse covers all angles.
    radial_cv = float(
        (np.percentile(finite_radius, 95) - np.percentile(finite_radius, 5))
        / max(radial_mean, 1e-6)
    )

    angles = (
        np.degrees(
            np.arctan2(
                y_local / max(float(axis_b) * 0.5, 1e-6),
                x_local / max(float(axis_a) * 0.5, 1e-6),
            )
        )
        + 360.0
    ) % 360.0
    outer_support = np.isfinite(angles) & np.isfinite(radius) & (radius >= 0.78) & (radius <= 1.22)
    bin_count = 72
    occupied = np.zeros(bin_count, dtype=bool)
    if np.any(outer_support):
        bins = np.floor(angles[outer_support] / (360.0 / float(bin_count))).astype(np.int32)
        bins = np.clip(bins, 0, bin_count - 1)
        occupied[bins] = True
    angular_coverage = float(np.count_nonzero(occupied) / float(bin_count))
    max_missing_sector_deg = float(_longest_false_run(occupied) * (360.0 / float(bin_count)))

    metrics.update(
        {
            "circularity": circularity,
            "ellipse_axis_ratio": ellipse_axis_ratio,
            "ellipse_fill_ratio": ellipse_fill_ratio,
            "angular_coverage": angular_coverage,
            "max_missing_sector_deg": max_missing_sector_deg,
            "radial_cv": radial_cv,
            "ellipse_area_px": ellipse_area_px,
            "filled_outer_area_px": filled_outer_area_px,
            "ellipse_center_uv": [float(center_x), float(center_y)],
            "ellipse_axes_px": [float(axis_a), float(axis_b)],
            "ellipse_angle_deg": float(angle_deg),
        }
    )

    checks = [
        ("low_circularity", circularity, ">=", float(thresholds["min_circularity"])),
        (
            "low_ellipse_axis_ratio",
            ellipse_axis_ratio,
            ">=",
            float(thresholds["min_ellipse_axis_ratio"]),
        ),
        (
            "low_ellipse_fill_ratio",
            ellipse_fill_ratio,
            ">=",
            float(thresholds["min_ellipse_fill_ratio"]),
        ),
        (
            "low_angular_coverage",
            angular_coverage,
            ">=",
            float(thresholds["min_angular_coverage"]),
        ),
        (
            "large_missing_sector",
            max_missing_sector_deg,
            "<=",
            float(thresholds["max_missing_sector_deg"]),
        ),
        ("high_radial_cv", radial_cv, "<=", float(thresholds["max_radial_cv"])),
    ]
    for reason, value, op, limit in checks:
        if op == ">=" and float(value) < limit:
            return {"passed": False, "reason": reason, "metrics": metrics}
        if op == "<=" and float(value) > limit:
            return {"passed": False, "reason": reason, "metrics": metrics}

    return {"passed": True, "reason": "ok", "metrics": metrics}


def filter_detections_by_shape(
    detections: list[dict[str, Any]],
    *,
    image_shape: tuple[int, int],
    params: dict[str, Any] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    params = params if isinstance(params, dict) else {}
    enabled = bool(params.get("selection_shape_filter_enabled", False))
    thresholds = _shape_filter_thresholds(params)
    info: dict[str, Any] = {
        "enabled": enabled,
        "mode": thresholds["mode"],
        "input_count": len(detections),
        "kept_count": len(detections),
        "rejected_count": 0,
        "thresholds": {
            key: value
            for key, value in thresholds.items()
            if key != "mode"
        },
        "rejections": [],
        "fallback_to_unfiltered": False,
    }
    if not enabled:
        return detections, info

    kept: list[dict[str, Any]] = []
    rejections: list[dict[str, Any]] = []
    for idx, det in enumerate(detections):
        result = evaluate_detection_shape_filter(det, image_shape=image_shape, thresholds=thresholds)
        det["shape_filter"] = result
        if bool(result.get("passed", False)):
            kept.append(det)
            continue
        rejections.append(
            {
                "rank": int(det.get("rank", idx)),
                "score": float(det.get("score", 0.0)),
                "area_px": float(det.get("area_px", 0.0)),
                "reason": str(result.get("reason") or "shape_rejected"),
                "metrics": result.get("metrics") or {},
            }
        )

    reject_if_all_fail = bool(params.get("selection_shape_reject_if_all_fail", True))
    if not kept and detections and not reject_if_all_fail:
        info["fallback_to_unfiltered"] = True
        kept = detections

    info["kept_count"] = len(kept)
    info["rejected_count"] = len(detections) - len(kept)
    info["rejections"] = rejections
    return kept, info


def extract_segmentation_contours(
    selection_mask: np.ndarray,
    *,
    max_contours: int = 2,
    max_points_per_contour: int = 64,
) -> list[list[list[float]]]:
    mask_u8 = (selection_mask.astype(np.uint8) * 255)
    contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return []

    packed: list[list[list[float]]] = []
    ordered = sorted(contours, key=cv2.contourArea, reverse=True)
    for contour in ordered[: max(1, int(max_contours))]:
        arc_len = float(cv2.arcLength(contour, True))
        epsilon = max(1.0, arc_len * 0.003)
        approx = cv2.approxPolyDP(contour, epsilon, True)
        pts = approx.reshape(-1, 2) if approx is not None else contour.reshape(-1, 2)
        if pts.shape[0] < 3:
            continue
        if pts.shape[0] > max_points_per_contour:
            sample_idx = np.linspace(
                0,
                pts.shape[0] - 1,
                num=max_points_per_contour,
                dtype=np.int32,
            )
            pts = pts[sample_idx]
        packed.append([[float(x), float(y)] for x, y in pts.tolist()])
    return packed


def filter_segmented_depth_to_main_cluster(
    selection_mask: np.ndarray,
    depth_m: np.ndarray | None,
    K: np.ndarray | None,
    *,
    cluster_distance_m: float = 0.03,
    min_cluster_points: int = 48,
    min_cluster_ratio: float = 0.01,
) -> tuple[np.ndarray, dict[str, Any] | None]:
    if depth_m is None or K is None:
        return selection_mask.astype(bool), None

    valid_mask = selection_mask.astype(bool) & np.isfinite(depth_m) & (depth_m > 0.0)
    ys, xs = np.where(valid_mask)
    if len(xs) == 0:
        return selection_mask.astype(bool), {
            "enabled": True,
            "applied": False,
            "skip_reason": "no_valid_depth_points",
        }

    fx = float(K[0, 0])
    fy = float(K[1, 1])
    cx = float(K[0, 2])
    cy = float(K[1, 2])
    z = depth_m[ys, xs].astype(np.float32)
    x = (xs.astype(np.float32) - cx) * z / fx
    y = (ys.astype(np.float32) - cy) * z / fy
    points = np.column_stack((x, y, z)).astype(np.float32)

    index_map = np.full(valid_mask.shape, -1, dtype=np.int32)
    point_indices = np.arange(len(xs), dtype=np.int32)
    index_map[ys, xs] = point_indices
    visited = np.zeros(len(xs), dtype=bool)
    neighbor_offsets = [
        (-1, -1), (-1, 0), (-1, 1),
        (0, -1),           (0, 1),
        (1, -1),  (1, 0),  (1, 1),
    ]
    cluster_distance_sq = float(cluster_distance_m) * float(cluster_distance_m)
    clusters: list[np.ndarray] = []

    for root_idx in range(len(xs)):
        if visited[root_idx]:
            continue
        stack = [int(root_idx)]
        visited[root_idx] = True
        cluster_members: list[int] = []
        while stack:
            current_idx = stack.pop()
            cluster_members.append(current_idx)
            py = int(ys[current_idx])
            px = int(xs[current_idx])
            current_point = points[current_idx]
            for dy, dx in neighbor_offsets:
                ny = py + dy
                nx = px + dx
                if ny < 0 or nx < 0 or ny >= valid_mask.shape[0] or nx >= valid_mask.shape[1]:
                    continue
                neighbor_idx = int(index_map[ny, nx])
                if neighbor_idx < 0 or visited[neighbor_idx]:
                    continue
                delta = points[neighbor_idx] - current_point
                if float(np.dot(delta, delta)) > cluster_distance_sq:
                    continue
                visited[neighbor_idx] = True
                stack.append(neighbor_idx)
        clusters.append(np.asarray(cluster_members, dtype=np.int32))

    if not clusters:
        return selection_mask.astype(bool), {
            "enabled": True,
            "applied": False,
            "skip_reason": "no_clusters_found",
        }

    largest_cluster_points = max(int(cluster.size) for cluster in clusters)
    dynamic_min_points = max(
        int(max(1, int(min_cluster_points))),
        int(math.ceil(float(min_cluster_ratio) * float(max(1, largest_cluster_points)))),
    )
    retained_clusters = [cluster for cluster in clusters if int(cluster.size) >= dynamic_min_points]
    discarded_small_clusters = len(clusters) - len(retained_clusters)
    if not retained_clusters:
        retained_clusters = [max(clusters, key=lambda cluster: int(cluster.size))]
        discarded_small_clusters = len(clusters) - 1

    best_cluster = max(
        retained_clusters,
        key=lambda cluster: (
            int(cluster.size),
            -float(np.median(points[cluster, 2])),
        ),
    )
    kept_mask = np.zeros_like(selection_mask, dtype=bool)
    kept_mask[ys[best_cluster], xs[best_cluster]] = True
    removed_count = int(np.count_nonzero(valid_mask)) - int(best_cluster.size)
    return kept_mask, {
        "enabled": True,
        "applied": bool(removed_count > 0),
        "cluster_distance_m": float(cluster_distance_m),
        "min_cluster_points": int(dynamic_min_points),
        "min_cluster_ratio": float(min_cluster_ratio),
        "valid_depth_points": int(np.count_nonzero(valid_mask)),
        "cluster_count": int(len(clusters)),
        "retained_cluster_count": int(len(retained_clusters)),
        "discarded_small_clusters": int(discarded_small_clusters),
        "kept_cluster_points": int(best_cluster.size),
        "removed_points": int(max(0, removed_count)),
    }


def mask_observation_to_selected_object(
    rgb: np.ndarray,
    depth_m: np.ndarray | None,
    mask: np.ndarray | None,
    bbox_xyxy: np.ndarray,
    K: np.ndarray | None = None,
    filter_depth_clusters: bool = True,
    cluster_distance_m: float = 0.03,
    min_cluster_points: int = 48,
    min_cluster_ratio: float = 0.01,
    rgb_mask_dilation_base_px: float = 5.0,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray, np.ndarray, dict[str, Any] | None]:
    selection_mask = make_selection_mask(rgb.shape[:2], mask, bbox_xyxy)
    depth_selection_mask = selection_mask.copy()
    filter_info = None
    if filter_depth_clusters and depth_m is not None and K is not None:
        depth_selection_mask, filter_info = filter_segmented_depth_to_main_cluster(
            depth_selection_mask,
            depth_m,
            K,
            cluster_distance_m=float(cluster_distance_m),
            min_cluster_points=int(min_cluster_points),
            min_cluster_ratio=float(min_cluster_ratio),
        )
    rgb_selection_mask = selection_mask.astype(bool)
    dilation_px = 0
    if float(rgb_mask_dilation_base_px) > 0.0:
        dilation_px = _scaled_rgb_mask_dilation_px(
            rgb.shape,
            base_pixels=float(rgb_mask_dilation_base_px),
        )
    if dilation_px > 0 and np.any(rgb_selection_mask):
        kernel_size = max(1, (dilation_px * 2) + 1)
        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (kernel_size, kernel_size)
        )
        rgb_selection_mask = cv2.dilate(
            rgb_selection_mask.astype(np.uint8), kernel, iterations=1
        ).astype(bool)
    masked_rgb = rgb.copy()
    masked_rgb[~rgb_selection_mask] = 0
    masked_depth = None
    if depth_m is not None:
        masked_depth = depth_m.copy()
        masked_depth[~depth_selection_mask] = 0.0
    return masked_rgb, masked_depth, selection_mask, depth_selection_mask, filter_info


def get_mesh_annotation_meta(
    mesh_path: Path,
    mesh_units: str,
    mesh_scale: float,
) -> dict[str, Any]:
    key = (str(mesh_path.resolve()), str(mesh_units).strip().lower(), float(mesh_scale))
    with _MESH_ANNOTATION_CACHE_LOCK:
        cached = _MESH_ANNOTATION_CACHE.get(key)
        if cached is not None:
            return dict(cached)

    import trimesh

    mesh = trimesh.load_mesh(str(mesh_path), force="mesh")
    if isinstance(mesh, trimesh.Scene):
        if not mesh.geometry:
            raise ValueError("vision_mesh_missing_geometry")
        mesh = mesh.dump(concatenate=True)
    if not isinstance(mesh, trimesh.Trimesh):
        raise TypeError(f"Unsupported mesh type: {type(mesh)!r}")
    if mesh.vertices.size == 0:
        raise ValueError("vision_mesh_empty")

    bounds = np.asarray(mesh.bounds, dtype=np.float64)
    center_mesh_units = 0.5 * (bounds[0] + bounds[1])
    extents_mesh_units = np.maximum(bounds[1] - bounds[0], 0.0)
    scale_to_m = (1.0 if str(mesh_units).strip().lower() == "m" else 0.001) * float(mesh_scale)
    center_m = center_mesh_units * scale_to_m
    extents_m = extents_mesh_units * scale_to_m
    max_extent_m = float(np.max(extents_m)) if extents_m.size else 0.0
    axis_length_m = float(np.clip(max_extent_m * 0.35, 0.015, 0.08))

    meta = {
        "object_center_object_m": [float(v) for v in center_m.tolist()],
        "object_extents_m": [float(v) for v in extents_m.tolist()],
        "annotation_axis_length_m": axis_length_m,
    }
    with _MESH_ANNOTATION_CACHE_LOCK:
        _MESH_ANNOTATION_CACHE[key] = dict(meta)
    return meta


def rotation_matrix_to_quaternion_xyzw(rotation: np.ndarray) -> np.ndarray:
    trace = float(np.trace(rotation))
    if trace > 0.0:
        s = np.sqrt(trace + 1.0) * 2.0
        w = 0.25 * s
        x = (rotation[2, 1] - rotation[1, 2]) / s
        y = (rotation[0, 2] - rotation[2, 0]) / s
        z = (rotation[1, 0] - rotation[0, 1]) / s
    elif rotation[0, 0] > rotation[1, 1] and rotation[0, 0] > rotation[2, 2]:
        s = np.sqrt(1.0 + rotation[0, 0] - rotation[1, 1] - rotation[2, 2]) * 2.0
        w = (rotation[2, 1] - rotation[1, 2]) / s
        x = 0.25 * s
        y = (rotation[0, 1] + rotation[1, 0]) / s
        z = (rotation[0, 2] + rotation[2, 0]) / s
    elif rotation[1, 1] > rotation[2, 2]:
        s = np.sqrt(1.0 + rotation[1, 1] - rotation[0, 0] - rotation[2, 2]) * 2.0
        w = (rotation[0, 2] - rotation[2, 0]) / s
        x = (rotation[0, 1] + rotation[1, 0]) / s
        y = 0.25 * s
        z = (rotation[1, 2] + rotation[2, 1]) / s
    else:
        s = np.sqrt(1.0 + rotation[2, 2] - rotation[0, 0] - rotation[1, 1]) * 2.0
        w = (rotation[1, 0] - rotation[0, 1]) / s
        x = (rotation[0, 2] + rotation[2, 0]) / s
        y = (rotation[1, 2] + rotation[2, 1]) / s
        z = 0.25 * s
    quat = np.array([x, y, z, w], dtype=np.float32)
    return quat / np.linalg.norm(quat)


def _normalize_axis(axis: Any) -> np.ndarray:
    value = np.array(axis if isinstance(axis, (list, tuple, np.ndarray)) else [0.0, 0.0, 1.0], dtype=np.float32)
    if value.shape[0] != 3:
        raise ValueError("vision_axis_invalid")
    norm = float(np.linalg.norm(value))
    if norm <= 1e-8:
        raise ValueError("vision_axis_invalid")
    return value / norm


def _project_point_uv(point_xyz: np.ndarray, K: np.ndarray) -> list[float] | None:
    x = float(point_xyz[0])
    y = float(point_xyz[1])
    z = float(point_xyz[2])
    if not np.isfinite([x, y, z]).all() or z <= 1e-6:
        return None
    fx = float(K[0, 0])
    fy = float(K[1, 1])
    cx = float(K[0, 2])
    cy = float(K[1, 2])
    return [
        float((fx * (x / z)) + cx),
        float((fy * (y / z)) + cy),
    ]


def _save_pose_annotated_overlay(
    bgr: np.ndarray,
    selection_mask: np.ndarray,
    bbox_xyxy: np.ndarray,
    *,
    label: str,
    score: float,
    origin_xyz_m: np.ndarray,
    pose_matrix: np.ndarray,
    K: np.ndarray,
    axis_length_m: float,
    destination: Path,
) -> Path:
    debug = bgr.copy()
    overlay = debug.copy()
    overlay[selection_mask.astype(bool)] = (0, 220, 220)
    debug = cv2.addWeighted(debug, 0.78, overlay, 0.22, 0.0)

    mask_u8 = (selection_mask.astype(np.uint8)) * 255
    contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(debug, contours, -1, (255, 255, 0), 2, cv2.LINE_AA)

    x1, y1, x2, y2 = bbox_xyxy.astype(int).tolist()
    cv2.rectangle(debug, (x1, y1), (x2, y2), (0, 255, 255), 2)

    origin_uv = _project_point_uv(origin_xyz_m, K)
    if origin_uv is not None:
        ox = int(round(origin_uv[0]))
        oy = int(round(origin_uv[1]))
        cv2.circle(debug, (ox, oy), 4, (0, 255, 255), -1, cv2.LINE_AA)

        rotation = pose_matrix[:3, :3]
        axis_length = max(0.005, float(axis_length_m or 0.015))
        axis_defs = [
            ((0, 0, 255), rotation[:, 0], "X"),
            ((0, 255, 0), rotation[:, 1], "Y"),
            ((255, 120, 0), rotation[:, 2], "Z"),
        ]
        for color, axis_vec, axis_name in axis_defs:
            endpoint_xyz = origin_xyz_m + (np.asarray(axis_vec, dtype=np.float32) * axis_length)
            endpoint_uv = _project_point_uv(endpoint_xyz, K)
            if endpoint_uv is None:
                continue
            ex = int(round(endpoint_uv[0]))
            ey = int(round(endpoint_uv[1]))
            cv2.arrowedLine(debug, (ox, oy), (ex, ey), color, 2, cv2.LINE_AA, tipLength=0.18)
            cv2.putText(
                debug,
                axis_name,
                (ex + 4, ey - 4),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                color,
                2,
                cv2.LINE_AA,
            )

    label_text = f"{label} | s {float(score):.2f} | z {float(origin_xyz_m[2]):.3f}m"
    label_org = (max(8, x1), max(24, y1 - 10))
    cv2.putText(
        debug,
        label_text,
        label_org,
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        (15, 15, 15),
        4,
        cv2.LINE_AA,
    )
    cv2.putText(
        debug,
        label_text,
        label_org,
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )

    destination.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(destination), debug)
    return destination


def _json_safe(value: Any) -> Any:
    if isinstance(value, (str, bool)) or value is None:
        return value
    if isinstance(value, (int, float)):
        if isinstance(value, float) and not math.isfinite(value):
            return None
        return value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        return _json_safe(value.item())
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, dict):
        return {str(key): _json_safe(val) for key, val in value.items()}
    return str(value)


def _save_bgr_image(
    bgr: np.ndarray,
    destination: Path,
) -> Path:
    destination.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(destination), bgr)
    return destination


def _save_json_file(
    destination: Path,
    payload: Any,
) -> Path:
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(_json_safe(payload), indent=2), encoding="utf-8")
    return destination


def _candidate_depth_stats(
    det: dict[str, Any],
    *,
    image_shape: tuple[int, int],
    depth_m: np.ndarray | None,
) -> dict[str, float | None]:
    if depth_m is None:
        return {"z_min_m": None, "z_max_m": None}
    try:
        selection_mask = make_selection_mask(
            image_shape,
            det.get("mask"),
            np.asarray(det.get("bbox_xyxy"), dtype=np.float32),
        )
    except Exception:
        return {"z_min_m": None, "z_max_m": None}
    if selection_mask.shape != depth_m.shape:
        return {"z_min_m": None, "z_max_m": None}
    valid_mask = selection_mask.astype(bool) & np.isfinite(depth_m) & (depth_m > 0.0)
    if not np.any(valid_mask):
        return {"z_min_m": None, "z_front_m": None, "z_max_m": None}
    z_vals = depth_m[valid_mask].astype(np.float64)
    sorted_z = np.sort(z_vals)
    support_points = max(3, int(math.ceil(len(sorted_z) * 0.02)))
    support_points = min(len(sorted_z), support_points)
    return {
        "z_min_m": float(sorted_z[0]),
        "z_front_m": float(sorted_z[support_points - 1]),
        "z_max_m": float(sorted_z[-1]),
    }


def _save_segmentation_candidates_overlay(
    bgr: np.ndarray,
    detections: list[dict[str, Any]],
    *,
    depth_m: np.ndarray | None,
    destination: Path,
) -> Path:
    canvas = bgr.copy()
    palette = [
        (0, 255, 255),
        (255, 180, 0),
        (255, 0, 255),
        (0, 200, 0),
        (0, 128, 255),
    ]
    image_shape = tuple(canvas.shape[:2])
    for det in detections:
        rank = int(det.get("rank", 0))
        color = palette[rank % len(palette)]
        bbox_xyxy = np.asarray(det.get("bbox_xyxy"), dtype=np.float32)
        selection_mask = make_selection_mask(image_shape, det.get("mask"), bbox_xyxy)
        if np.any(selection_mask):
            overlay = canvas.copy()
            overlay[selection_mask.astype(bool)] = color
            canvas = cv2.addWeighted(canvas, 0.86, overlay, 0.14, 0.0)
            contours, _ = cv2.findContours(
                (selection_mask.astype(np.uint8) * 255),
                cv2.RETR_EXTERNAL,
                cv2.CHAIN_APPROX_SIMPLE,
            )
            cv2.drawContours(canvas, contours, -1, color, 2, cv2.LINE_AA)

        depth_stats = _candidate_depth_stats(det, image_shape=image_shape, depth_m=depth_m)
        z_front = depth_stats.get("z_front_m")
        z_text = "zfront n/a" if z_front is None else f"zfront {float(z_front):.3f}m"
        x1, y1, _, _ = [int(v) for v in bbox_xyxy.tolist()]
        text_org = (max(8, x1), max(18, y1 - 6))
        text = f"#{rank} s {float(det.get('score', 0.0)):.2f} {z_text}"
        shape_filter = det.get("shape_filter")
        if isinstance(shape_filter, dict):
            shape_reason = str(shape_filter.get("reason") or "")
            shape_prefix = "shape ok" if bool(shape_filter.get("passed", False)) else "shape fail"
            text = f"{text} {shape_prefix}{(' ' + shape_reason) if shape_reason and shape_reason != 'ok' else ''}"
        cv2.putText(
            canvas,
            text,
            text_org,
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (20, 20, 20),
            3,
            cv2.LINE_AA,
        )
        cv2.putText(
            canvas,
            text,
            text_org,
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            color,
            1,
            cv2.LINE_AA,
        )

    destination.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(destination), canvas)
    return destination


def save_point_cloud_ply(
    points: np.ndarray,
    colors_rgba: np.ndarray,
    destination: Path,
) -> Path | None:
    import trimesh

    if len(points) == 0:
        return None
    destination.parent.mkdir(parents=True, exist_ok=True)
    point_cloud = trimesh.points.PointCloud(vertices=points, colors=colors_rgba)
    point_cloud.export(str(destination))
    return destination


def make_pose_scene(
    mesh_path: Path,
    pose_matrix: np.ndarray,
    mesh_units: str,
    mesh_scale: float,
    object_center_object_m: np.ndarray | None = None,
    scene_points: np.ndarray | None = None,
    scene_colors_rgba: np.ndarray | None = None,
    segmented_points: np.ndarray | None = None,
) -> Any:
    import trimesh

    mesh = trimesh.load_mesh(mesh_path, force="mesh")
    unit_scale = {"m": 1.0, "mm": 0.001}[str(mesh_units).strip().lower()]
    mesh.apply_scale(unit_scale * float(mesh_scale))
    pose_matrix = np.asarray(pose_matrix, dtype=np.float64)
    if not np.isfinite(pose_matrix).all():
        pose_matrix = np.eye(4, dtype=np.float64)
    # `pose_matrix` says where `object_center_object_m` ends up, not where the
    # CAD origin does — GDRNPP reports its translation at the STL AABB centre
    # (p_stl = p_bop + R@c). Transforming raw CAD vertices by it applies that
    # centre offset a SECOND time, drawing the mesh a full +R@c from the object
    # it describes (~15 mm in Y for matka). Re-express the vertices about the
    # point the pose refers to first, exactly as the 2D overlay does.
    #
    # The pose marker is derived from the same offset, so it was displaced
    # identically. Both being wrong together is why they agreed with each other
    # and the error only showed against the point cloud.
    recentred = object_center_object_m is not None
    if recentred:
        centre = np.asarray(object_center_object_m, dtype=np.float64).reshape(3)
        mesh.vertices = np.asarray(mesh.vertices, dtype=np.float64) - centre
    center_world = compute_object_center_world(
        mesh.vertices.copy(),
        pose_matrix,
        # Vertices now sit about the pose's reference point, so the marker
        # belongs at the pose translation itself. Passing the offset again
        # would restore the shift just removed. With no known centre, keep the
        # previous behaviour of using the mesh's own AABB centre.
        object_center_object=np.zeros(3) if recentred else None,
    )
    mesh.apply_transform(pose_matrix)

    if hasattr(mesh.visual, "face_colors"):
        mesh.visual.face_colors = np.tile(
            np.array([[0, 0, 0, 180]], dtype=np.uint8),
            (len(mesh.faces), 1),
        )

    extent = float(max(np.max(mesh.extents), 0.05))
    axis_length = extent * 0.8
    axis_radius = max(axis_length * 0.02, 0.0015)
    center_radius = max(axis_length * 0.06, 0.003)
    center_pose = pose_matrix.astype(np.float64).copy()
    center_pose[:3, 3] = center_world

    axis_mesh = trimesh.creation.axis(
        origin_size=center_radius * 1.5,
        axis_radius=axis_radius,
        axis_length=axis_length,
        transform=center_pose,
    )
    center_sphere = trimesh.creation.icosphere(subdivisions=2, radius=center_radius)
    center_sphere.apply_translation(center_world)
    if hasattr(center_sphere.visual, "face_colors"):
        center_sphere.visual.face_colors = np.tile(
            np.array([[255, 255, 255, 255]], dtype=np.uint8),
            (len(center_sphere.faces), 1),
        )

    scene = trimesh.Scene()
    # trimesh serializes accessor min/max from vertex data; any non-finite
    # vertex leaks `Infinity`/`NaN` into the GLB JSON header, which browser
    # JSON.parse rejects. Filter defensively even though upstream callers
    # should already be clean.
    if scene_points is not None and len(scene_points) > 0 and scene_colors_rgba is not None:
        sp = np.asarray(scene_points)
        sc = np.asarray(scene_colors_rgba)
        finite = np.isfinite(sp).all(axis=1)
        sp = sp[finite]
        sc = sc[finite]
        if len(sp) > 0:
            scene_cloud = trimesh.points.PointCloud(vertices=sp, colors=sc)
            scene.add_geometry(scene_cloud, node_name="scene_point_cloud")
    if segmented_points is not None and len(segmented_points) > 0:
        seg = np.asarray(segmented_points)
        finite = np.isfinite(seg).all(axis=1)
        seg = seg[finite]
        if len(seg) > 0:
            segmented_colors = np.tile(
                np.array([[0, 200, 0, 255]], dtype=np.uint8),
                (len(seg), 1),
            )
            segmented_cloud = trimesh.points.PointCloud(
                vertices=seg,
                colors=segmented_colors,
            )
            scene.add_geometry(segmented_cloud, node_name="segmented_point_cloud")
    scene.add_geometry(mesh, node_name="posed_cad_mesh")
    scene.add_geometry(axis_mesh, node_name="pose_axes")
    scene.add_geometry(center_sphere, node_name="pose_center")
    return scene


def save_pose_scene_glb(
    mesh_path: Path,
    pose_matrix: np.ndarray,
    mesh_units: str,
    mesh_scale: float,
    destination: Path,
    object_center_object_m: np.ndarray | None = None,
    scene_points: np.ndarray | None = None,
    scene_colors_rgba: np.ndarray | None = None,
    segmented_points: np.ndarray | None = None,
) -> Path:
    scene = make_pose_scene(
        mesh_path=mesh_path,
        pose_matrix=pose_matrix,
        mesh_units=mesh_units,
        mesh_scale=mesh_scale,
        object_center_object_m=object_center_object_m,
        scene_points=scene_points,
        scene_colors_rgba=scene_colors_rgba,
        segmented_points=segmented_points,
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    scene.export(str(destination))
    return destination


def save_multi_pose_scene_glb(
    mesh_path: Path,
    pose_matrices: list[np.ndarray | list[list[float]]],
    mesh_units: str,
    mesh_scale: float,
    destination: Path,
    object_center_object_m: np.ndarray | None = None,
) -> Path:
    import trimesh

    scene = trimesh.Scene()
    unit_scale = {"m": 1.0, "mm": 0.001}[str(mesh_units).strip().lower()]
    palette = [
        np.array([0, 0, 0, 180], dtype=np.uint8),
        np.array([0, 90, 180, 150], dtype=np.uint8),
        np.array([0, 150, 110, 150], dtype=np.uint8),
        np.array([180, 90, 0, 150], dtype=np.uint8),
        np.array([110, 0, 150, 150], dtype=np.uint8),
    ]

    for idx, raw_pose_matrix in enumerate(pose_matrices or []):
        pose_matrix = np.asarray(raw_pose_matrix, dtype=np.float64)
        if pose_matrix.shape != (4, 4) or not np.isfinite(pose_matrix).all():
            continue
        mesh = trimesh.load_mesh(mesh_path, force="mesh")
        if hasattr(mesh, "dump") and not hasattr(mesh, "vertices"):
            mesh = mesh.dump(concatenate=True)
        if not hasattr(mesh, "vertices") or len(mesh.vertices) == 0:
            continue
        mesh.apply_scale(unit_scale * float(mesh_scale))
        # `pose_matrix` describes where `object_center_object_m` ends up, not
        # where the CAD origin does — GDRNPP reports its translation at the STL
        # AABB centre (p_stl = p_bop + R@c). Transforming raw CAD vertices by it
        # therefore applies that centre offset a SECOND time, drawing the mesh
        # one full +R@c away from the object it describes (~15 mm in Y for
        # matka). Re-express the vertices about the same point the pose refers
        # to first, exactly as the 2D overlay does.
        #
        # The pose marker below is computed from `pose_matrix @ c`, so it
        # carried the same extra offset. Both were wrong together, which is why
        # they agreed with each other and the error only showed against the
        # point cloud.
        recentred = object_center_object_m is not None
        if recentred:
            centre = np.asarray(object_center_object_m, dtype=np.float64).reshape(3)
            mesh.vertices = np.asarray(mesh.vertices, dtype=np.float64) - centre
        center_world = compute_object_center_world(
            mesh.vertices.copy(),
            pose_matrix,
            # Once the vertices are centred on the pose's reference point, the
            # marker belongs at the pose translation itself; passing the offset
            # again would re-introduce the shift just removed. Without a known
            # centre, fall back to the mesh's own AABB centre as before.
            object_center_object=np.zeros(3) if recentred else None,
        )
        mesh.apply_transform(pose_matrix)
        color_rgba = palette[idx % len(palette)]
        if hasattr(mesh.visual, "face_colors"):
            mesh.visual.face_colors = np.tile(color_rgba, (len(mesh.faces), 1))

        extent = float(max(np.max(mesh.extents), 0.05))
        axis_length = extent * 0.8
        axis_radius = max(axis_length * 0.02, 0.0015)
        center_radius = max(axis_length * 0.06, 0.003)
        center_pose = pose_matrix.copy()
        center_pose[:3, 3] = center_world

        axis_mesh = trimesh.creation.axis(
            origin_size=center_radius * 1.5,
            axis_radius=axis_radius,
            axis_length=axis_length,
            transform=center_pose,
        )
        center_sphere = trimesh.creation.icosphere(subdivisions=2, radius=center_radius)
        center_sphere.apply_translation(center_world)
        if hasattr(center_sphere.visual, "face_colors"):
            center_sphere.visual.face_colors = np.tile(
                np.array([[255, 255, 255, 255]], dtype=np.uint8),
                (len(center_sphere.faces), 1),
            )
        scene.add_geometry(mesh, node_name=f"posed_cad_mesh_{idx:02d}")
        scene.add_geometry(axis_mesh, node_name=f"pose_axes_{idx:02d}")
        scene.add_geometry(center_sphere, node_name=f"pose_center_{idx:02d}")

    destination.parent.mkdir(parents=True, exist_ok=True)
    scene.export(str(destination))
    return destination


def save_pose_3d_assets(
    rgb: np.ndarray,
    depth_m: np.ndarray | None,
    K: np.ndarray,
    mask: np.ndarray | None,
    mesh_path: Path,
    pose_matrix: np.ndarray,
    mesh_units: str,
    mesh_scale: float,
    object_center_object_m: np.ndarray | None,
    scene_point_cloud_ply_path: Path,
    segmented_point_cloud_ply_path: Path,
    pose_scene_glb_path: Path,
    max_depth_m: float | None = None,
    segmented_points_override: np.ndarray | None = None,
    debug_crop_box_m: float | None = 1.0,
) -> dict[str, str | None]:
    scene_point_cloud_path = None
    segmented_point_cloud_ply = None
    scene_points = None
    scene_colors = None
    segmented_points = None
    segmented_colors = None

    if depth_m is not None:
        scene_points, scene_colors = depth_to_point_cloud(
            rgb,
            depth_m,
            K,
            max_depth_m=max_depth_m,
        )
        if segmented_points_override is not None and len(segmented_points_override) > 0:
            seg_pts = np.asarray(segmented_points_override, dtype=np.float32)
            if seg_pts.ndim == 2 and seg_pts.shape[1] >= 3:
                segmented_points = np.ascontiguousarray(seg_pts[:, :3], dtype=np.float32)
                segmented_colors = np.tile(
                    np.array([[0, 220, 60, 255]], dtype=np.uint8),
                    (len(segmented_points), 1),
                )
        if segmented_points is None:
            segmented_points, segmented_colors = depth_to_point_cloud(
                rgb,
                depth_m,
                K,
                mask=mask,
                max_depth_m=max_depth_m,
            )
        # Keep only what is near the posed object: the full frame carries the
        # container walls, table and far wall, which dwarf the part and make the
        # pose impossible to judge by eye. Matches the GDRNPP debug scene.
        if debug_crop_box_m and float(debug_crop_box_m) > 0.0:
            half = float(debug_crop_box_m) / 2.0
            centre = np.asarray(pose_matrix, dtype=np.float64)[:3, 3]

            def _crop(points, colors):
                if points is None or len(points) == 0:
                    return points, colors
                arr = np.asarray(points, dtype=np.float32)
                keep = np.all(np.abs(arr - centre.astype(np.float32)) <= half, axis=1)
                kept_colors = (np.asarray(colors)[keep]
                               if colors is not None and len(colors) == len(arr) else colors)
                return arr[keep], kept_colors

            scene_points, scene_colors = _crop(scene_points, scene_colors)
            segmented_points, segmented_colors = _crop(segmented_points, segmented_colors)
        scene_point_cloud_path = save_point_cloud_ply(
            scene_points,
            scene_colors,
            scene_point_cloud_ply_path,
        )
        segmented_point_cloud_ply = save_point_cloud_ply(
            segmented_points,
            segmented_colors,
            segmented_point_cloud_ply_path,
        )

    pose_scene_path = save_pose_scene_glb(
        mesh_path=mesh_path,
        pose_matrix=pose_matrix,
        mesh_units=mesh_units,
        mesh_scale=mesh_scale,
        object_center_object_m=object_center_object_m,
        destination=pose_scene_glb_path,
        scene_points=scene_points,
        scene_colors_rgba=scene_colors,
        segmented_points=segmented_points,
    )
    return {
        "scene_point_cloud_ply_path": None
        if scene_point_cloud_path is None
        else str(scene_point_cloud_path),
        "segmented_point_cloud_ply_path": None
        if segmented_point_cloud_ply is None
        else str(segmented_point_cloud_ply),
        "pose_scene_glb_path": str(pose_scene_path),
    }


def _build_output_dir(params: Dict[str, Any], request_id: str | None, label: str) -> Path | None:
    if not bool(params.get("save_outputs", False)):
        return None
    root_value = params.get("output_root") or DEFAULT_OUTPUT_ROOT
    root = resolve_data_output_path(root_value)
    timestamp = time.strftime("%Y%m%d_%H%M%S", time.localtime())
    suffix = _safe_slug(request_id or label)
    output_dir = root / timestamp / suffix
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir


def _sample_rgb_for_camera_points(
    points_camera_m: list[list[float]],
    bgr: np.ndarray | None,
    K: np.ndarray,
) -> list[list[int]]:
    """Sample RGB values for camera-frame XYZ points from the synchronized BGR frame."""
    if bgr is None or not isinstance(bgr, np.ndarray) or bgr.ndim < 3:
        return []
    if not points_camera_m:
        return []
    h, w = int(bgr.shape[0]), int(bgr.shape[1])
    if h <= 0 or w <= 0:
        return []
    fx = float(K[0, 0])
    fy = float(K[1, 1])
    cx = float(K[0, 2])
    cy = float(K[1, 2])
    if fx <= 0.0 or fy <= 0.0:
        return []
    colors: list[list[int]] = []
    for p in points_camera_m:
        if not isinstance(p, (list, tuple)) or len(p) < 3:
            colors.append([118, 255, 3])
            continue
        x, y, z = float(p[0]), float(p[1]), float(p[2])
        if not np.isfinite([x, y, z]).all() or z <= 1e-6:
            colors.append([118, 255, 3])
            continue
        u = int(round((x * fx / z) + cx))
        v = int(round((y * fy / z) + cy))
        if 0 <= u < w and 0 <= v < h:
            b, g, r = bgr[v, u, :3]
            colors.append([int(r), int(g), int(b)])
        else:
            colors.append([118, 255, 3])
    return colors

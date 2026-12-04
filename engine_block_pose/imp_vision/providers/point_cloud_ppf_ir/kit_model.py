"""point_cloud_ppf_ir's model and frame for the Vision kit methods built on its core (WP-CAPTEST K3): `ppf_voting` and `depth_raycast`.

The core reads its tuning from one global config (`core/config.py`) and keeps one CAD object; the provider changes both under its runtime lock.
`session(knobs)` holds that lock, applies the method's knobs by their public names (`runtime.KNOBS`), and restores every config value and the CAD
singleton when it ends, so the existing provider sees exactly what it saw before (its behaviour is unchanged). `model(mesh, metres_per_unit)`
builds the CAD (surface sampling, raycaster; `cad(...)` alone for the verifiers) and the PPF table of an object's library mesh, in the units the item states (never inferred), in a cache
folder of its own (never inside the library item), once per mesh, scale and model knobs. `frame(img)` is the core's Frame of a kit capture: depth in
metres with NaN where the camera had none, on the grid of the intrinsics given (the kit reads depth on the colour grid only when it is aligned).
"""
from __future__ import annotations

import contextlib
import hashlib
import tempfile
from pathlib import Path
from typing import Any, Iterator

import numpy as np

_MODELS: dict[str, tuple[Any, Any]] = {}
_CADS: dict[str, Any] = {}


@contextlib.contextmanager
def session(knobs: dict[str, Any]) -> Iterator[None]:
    from . import runtime as r
    from .core import cad
    from .core import config as cfg
    with r._RUNTIME_LOCK:
        saved = {k: getattr(cfg, k) for k in dir(cfg) if k.isupper()}
        loaded = cad._loaded
        try:
            r._apply_knobs(knobs)
            yield
        finally:
            for k, v in saved.items():
                setattr(cfg, k, v)
            cad._loaded = loaded


def model(mesh_path: Path, metres_per_unit: float) -> tuple[Any, Any]:
    """(CAD, compiled PPF table) of the mesh; call inside `session`."""
    from .core import acquire_ppf
    key = _key(mesh_path, metres_per_unit)
    hit = _MODELS.get(key)
    if hit is not None:
        return hit
    built = cad(mesh_path, metres_per_unit)
    compiled = acquire_ppf.compile(built)
    _MODELS[key] = (built, compiled)
    return _MODELS[key]


def _key(mesh_path: Path, metres_per_unit: float) -> str:
    from . import runtime as r
    from .core import config as cfg
    st = Path(mesh_path).stat()
    spec = [str(mesh_path), st.st_mtime_ns, st.st_size, float(metres_per_unit)] + [(k, getattr(cfg, r.KNOBS[k][0])) for k in sorted(r.PREPROCESS_KEYS)]
    return hashlib.sha256(repr(spec).encode()).hexdigest()[:20]


def cad(mesh_path: Path, metres_per_unit: float) -> Any:
    """The CAD of the mesh (surface sampling and raycaster) without the PPF table (the verifiers need no table, K4); call inside `session`."""
    import open3d as o3d
    from .core import cad as core_cad
    from .core import config as cfg
    key = _key(mesh_path, metres_per_unit)
    folder = Path(tempfile.gettempdir()) / "imp-vision-kit-cad" / key
    hit = _CADS.get(key)
    if hit is not None:
        # the session's config names this CAD as a first build does, so what follows (`model`'s PPF table, read by the core's config) finds its
        # mesh and cache folder; the session restores the provider's values when it ends
        cfg.CAD_STL, cfg.CAD_UNITS_TO_M, cfg.CACHE_DIR = folder / "model_surface_m.stl", 1.0, folder
        core_cad._loaded = hit
        return hit
    folder.mkdir(parents=True, exist_ok=True)
    mesh = o3d.io.read_triangle_mesh(str(mesh_path))
    if len(mesh.vertices) == 0 or len(mesh.triangles) == 0:
        raise ValueError(f"mesh {Path(mesh_path).name} has no triangles")
    mesh.scale(float(metres_per_unit), center=(0.0, 0.0, 0.0))
    mesh.compute_vertex_normals()
    metric = folder / "model_surface_m.stl"
    if not o3d.io.write_triangle_mesh(str(metric), mesh):
        raise RuntimeError("the metric mesh cannot be written to the kit's cache")
    cfg.CAD_STL, cfg.CAD_UNITS_TO_M, cfg.CACHE_DIR = metric, 1.0, folder
    core_cad._loaded = None
    _CADS[key] = core_cad.load()
    return _CADS[key]


def _intr(K: np.ndarray, h: int, w: int) -> dict:
    return {"width": int(w), "height": int(h), "fx": float(K[0, 0]), "fy": float(K[1, 1]), "ppx": float(K[0, 2]), "ppy": float(K[1, 2])}


def frame(depth_m: np.ndarray, K: np.ndarray, ir: tuple | None = None) -> Any:
    """`ir` = (left, right, IR intrinsics, T_depth_ir, baseline) of a capture's infrared pair (`CaptureImages.ir_pair`, K5), else a black pair with
    no baseline (the methods that read depth only)."""
    from .core.types import Frame
    h, w = depth_m.shape[:2]
    intr = _intr(K, h, w)
    depth = np.where(np.isfinite(depth_m) & (depth_m > 0), depth_m, np.nan).astype(np.float64)
    if ir is None:
        black = np.zeros((h, w), dtype=np.uint8)
        return Frame(frame_number=0, camera_timestamp_ns=0, host_recv_ns=0, depth=depth, ir_left=black, ir_right=black, depth_intr=intr, ir_intr=intr,
                     baseline_m=0.0)
    left, right, K_ir, T_depth_ir, baseline = ir
    return Frame(frame_number=0, camera_timestamp_ns=0, host_recv_ns=0, depth=depth, ir_left=left, ir_right=right, depth_intr=intr,
                 ir_intr=_intr(np.asarray(K_ir, float), *left.shape[:2]), T_depth_ir=np.asarray(T_depth_ir, float), baseline_m=float(baseline))

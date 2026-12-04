"""The offline half: everything derivable from the CAD alone.

One CAD object serves every method. Acquisition methods compile their own extra
structures on top (a PPF hash, a template bank) and cache them separately, but
the mesh, the sampled surface and the raycaster are shared so that two methods
are never comparing different CADs.

Cache keys include the STL mtime, so editing the model invalidates everything
derived from it without anyone having to remember to clear a directory.
"""

import hashlib
import time

import numpy as np
import open3d as o3d

from . import config as cfg

_EPS = 1e-12


def stl_key(*extra):
    st = cfg.CAD_STL.stat()
    raw = "|".join([str(cfg.CAD_STL), str(st.st_mtime_ns), str(st.st_size)]
                   + [str(e) for e in extra])
    return hashlib.sha256(raw.encode()).hexdigest()[:16]


class CAD:
    """Mesh, sampled surface, and an Embree BVH over the triangles.

    Raycasting, not point splatting, is the renderer everywhere in the lab.
    Splatting quantises the surface at the model spacing (2 mm here, which is
    2.7 px at 480 mm) and that is the very scale the refiners are trying to
    beat.
    """

    def __init__(self, mesh, points, normals):
        self.mesh = mesh
        self.points = points
        self.normals = normals
        self.diameter = float(np.linalg.norm(points.max(0) - points.min(0)))
        self.extent_mm = (points.max(0) - points.min(0)) * 1e3
        self.centroid = points.mean(0)
        self._scene = None
        self._cache = {}
        self._rays = {}

    # --- sampled surface ---------------------------------------------------
    def cloud(self, voxel):
        if voxel not in self._cache:
            full = o3d.geometry.PointCloud()
            full.points = o3d.utility.Vector3dVector(self.points)
            full.normals = o3d.utility.Vector3dVector(self.normals)
            self._cache[voxel] = full.voxel_down_sample(voxel)
        return self._cache[voxel]

    def features(self, voxel, radius):
        key = ("f", voxel, radius)
        if key not in self._cache:
            self._cache[key] = o3d.pipelines.registration.compute_fpfh_feature(
                self.cloud(voxel),
                o3d.geometry.KDTreeSearchParamHybrid(radius=radius, max_nn=150))
        return self._cache[key]

    def visible_mask(self, pose):
        pts = (pose[:3, :3] @ self.points.T).T + pose[:3, 3]
        nrm = (pose[:3, :3] @ self.normals.T).T
        facing = np.einsum("ij,ij->i", nrm, -pts) > 0.0
        if not cfg.HIDDEN_POINT_REMOVAL or facing.sum() < 10:
            return facing
        sub = o3d.geometry.PointCloud()
        sub.points = o3d.utility.Vector3dVector(pts[facing])
        _, idx = sub.hidden_point_removal([0.0, 0.0, 0.0],
                                          self.diameter * cfg.HPR_RADIUS_MULT)
        mask = np.zeros(len(self.points), bool)
        mask[np.flatnonzero(facing)[np.asarray(idx)]] = True
        return mask

    # --- raycasting --------------------------------------------------------
    def scene(self):
        if self._scene is None:
            self._scene = o3d.t.geometry.RaycastingScene()
            self._scene.add_triangles(
                o3d.t.geometry.TriangleMesh.from_legacy(self.mesh))
        return self._scene

    def _pixel_rays(self, box, intr, stride):
        y0, y1, x0, x1 = box
        key = (y0, y1, x0, x1, stride, intr["fx"], intr["fy"],
               intr["ppx"], intr["ppy"])
        if key not in self._rays:
            v, u = np.mgrid[y0:y1:stride, x0:x1:stride]
            if len(self._rays) > 12:
                self._rays.clear()
            self._rays[key] = np.stack(
                [(u - intr["ppx"]) / intr["fx"],
                 (v - intr["ppy"]) / intr["fy"],
                 np.ones_like(u, dtype=np.float64)], -1)
        return self._rays[key]

    def window(self, pose, intr, pad=12):
        """Pixel box the CAD occupies at `pose`, clipped to the frame."""
        c = self.points @ pose[:3, :3].T + pose[:3, 3]
        z = np.maximum(c[:, 2], 1e-6)
        u = c[:, 0] / z * intr["fx"] + intr["ppx"]
        v = c[:, 1] / z * intr["fy"] + intr["ppy"]
        x0 = int(np.clip(u.min() - pad, 0, intr["width"] - 2))
        x1 = int(np.clip(u.max() + pad, x0 + 2, intr["width"]))
        y0 = int(np.clip(v.min() - pad, 0, intr["height"] - 2))
        y1 = int(np.clip(v.max() + pad, y0 + 2, intr["height"]))
        return y0, y1, x0, x1

    def raycast(self, pose, box, intr, stride=1):
        """Exact depth, normal and surface point over `box`, in camera frame.

        Rays are transformed into the model frame rather than the mesh into the
        camera frame, so the BVH is built once for the life of the process.
        """
        d_cam = self._pixel_rays(box, intr, stride)
        R, t = pose[:3, :3], pose[:3, 3]
        rays = np.empty(d_cam.shape[:2] + (6,), np.float32)
        rays[..., :3] = -R.T @ t
        rays[..., 3:] = d_cam @ R
        ans = self.scene().cast_rays(o3d.core.Tensor(rays))
        t_hit = ans["t_hit"].numpy().astype(np.float64)
        n_mdl = ans["primitive_normals"].numpy().astype(np.float64)

        hit = np.isfinite(t_hit)
        Z = np.where(hit, t_hit, np.nan)       # ray dz is 1, so t_hit IS Z
        P = d_cam * Z[..., None]
        N = n_mdl @ R.T
        N[np.einsum("ijk,ijk->ij", N, d_cam) > 0.0] *= -1.0
        return Z, N, P, hit

    def render(self, pose, intr, pad=12, stride=1):
        """Full-frame depth/normal render. Prefer raycast + window when hot."""
        box = self.window(pose, intr, pad)
        Z, N, P, hit = self.raycast(pose, box, intr, stride)
        depth = np.full((intr["height"], intr["width"]), np.nan)
        y0, _, x0, _ = box
        depth[y0:y0 + Z.shape[0] * stride:stride,
              x0:x0 + Z.shape[1] * stride:stride] = Z
        return depth, (Z, N, P, hit, box)


def _sample(mesh, spacing):
    area = mesh.get_surface_area()
    n = max(1000, int(area / (spacing * spacing * 0.866)))
    print(f"[cad] surface {area * 1e6:.0f} mm^2 -> {n} points at "
          f"{spacing * 1e3:.1f} mm")
    t0 = time.perf_counter()
    cloud = mesh.sample_points_poisson_disk(
        n, use_triangle_normal=cfg.MODEL_NORMALS_FROM_CAD)
    print(f"[cad] poisson-disk {time.perf_counter() - t0:.1f} s")
    return cloud


_loaded = None


def load():
    global _loaded
    if _loaded is not None:
        return _loaded

    cfg.CACHE_DIR.mkdir(exist_ok=True)
    if not cfg.CAD_STL.exists():
        raise FileNotFoundError(cfg.CAD_STL)
    mesh = o3d.io.read_triangle_mesh(str(cfg.CAD_STL))
    if cfg.CAD_UNITS_TO_M != 1.0:
        mesh.scale(cfg.CAD_UNITS_TO_M, center=(0.0, 0.0, 0.0))
    mesh.compute_vertex_normals()

    path = cfg.CACHE_DIR / f"cad_{stl_key(cfg.MODEL_SPACING, cfg.MODEL_NORMALS_FROM_CAD)}.npz"
    if path.exists():
        d = np.load(path)
        _loaded = CAD(mesh, d["points"], d["normals"])
        print(f"[cad] cache hit {path.name}: {len(_loaded.points)} pts, "
              f"extent {np.round(_loaded.extent_mm, 1).tolist()} mm")
        return _loaded

    cloud = _sample(mesh, cfg.MODEL_SPACING)
    points = np.asarray(cloud.points).copy()
    if cfg.MODEL_NORMALS_FROM_CAD and cloud.has_normals():
        normals = np.asarray(cloud.normals).copy()
    else:
        cloud.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(
            radius=cfg.M0_NORMAL_RADIUS, max_nn=50))
        cloud.orient_normals_consistent_tangent_plane(30)
        normals = np.asarray(cloud.normals).copy()
    np.savez_compressed(path, points=points, normals=normals)
    _loaded = CAD(mesh, points, normals)
    print(f"[cad] built {path.name}: {len(points)} pts, "
          f"extent {np.round(_loaded.extent_mm, 1).tolist()} mm")
    return _loaded


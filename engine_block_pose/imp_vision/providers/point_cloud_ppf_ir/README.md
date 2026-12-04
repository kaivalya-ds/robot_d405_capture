# `point_cloud(ppf+ir)`

Generic one-shot 6-DoF pose estimation from one synchronized depth + stereo-IR
frame. The stages are PPF global acquisition, organized-depth refinement (r1),
stereo-IR photometric refinement (r0), then shared geometric verification.

## Object folder

Set `object_folder` to any writable object directory and optionally set
`cad_file` to an STL, STEP, or STP path relative to it. If `cad_file` is empty,
the module checks `model_surface.stl`, `<folder-name>.stl`, then other STL/STEP
files in the folder. Set `cad_units` to `mm`, `m`, or `auto`.

The first preparation creates:

```text
<object_folder>/vision_cache/point_cloud_ppf_ir/<content-hash>/
  manifest.json
  model_surface_m.stl
  cad_*.npz
  ppf_*.npz
```

The hash includes the source CAD bytes, units/scale, STEP tessellation settings,
and every model-side PPF knob. An unchanged object reuses the bundle from disk;
changing a runtime-only refinement or acceptance knob does not rebuild it.
Concurrent processes use a per-bundle file lock so only one builds a new bundle.

STEP support uses `gmsh`, which is included in both dependency manifests.

## Minimal task parameters

```json
{
  "module": "point_cloud(ppf+ir)",
  "params": {
    "object_folder": "/path/to/applications/fanuc-pick/objects/my_part",
    "cad_file": "my_part.step",
    "cad_units": "mm",
    "depth_min_m": 0.07,
    "depth_max_m": 0.40,
    "accept_confidence": 0.10,
    "ppf_max_references": 400
  }
}
```

All PPF, verification, depth-r1, and IR-r0 tuning controls are exported through
the engine parameter registry. `PointCloudPpfIrModule.prewarm(params)` may be
called before capture; otherwise preparation happens on the first inference.

The method requires Camera Core metadata fields `depth_intrinsics`,
`ir_intrinsics`, `T_depth_ir`, and `ir_baseline_m`. It rejects mismatched SHM
sequence IDs rather than combining depth and IR from different captures.

## Result

At most one match is returned. `pose_matrix` is
`T_depth_camera_from_object`, translation is metres, and quaternion fields use
`[x, y, z, w]`. Rejected results are terminal and contain stage timings and an
explicit error code.

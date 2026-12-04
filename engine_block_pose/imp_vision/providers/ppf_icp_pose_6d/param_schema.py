"""Curated parameter registry for ppf_icp_pose_6d.

This file is the ONE place that states the default of each declared parameter (V6, WP-CAPTEST). A run fills every key the request omits
from `DEFAULTS` (`with_defaults`); prewarm and the readiness probe fill from `prewarm_defaults()` (`with_prewarm_defaults`). The
runtime's own fallbacks, reached only for a given value that is not usable (None, or a string where a number is expected), read
`FALLBACKS`, in a run as in prewarm: that was the code fallback on 2026-11-27, so such a value behaves as before.

The values are the ones in effect on 2026-11-27, so stating them here changed no behaviour for an omitted key: a run got the shipped
`engine.json` layer, else the code fallback (`DEFAULTS`); prewarm and the probe never got the `engine.json` layer, so they got the code
fallback (`PREWARM_DEFAULTS` holds the ones that differ from `DEFAULTS`). `manifest/providers/ppf_icp_pose_6d.parameters.schema.json`
states the types and bounds of the same keys.
"""

from imp_vision.runtime.legacy_param_keys import LEGACY_KEYS

GROUPS = [
    {"id": "model", "title": "Model & assets"},
    {"id": "detection", "title": "Detection (YOLO)"},
    {"id": "selection", "title": "Candidate selection"},
    {"id": "ppf", "title": "PPF matching"},
    {"id": "icp", "title": "ICP refinement"},
    {"id": "session", "title": "Session / cadence"},
    {"id": "debug", "title": "Debug & outputs"},
]

PARAMS = [
    {"key": "object_folder", "label": "Object folder", "type": "string", "default": "",
     "group": "model", "scope": "task", "description": "Object folder with the mesh and the segmenter weights."},
    {"key": "mesh_units", "label": "Mesh units", "type": "enum", "choices": ["mm", "m"], "accepts": [""], "match": "strip_lower",
     "default": "mm", "group": "model", "scope": "object", "description": "Units of the object mesh."},
    {"key": "mesh_scale", "label": "Mesh scale", "type": "number", "default": 1.0,
     "min": 0.001, "step": 0.01, "group": "model", "scope": "object", "description": "Extra scale applied to the object mesh after its units."},

    {"key": "yolo_conf", "label": "YOLO confidence", "type": "number", "default": 1.0,
     "min": 0.0, "max": 1.0, "step": 0.01, "group": "detection", "scope": "object", "description": "Least detector score a mask is kept with."},
    {"key": "yolo_device", "label": "Segmentation device", "type": "string", "default": "cpu",
     "group": "detection", "scope": "object", "advanced": True,
     "description": "Device of the YOLO segmentation (for example cpu, cuda:0). `segmentation_device` wins when given."},

    {"key": "selection_mode", "label": "Selection mode", "type": "enum",
     "choices": ["high_confidence_highest_z", "top_k_highest_z", "lowest_z_front",
                  "highest_segmentation_score"], "accepts": [""], "match": "strip_lower",
     "default": "high_confidence_highest_z", "group": "selection", "scope": "object", "description": "Order the candidates are tried in."},
    {"key": "selection_top_k", "label": "Top-K pool", "type": "integer", "default": 5,
     "min": 1, "group": "selection", "scope": "object", "description": "Candidates kept in the pool the selection picks from."},
    {"key": "selection_min_confidence", "label": "Min confidence", "type": "number",
     "default": 0.5, "min": 0.0, "max": 1.0, "step": 0.01, "group": "selection",
     "scope": "object", "description": "Least detector score a candidate is posed with."},
    {"key": "container_roi", "label": "Region of interest", "type": "json", "default": None, "group": "selection", "scope": "task",
     "schema": {"type": "object", "properties": {"obb_points_uv": {"type": "array", "minItems": 4, "maxItems": 4, "items": {
         "type": "array", "minItems": 2, "maxItems": 2, "items": {"type": "number"}}}}, "required": ["obb_points_uv"]},
     "description": "Image-space region the detections must lie inside: {\"obb_points_uv\": four [u, v] corners in pixels}. Absent: no region filter. The estimator applies it; the older key name is still read."},

    {"key": "ppf_relative_sampling_step", "label": "Relative sampling step", "type": "number",
     "default": 0.025, "min": 0.001, "step": 0.001, "group": "ppf", "scope": "object",
     "description": "Model sampling step relative to object diameter."},
    {"key": "ppf_relative_distance_step", "label": "Relative distance step", "type": "number",
     "default": 0.025, "min": 0.001, "step": 0.001, "group": "ppf", "scope": "object", "description": "PPF distance step relative to the object diameter."},
    {"key": "ppf_num_angles", "label": "Angle bins", "type": "integer", "default": 36,
     "min": 1, "group": "ppf", "scope": "object", "description": "Angle bins of the PPF feature."},
    {"key": "ppf_scene_sample_step", "label": "Scene sample step", "type": "number",
     "default": 0.04, "min": 0.001, "step": 0.001, "group": "ppf", "scope": "object", "description": "Scene sampling step relative to the object diameter."},
    {"key": "ppf_scene_distance", "label": "Scene distance", "type": "number",
     "default": 0.02, "min": 0.001, "step": 0.001, "group": "ppf", "scope": "object", "description": "Scene reference point distance relative to the object diameter."},
    {"key": "ppf_search_position_threshold", "label": "Search position threshold",
     "type": "number", "default": 0.015, "group": "ppf", "scope": "object", "advanced": True, "description": "Position distance that joins PPF pose hypotheses into one cluster."},
    {"key": "ppf_search_rotation_threshold", "label": "Search rotation threshold",
     "type": "number", "default": 0.087, "group": "ppf", "scope": "object", "advanced": True, "description": "Rotation distance (radians) that joins PPF pose hypotheses into one cluster."},
    {"key": "ppf_weighted_clustering", "label": "Weighted clustering", "type": "boolean",
     "default": True, "group": "ppf", "scope": "object", "advanced": True, "description": "Weight pose clusters by their votes."},
    {"key": "ppf_model_sample_points", "label": "Model sample points", "type": "integer",
     "default": 8000, "min": 0, "group": "ppf", "scope": "object", "advanced": True, "description": "Points sampled from the mesh for the PPF model."},
    {"key": "ppf_scene_max_points", "label": "Scene max points", "type": "integer",
     "default": 12000, "min": 0, "group": "ppf", "scope": "object", "advanced": True, "description": "Most scene points the PPF match uses; 0 means no limit."},
    {"key": "ppf_normal_neighbors", "label": "Normal neighbors", "type": "integer",
     "default": 24, "min": 1, "group": "ppf", "scope": "object", "advanced": True, "description": "Neighbours used to estimate scene normals."},
    {"key": "ppf_min_votes", "label": "Min votes", "type": "integer", "default": 800,
     "min": 0, "group": "ppf", "scope": "object", "advanced": True, "description": "Fewest votes a PPF hypothesis needs."},
    {"key": "ppf_min_vote_ratio", "label": "Min vote ratio", "type": "number", "default": 0.2,
     "min": 0.0, "max": 1.0, "step": 0.01, "group": "ppf", "scope": "object",
     "advanced": True, "description": "Least share of the best hypothesis's votes another hypothesis needs."},
    {"key": "ppf_max_hypotheses", "label": "Max hypotheses", "type": "integer", "default": 30,
     "min": 1, "group": "ppf", "scope": "object", "advanced": True, "description": "PPF hypotheses refined by ICP at most."},
    {"key": "ppf_scene_voxel_size_m", "label": "Scene voxel size", "type": "number",
     "default": 0.0015, "min": 0.0, "step": 0.0005, "unit": "m", "group": "ppf", "scope": "object",
     "advanced": True, "description": "Voxel size the scene cloud is thinned to before the PPF match; 0 keeps every point."},
    {"key": "ppf_scene_min_points", "label": "Scene min points", "type": "integer", "default": 200,
     "min": 16, "group": "ppf", "scope": "object", "advanced": True, "description": "Fewest scene points the PPF match runs with."},

    {"key": "icp_enabled", "label": "ICP refinement", "type": "boolean", "default": True,
     "group": "icp", "scope": "object", "description": "Refine the PPF pose with ICP."},
    {"key": "icp_iterations", "label": "Iterations", "type": "integer", "default": 100,
     "min": 1, "group": "icp", "scope": "object", "description": "Iterations of the fine ICP pass."},
    {"key": "icp_tolerance", "label": "Tolerance", "type": "number", "default": 0.005,
     "min": 0.0, "step": 0.001, "group": "icp", "scope": "object", "description": "Convergence tolerance of the fine ICP pass."},
    {"key": "icp_rejection_scale", "label": "Rejection scale", "type": "number",
     "default": 1.5, "min": 0.0, "step": 0.1, "group": "icp", "scope": "object",
     "advanced": True, "description": "Rejection scale of the fine ICP pass."},
    {"key": "icp_num_levels", "label": "Pyramid levels", "type": "integer", "default": 8,
     "min": 1, "group": "icp", "scope": "object", "advanced": True, "description": "Pyramid levels of the fine ICP pass."},
    {"key": "icp_sample_type", "label": "Sample type", "type": "enum", "choices": ["uniform", "gelfand"],
     "schema": {"enum": ["uniform", "gelfand", 0, 1]}, "match": "strip_lower", "default": "uniform", "group": "icp", "scope": "object", "advanced": True,
     "description": "uniform or gelfand; the integers 0 (uniform) and 1 (gelfand) are read too."},
    {"key": "icp_num_max_corr", "label": "Max correspondences", "type": "integer",
     "default": 4, "min": 1, "group": "icp", "scope": "object", "advanced": True, "description": "Correspondences per point of the ICP pass."},
    {"key": "icp_max_residual_m", "label": "Max residual", "type": "number", "default": 0.012,
     "min": 0.0, "step": 0.001, "unit": "m", "group": "icp", "scope": "object",
     "advanced": True, "description": "Largest ICP residual a pose is accepted with."},

    {"key": "first_frame_timeout_s", "label": "First frame timeout", "type": "number",
     "default": 0.0, "min": 0.0, "unit": "s", "group": "session", "scope": "object",
     "description": "Seconds a request waits for its first frame before it ends; 0 waits without limit. Read by the engine for every module."},
    {"key": "max_no_candidate_frames", "label": "Max no-candidate frames", "type": "integer",
     "default": 1, "min": 1, "group": "session", "scope": "object", "description": "Frames without a candidate before the request ends with no result."},

    {"key": "save_outputs", "label": "Save vision outputs", "type": "boolean",
     "default": False, "group": "debug", "scope": "debug", "description": "Write the debug files of each run."},
    {"key": "timing_log_enabled", "label": "Timing log", "type": "boolean", "default": False,
     "group": "debug", "scope": "debug", "aliases": ["enable_timing_log", "run_timing", "timing"],
     "description": "The older keys in `aliases` are still read; when this key is not given, the first alias given decides."},

    # --- declared 2026-11-28 (V4, WP-CAPTEST): every other key the provider reads. A default of None means the value is derived as the
    # description says (it is not filled); any other default is the value the code used before, now read from this table. ---
    {"key": "object_id", "label": "Object id", "type": "string", "default": "", "group": "model", "scope": "object",
     "description": "Label reported on each pose and used to find the object's files. Empty: the object folder's label."},
    {"key": "label_override", "label": "Asset label", "type": "string", "default": None, "group": "model", "scope": "object", "advanced": True,
     "description": "Name the object's files are looked up by; wins over object_id."},
    {"key": "segmentation_model_path", "label": "Segmenter weights", "type": "string", "default": None, "group": "model", "scope": "object",
     "description": "YOLO-seg or SAM weights. Absent: the object folder's own weights."},
    {"key": "mesh_extension_priority", "label": "Mesh file order", "type": "json", "default": [".glb", ".obj", ".stl"], "group": "model",
     "scope": "object", "advanced": True, "schema": {"type": "array", "minItems": 1, "items": {"type": "string"}},
     "description": "Mesh file extensions tried in this order when the object folder holds several."},
    {"key": "axis", "label": "Object axis", "type": "json", "default": [0.0, 0.0, 1.0], "group": "model", "scope": "object", "advanced": True,
     "schema": {"type": "array", "minItems": 3, "maxItems": 3, "items": {"type": "number"}},
     "description": "Object axis [x, y, z] in the object frame reported with each pose (normalised)."},
    {"key": "input_color_order", "label": "Input colour order", "type": "enum", "choices": ["bgr", "rgb"], "match": "lower", "default": "bgr", "group": "model",
     "scope": "object", "advanced": True, "description": "Channel order of the colour image the provider is given."},
    {"key": "depth_min_m", "label": "Minimum depth", "type": "number", "default": None, "min": 0.0, "unit": "m", "group": "selection",
     "scope": "task", "description": "Nearer depth is dropped before the scene cloud is built. Absent: no near limit."},
    {"key": "depth_max_m", "label": "Maximum depth", "type": "number", "default": None, "min": 0.0, "unit": "m", "group": "selection",
     "scope": "task", "description": "Farther depth is dropped (scene cloud, safety cloud, debug). Absent: no far limit."},
    {"key": "processing_max_width", "label": "Processing width", "type": "integer", "default": 1280, "min": 1, "unit": "px",
     "group": "detection", "scope": "object", "advanced": True, "description": "Wider images are scaled down to this width before processing."},
    {"key": "processing_max_height", "label": "Processing height", "type": "integer", "default": 720, "min": 1, "unit": "px",
     "group": "detection", "scope": "object", "advanced": True, "description": "Taller images are scaled down to this height before processing."},
    {"key": "segmentation_backend", "label": "Segmenter backend", "type": "enum",
     "choices": ["auto", "yolo", "yolov8", "yolov11", "sam", "sam2", "sam3", "ultralytics_sam"], "accepts": [""], "match": "strip_lower",
     "default": "auto", "group": "detection",
     "scope": "object", "advanced": True, "description": "auto: SAM when the weights file name names SAM, else YOLO-seg."},
    {"key": "segmentation_device", "label": "Segmenter device", "type": "string", "default": None, "group": "detection", "scope": "object",
     "advanced": True, "description": "Device of the segmentation (cpu, cuda:0). Absent: yolo_device."},
    {"key": "yolo_imgsz", "label": "YOLO image size", "type": "integer", "default": 1024, "min": 32, "unit": "px", "group": "detection",
     "scope": "object", "advanced": True, "description": "Image size the segmentation network runs at."},
    {"key": "retina_masks", "label": "Full-resolution masks", "type": "boolean", "default": True, "group": "detection", "scope": "object",
     "advanced": True, "description": "Masks at the image resolution instead of the network's."},
    {"key": "selection_high_confidence_gate", "label": "High-confidence gate", "type": "number", "default": 0.8, "min": 0.0, "max": 1.0,
     "group": "selection", "scope": "object", "description": "Score that counts as high confidence for selection_mode high_confidence_highest_z."},
    {"key": "selection_min_area_px", "label": "Min mask area", "type": "number", "default": None, "min": 0.0, "unit": "px", "group": "selection",
     "scope": "object", "description": "Smallest mask area a candidate may have. Absent or 0: selection_min_area_ratio of the image."},
    {"key": "selection_max_area_px", "label": "Max mask area", "type": "number", "default": None, "min": 0.0, "unit": "px", "group": "selection",
     "scope": "object", "description": "Largest mask area a candidate may have. Absent or 0: selection_max_area_ratio of the image."},
    {"key": "selection_min_area_ratio", "label": "Min mask area ratio", "type": "number", "default": 0.0, "min": 0.0, "max": 1.0,
     "group": "selection", "scope": "object", "description": "Smallest mask area as a share of the image; 0 means no limit."},
    {"key": "selection_max_area_ratio", "label": "Max mask area ratio", "type": "number", "default": 0.0, "min": 0.0, "max": 1.0,
     "group": "selection", "scope": "object", "description": "Largest mask area as a share of the image; 0 means no limit."},
    {"key": "all_poses_mode", "label": "All poses", "type": "boolean", "default": False, "group": "selection", "scope": "object",
     "description": "Estimate a pose for every kept candidate instead of one."},
    {"key": "all_poses_max", "label": "All poses limit", "type": "integer", "default": 20, "min": 1, "group": "selection", "scope": "object",
     "description": "Most poses all_poses_mode returns."},
    {"key": "segmented_cluster_filter_enabled", "label": "Mask depth clusters", "type": "boolean", "default": False, "group": "selection",
     "scope": "object", "advanced": True, "description": "Keep only the largest depth cluster inside the mask before the scene cloud is built."},
    {"key": "segmented_cluster_distance_m", "label": "Mask cluster distance", "type": "number", "default": 0.03, "min": 0.0, "unit": "m",
     "group": "selection", "scope": "object", "advanced": True, "description": "Depth distance that joins mask pixels into one cluster."},
    {"key": "segmented_cluster_min_points", "label": "Mask cluster min points", "type": "integer", "default": 48, "min": 0,
     "group": "selection", "scope": "object", "advanced": True, "description": "Fewest points of a kept mask cluster."},
    {"key": "segmented_cluster_min_ratio", "label": "Mask cluster min share", "type": "number", "default": 0.01, "min": 0.0, "max": 1.0,
     "group": "selection", "scope": "object", "advanced": True, "description": "Least share of the mask's points a kept cluster holds."},
    {"key": "scene_cluster3d_enabled", "label": "Largest 3D cluster", "type": "boolean", "default": True, "group": "ppf", "scope": "object",
     "advanced": True, "description": "Keep only the largest 3D-connected cluster of the scene cloud."},
    {"key": "scene_cluster3d_distance_m", "label": "3D cluster distance", "type": "number", "default": None, "min": 0.0, "unit": "m",
     "group": "ppf", "scope": "object", "advanced": True, "description": "Distance that joins scene points into one cluster. Absent: from the object size."},
    {"key": "scene_cluster3d_min_ratio", "label": "3D cluster min share", "type": "number", "default": None, "min": 0.0, "max": 1.0,
     "group": "ppf", "scope": "object", "advanced": True, "description": "Least share of the points the kept cluster holds. Absent: from the object size."},
    {"key": "scene_z_band_filter_enabled", "label": "Depth band filter", "type": "boolean", "default": True, "group": "ppf", "scope": "object",
     "advanced": True, "description": "Drop scene points outside a band around the median depth."},
    {"key": "scene_z_band_mad_k", "label": "Depth band width (MAD)", "type": "number", "default": None, "min": 0.0, "group": "ppf",
     "scope": "object", "advanced": True, "description": "Half width of the band in median absolute deviations. Absent: from the object size."},
    {"key": "scene_z_band_min_half_width_m", "label": "Depth band min half width", "type": "number", "default": None, "min": 0.0, "unit": "m",
     "group": "ppf", "scope": "object", "advanced": True, "description": "Narrowest half width of the band. Absent: from the object size."},
    {"key": "scene_z_band_max_half_width_m", "label": "Depth band max half width", "type": "number", "default": None, "min": 0.0, "unit": "m",
     "group": "ppf", "scope": "object", "advanced": True, "description": "Widest half width of the band. Absent: from the object size."},
    {"key": "scene_sor_enabled", "label": "Outlier removal", "type": "boolean", "default": True, "group": "ppf", "scope": "object",
     "advanced": True, "description": "Statistical outlier removal on the scene cloud."},
    {"key": "scene_sor_k", "label": "Outlier neighbours", "type": "integer", "default": 16, "min": 1, "group": "ppf", "scope": "object",
     "advanced": True, "description": "Neighbours of the statistical outlier removal."},
    {"key": "scene_sor_std_ratio", "label": "Outlier deviation", "type": "number", "default": None, "min": 0.0, "group": "ppf", "scope": "object",
     "advanced": True, "description": "Standard deviations beyond which a point is an outlier. Absent: from the object size."},
    {"key": "ppf_orthonormalize_pose", "label": "Orthonormalise PPF pose", "type": "boolean", "default": True, "group": "ppf",
     "scope": "object", "advanced": True, "description": "Remove scale from a PPF hypothesis's rotation before ICP."},
    {"key": "icp_coarse_iterations", "label": "Coarse ICP iterations", "type": "integer", "default": 50, "min": 1, "group": "icp",
     "scope": "object", "advanced": True, "description": "Iterations of the coarse ICP pass before the fine one."},
    {"key": "icp_coarse_rejection_scale", "label": "Coarse ICP rejection scale", "type": "number", "default": 3.0, "min": 0.0, "group": "icp",
     "scope": "object", "advanced": True, "description": "Rejection scale of the coarse ICP pass."},
    {"key": "icp_coarse_num_levels", "label": "Coarse ICP levels", "type": "integer", "default": 4, "min": 1, "group": "icp",
     "scope": "object", "advanced": True, "description": "Pyramid levels of the coarse ICP pass."},
    {"key": "icp_coarse_tolerance", "label": "Coarse ICP tolerance", "type": "number", "default": 0.02, "min": 0.0, "group": "icp",
     "scope": "object", "advanced": True, "description": "Tolerance of the coarse ICP pass."},
    {"key": "safety_pcd_voxel_size_m", "label": "Safety cloud voxel", "type": "number", "default": 0.003, "min": 0.0, "unit": "m",
     "group": "debug", "scope": "task", "description": "Voxel size the safety cloud is thinned to."},
    {"key": "safety_pcd_max_points", "label": "Safety cloud points", "type": "integer", "default": 20000, "min": 1, "group": "debug",
     "scope": "task", "description": "Most points in the safety cloud."},
    {"key": "output_root", "label": "Debug folder", "type": "string", "default": None, "group": "debug", "scope": "debug",
     "description": "Folder the debug files go to (inside the data root). Absent: Vision's default output folder."},
    {"key": "save_pose_3d_assets", "label": "Save 3D pose files", "type": "boolean", "default": True, "group": "debug", "scope": "debug",
     "description": "With save_outputs, write the 3D files of the chosen pose."},
    {"key": "render_all_poses_3d", "label": "3D files of all poses", "type": "boolean", "default": True, "group": "debug", "scope": "debug",
     "description": "With save_outputs and all_poses_mode, write the 3D files of every pose."},
    {"key": "timing", "label": "Timing (older form)", "type": "json", "default": None, "group": "debug", "scope": "debug",
     "schema": {"type": "object"}, "description": "Older form of timing_log_enabled: {\"enabled\": true}; read only when no timing key is given."},
    {"key": "timing_run_id", "label": "Timing run id", "type": "string", "default": "", "group": "debug", "scope": "debug",
     "description": "Run the timing log is filed under. Empty: from the request id."},
    {"key": "timing_log_path", "label": "Timing log file", "type": "string", "default": None, "group": "debug", "scope": "debug",
     "description": "Timing log file (inside the data root). Absent: vision/runs/<run id>/run_timing.jsonl."},
]

DEFAULTS = {p["key"]: p["default"] for p in PARAMS if p.get("default") is not None}
"""What a run uses for a key the request omits."""

PREWARM_DEFAULTS = {
    "yolo_conf": 0.2, "yolo_device": None, "selection_min_confidence": 0.2,
    "ppf_scene_sample_step": 0.05, "ppf_scene_distance": 0.015, "ppf_search_position_threshold": 0.02,
    "ppf_weighted_clustering": False, "ppf_model_sample_points": 1500, "ppf_max_hypotheses": 20,
    "ppf_scene_voxel_size_m": 0.002, "ppf_scene_min_points": 128,
    "icp_iterations": 80, "icp_rejection_scale": 4.0, "icp_num_levels": 6, "icp_num_max_corr": 1, "icp_max_residual_m": 0.03,
}
"""Where prewarm and the readiness probe use another value than a run for an omitted key (their code fallback of 2026-11-27; they
never got the `engine.json` layer). `yolo_device` None lets the segmenter choose its device."""

FALLBACKS = {**DEFAULTS, **PREWARM_DEFAULTS}
"""What the code uses for a given value that is not usable (None, or not a number where one is expected), in a run and in prewarm alike.
It is the code fallback of 2026-11-27 (equal to `prewarm_defaults()`): a run's omitted key gets `DEFAULTS`, but a run's unusable value
got the code fallback, not the engine.json value, and still does (for example icp_iterations: omitted 100, given "many" 80)."""

# an alias's own older name (runtime/legacy_param_keys.py) counts as that alias
_ALIASES = {p["key"]: tuple(name for a in p.get("aliases") or () for name in (a, LEGACY_KEYS.get(a)) if name) for p in PARAMS}


def defaults() -> dict:
    """What a run uses for every declared parameter that has a default (a fresh copy)."""
    return dict(DEFAULTS)


def prewarm_defaults() -> dict:
    """What prewarm and the readiness probe use for every declared parameter that has a default (a fresh copy)."""
    return {**DEFAULTS, **PREWARM_DEFAULTS}


def _fill(params, table: dict) -> dict:
    given = dict(params or {})
    merged = {k: v for k, v in table.items() if not any(a in given for a in _ALIASES.get(k, ()))}
    merged.update(given)
    return merged


def with_defaults(params) -> dict:
    """`params` over `DEFAULTS` (a run): a key the caller gives wins, a key it omits gets its default.
    A key whose older alias the caller gives is not filled, so the alias still decides as before."""
    return _fill(params, DEFAULTS)


def with_prewarm_defaults(params) -> dict:
    """`params` over `prewarm_defaults()` (prewarm and the readiness probe), with the same rules as `with_defaults`."""
    return _fill(params, prewarm_defaults())

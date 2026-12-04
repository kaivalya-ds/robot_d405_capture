# Engine block pose benchmark (RealSense D435F)

Benchmarks IMP Vision's CAD-only pose methods on the engine block against
AprilTag-jig ground truth, from clips recorded live with a D435F.

```
engine_block_pose/
  capture_d435f.py      record a clip: colour + depth + IR pair + calibration (live preview with GT overlay)
  gt_from_capture.py    tag GT for a clip -> depth frame; depth checks; optional GT adjustment (ICP / by hand)
  benchmark.py          run every method on a clip, score against its GT, overlays + summary.csv
  run_pose.py           standalone runner for the methods (one frame in, poses out)
  params/engine_block.json   per-method tuning
  imp_vision/           vendored subset of IMP Vision used by run_pose.py
  captures/             recorded clips (git-ignored)
```

Object frame, mesh and jig live with the other objects:
[`pose_gt/objects/engine_block/`](../pose_gt/objects/engine_block/). The mesh
`engine_block.stl` is re-exported in the bore-circle frame the design team uses
(origin = bore centre on the gasket face, +Z along the bore toward the liner,
+Y up off the jig, +X toward the big fins); `engine_block_raw.stl` is the
original and `frame_definition.json` the transform between them. Every method is
run with `engine_block.stl`, so method poses and GT share one object frame.

## Environment

The methods need OpenCV **4.10 contrib** (`cv2.ppf_match_3d` is empty in OpenCV
5), so they get their own env:

```
conda create -n engine-pose python=3.11 -y
conda activate engine-pose
pip install -r requirements.txt
```

## Workflow

```
python capture_d435f.py                                  # preview; SPACE records 30 framesets
python gt_from_capture.py captures/<clip>                # gt.json + overlays
python benchmark.py captures/<clip>                      # frame 0, every method
python benchmark.py captures/<clip> --frames all         # every frame
```

**Capture.** 1920x1080 colour, 1280x720 depth + IR left/right, emitter on.
Keep the scene still while recording. `calibration.json` holds every intrinsic,
`T_depth_from_color`, the IR baseline and the sensor settings;
`intrinsics_depth.json` is the depth intrinsics in `run_pose.py`'s format.

**Ground truth.** The jig (6 x 30 mm tag36h11, ids 0-5, `jig1_config.json`) is
solved in every colour frame with the `pose_gt/live_overlay.py` solver, averaged
over the clip, and moved into the depth camera frame, which is the frame the methods
report in. Two checks against the clip's median depth:

- *tag-plane check*: measured depth on the printed tags vs the tag GT. It does
  not depend on the part, so an offset here is depth bias (or colour/depth
  extrinsic error). On the first clip it was −2.6 mm (depth reads closer).
- *CAD vs depth*: the mesh ray-cast at the GT pose vs measured depth, per pixel
  (`gt_depth_residual.png`).

**Adjusting GT.** If the part sits off-nominal in the jig, estimate the offset Δ
(object frame, GT = tags·Δ) and fold it into the jig:

```
python gt_from_capture.py captures/<clip> --icp                 # depth ICP (bias from the tags removed first)
python gt_from_capture.py captures/<clip> --adjust              # nudge by hand, live colour + depth-residual view
python gt_from_capture.py captures/<clip> --icp --adjust --write-config   # -> jig1_config_adjusted.json
```

Adjust window keys: `1/2` X, `3/4` Y, `5/6` Z, `7/8` roll, `9/0` pitch, `-/=`
yaw, `[ ]` step, `i` ICP, `r` reset, `s` accept, `q` cancel. Fit Δ once per
jig placement, check it against the tag-plane bias, and only write a config when
it clearly improves both views. On the shiny fins, stereo depth smooths across
the gaps and ICP can be pulled off by a few degrees; on `clip_001` the
unadjusted tag GT already fit the bias-corrected depth best (87 % of pixels
within 5 mm), so no adjustment was written.

**Scoring.** Per method: translation error (also per depth-camera axis),
rotation error, ADD, ADD-S, ADD < 10 % of the diameter (21.2 mm). `top` is the
method's first pose, `bestADD` the best of all it returned. The −2.6 mm depth
bias appears as about 2-3 mm of z error even for a perfect depth fit.

## Methods (`run_pose.py`)

| method | input | notes |
|---|---|---|
| `point_cloud_ppf_ir` | depth + IR pair + baseline | the TVS engine-block application's method; params copied from it |
| `ppf_voting` | depth | point_cloud_ppf_ir's voting + verification only; untuned |
| `ppf_opencv` | depth | OpenCV `ppf_match_3d`; untuned |
| `icp_opencv` | depth + start pose | `benchmark.py` chains it after ppf_voting / ppf_opencv (`+icp`) |
| `ppf_icp_pose_6d` | rgb + depth + seg weights | needs engine-block segmentation weights (`--seg-weights`); none exist yet |

Not included: `gdrnpp_pose_6d` (needs a trained network) and `disk_pose_5d`
(disc-shaped parts only). Set `depth_min_m` / `depth_max_m` in the params to
cover the part from your capture pose; `benchmark.py` warns when it does not.

`imp_vision/` is IMP's code, unchanged apart from empty `__init__.py` files and
a Windows fallback for the cache file lock in
`providers/point_cloud_ppf_ir/runtime.py` (`fcntl` does not exist on Windows).

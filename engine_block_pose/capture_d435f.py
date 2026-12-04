#!/usr/bin/env python3
"""Record one static RealSense D435F clip of the engine block on its AprilTag jig.

Live preview: colour with tag detections + the jig-GT CAD overlay, and the depth
map beside it, so you can position the camera before recording.

Keys:  SPACE / r  record a clip (--frames framesets)
       e          toggle the IR emitter (depth needs it ON; it is ON by default)
       m          CAD overlay on/off
       q / Esc    quit

Each clip is one folder (default captures/<timestamp>/):

    color/NNNNNN.png        colour, BGR8 (tags are detected here -> GT)
    depth/NNNNNN.npy        raw z16 depth, uint16, multiply by depth_scale_m
    ir_left/NNNNNN.png      IR left  (Y8, the depth camera's own imager)
    ir_right/NNNNNN.png     IR right (Y8)
    calibration.json        every intrinsic/extrinsic + sensor settings
    intrinsics_depth.json   the depth-camera intrinsics in run_pose.py's format

Depth is in the depth camera's optical frame (= IR left). The colour camera is a
separate sensor; calibration.json holds T_depth_from_color so gt_from_capture.py
can move the tag GT into the depth frame the pose methods report in.

    python capture_d435f.py                       # preview, SPACE to record
    python capture_d435f.py --frames 60 --no-preview --out captures/run_01
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO / "pose_gt"))
import live_overlay as LO  # noqa: E402  (jig config, tag detection, pose solve, drawing)

DEFAULT_JIG = REPO / "pose_gt" / "objects" / "engine_block" / "jig1_config.json"


# ---------------------------------------------------------------- realsense helpers

def intr_dict(profile) -> dict:
    i = profile.as_video_stream_profile().get_intrinsics()
    return {"width": i.width, "height": i.height, "fx": i.fx, "fy": i.fy, "ppx": i.ppx, "ppy": i.ppy,
            "model": str(i.model), "coeffs": list(i.coeffs)}


def extr_matrix(src, dst) -> list:
    """4x4 T_dst_from_src in metres (librealsense rotation is column-major)."""
    e = src.get_extrinsics_to(dst)
    T = np.eye(4)
    T[:3, :3] = np.asarray(e.rotation, dtype=np.float64).reshape(3, 3).T
    T[:3, 3] = e.translation
    return T.tolist()


def start(serial: str | None, color_res, depth_res, fps: int):
    import pyrealsense2 as rs
    tried = []
    for cw, ch, f in [(*color_res, fps), (*color_res, 15), (1280, 720, fps), (1280, 720, 15)]:
        pipe, cfg = rs.pipeline(), rs.config()
        if serial:
            cfg.enable_device(serial)
        cfg.enable_stream(rs.stream.color, cw, ch, rs.format.bgr8, f)
        cfg.enable_stream(rs.stream.depth, *depth_res, rs.format.z16, f)
        cfg.enable_stream(rs.stream.infrared, 1, *depth_res, rs.format.y8, f)
        cfg.enable_stream(rs.stream.infrared, 2, *depth_res, rs.format.y8, f)
        try:
            prof = pipe.start(cfg)
            pipe.wait_for_frames(5000)
            print(f"streaming colour {cw}x{ch}, depth/IR {depth_res[0]}x{depth_res[1]} @ {f} fps")
            return pipe, prof
        except Exception as exc:  # fall back to a combination the link accepts
            tried.append(f"{cw}x{ch}@{f}: {exc}")
            try:
                pipe.stop()
            except Exception:
                pass
    raise SystemExit("no usable stream combination:\n  " + "\n  ".join(tried))


def calibration(prof) -> dict:
    import pyrealsense2 as rs
    dev = prof.get_device()
    ds = dev.first_depth_sensor()
    c = prof.get_stream(rs.stream.color)
    d = prof.get_stream(rs.stream.depth)
    l = prof.get_stream(rs.stream.infrared, 1)
    r = prof.get_stream(rs.stream.infrared, 2)
    T_r_l = np.asarray(extr_matrix(l, r))
    opt = {}
    for name in ("emitter_enabled", "laser_power", "visual_preset", "exposure", "gain"):
        o = getattr(rs.option, name, None)
        if o is not None and ds.supports(o):
            opt[name] = ds.get_option(o)
    return {
        "device": {k: dev.get_info(getattr(rs.camera_info, k)) for k in ("name", "serial_number", "firmware_version", "usb_type_descriptor")},
        "depth_scale_m": ds.get_depth_scale(),
        "color_intrinsics": intr_dict(c),
        "depth_intrinsics": intr_dict(d),
        "ir_left_intrinsics": intr_dict(l),
        "ir_right_intrinsics": intr_dict(r),
        "T_depth_from_color": extr_matrix(c, d),
        "T_color_from_depth": extr_matrix(d, c),
        "T_depth_from_ir_left": extr_matrix(l, d),
        "T_ir_right_from_ir_left": T_r_l.tolist(),
        "ir_baseline_m": float(abs(T_r_l[0, 3])),
        "depth_sensor_options": opt,
    }


def set_emitter(prof, on: bool) -> None:
    import pyrealsense2 as rs
    ds = prof.get_device().first_depth_sensor()
    if ds.supports(rs.option.emitter_enabled):
        ds.set_option(rs.option.emitter_enabled, 1.0 if on else 0.0)


def arrays(fs):
    color = np.asanyarray(fs.get_color_frame().get_data()).copy()
    depth = np.asanyarray(fs.get_depth_frame().get_data()).copy()
    irl = np.asanyarray(fs.get_infrared_frame(1).get_data()).copy()
    irr = np.asanyarray(fs.get_infrared_frame(2).get_data()).copy()
    return color, depth, irl, irr, fs.get_timestamp()


# ---------------------------------------------------------------- recording

def record(pipe, prof, out: Path, n: int, jig_path: Path) -> Path:
    for sub in ("color", "depth", "ir_left", "ir_right"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    cal = calibration(prof)
    frames = []
    print(f"recording {n} framesets -> {out}")
    for i in range(n):
        color, depth, irl, irr, ts = arrays(pipe.wait_for_frames(5000))
        cv2.imwrite(str(out / "color" / f"{i:06d}.png"), color)
        np.save(out / "depth" / f"{i:06d}.npy", depth, allow_pickle=False)
        cv2.imwrite(str(out / "ir_left" / f"{i:06d}.png"), irl)
        cv2.imwrite(str(out / "ir_right" / f"{i:06d}.png"), irr)
        frames.append({"index": i, "timestamp_ms": ts})
    cal.update({"frames": frames, "jig_config": str(jig_path), "recorded_local": datetime.now().isoformat(timespec="seconds")})
    (out / "calibration.json").write_text(json.dumps(cal, indent=2) + "\n")
    d = cal["depth_intrinsics"]
    (out / "intrinsics_depth.json").write_text(json.dumps({
        "fx": d["fx"], "fy": d["fy"], "cx": d["ppx"], "cy": d["ppy"], "width": d["width"], "height": d["height"],
        "ir_baseline_m": cal["ir_baseline_m"], "T_depth_ir": cal["T_depth_from_ir_left"],
        "_doc": "depth-camera (IR left) intrinsics for run_pose.py; depth z16 * depth_scale_m in calibration.json"}, indent=2) + "\n")
    print(f"saved {n} framesets, emitter={cal['depth_sensor_options'].get('emitter_enabled')}, baseline {cal['ir_baseline_m']*1000:.2f} mm")
    return out


# ---------------------------------------------------------------- preview

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--serial", help="camera serial (default: first device)")
    ap.add_argument("--jig-config", type=Path, default=DEFAULT_JIG)
    ap.add_argument("--out", type=Path, help="clip folder (default captures/<timestamp>)")
    ap.add_argument("--frames", type=int, default=30, help="framesets per clip")
    ap.add_argument("--color-res", default="1920x1080")
    ap.add_argument("--depth-res", default="1280x720")
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--warmup", type=int, default=45, help="framesets to drop so auto-exposure settles")
    ap.add_argument("--no-preview", action="store_true", help="record one clip straight away, no window")
    args = ap.parse_args()

    res = lambda s: tuple(int(v) for v in s.lower().split("x"))  # noqa: E731
    cfg = LO.JigConfig(args.jig_config)
    corners_obj = cfg.tag_corners_obj()
    verts, tris = LO.load_cad(cfg)
    det = LO.make_detector(cfg.dict_name)

    pipe, prof = start(args.serial, res(args.color_res), res(args.depth_res), args.fps)
    cal = calibration(prof)
    ci = cal["color_intrinsics"]
    K = np.array([[ci["fx"], 0, ci["ppx"]], [0, ci["fy"], ci["ppy"]], [0, 0, 1.0]])
    dist = np.array(ci["coeffs"], dtype=np.float64)
    scale = cal["depth_scale_m"]
    set_emitter(prof, True)
    for _ in range(args.warmup):
        pipe.wait_for_frames(5000)

    def new_out() -> Path:
        return args.out or HERE / "captures" / datetime.now().strftime("%Y%m%d_%H%M%S")

    try:
        if args.no_preview:
            record(pipe, prof, new_out(), args.frames, cfg.path)
            return 0
        win = "D435F engine block capture"
        cv2.namedWindow(win, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(win, 1600, 600)
        emitter, cad_on, last = True, True, None
        while True:
            color, depth, irl, _, _ = arrays(pipe.wait_for_frames(5000))
            img = color.copy()
            dets = LO.detect_tags(cv2.cvtColor(color, cv2.COLOR_BGR2GRAY), det)
            for tid, c in dets:
                cv2.polylines(img, [c.astype(np.int32)], True, (0, 255, 0), 2)
                cv2.putText(img, str(tid), tuple(c.mean(0).astype(int)), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2)
            hud = [f"tags {sorted(t for t, _ in dets)}  emitter {'ON' if emitter else 'OFF'}"]
            sol = LO.solve_object_pose(dets, corners_obj, K, dist, cfg.corner_shift) if dets else None
            if sol:
                R, t, err, ids = sol
                if cad_on:
                    LO.draw_model_mesh(img, R, t, K, dist, verts, tris, 0.4)
                LO.draw_axes(img, R, t, K, dist, L=40, thick=4)
                hud.append(f"GT obj t=[{t[0]:.0f} {t[1]:.0f} {t[2]:.0f}] mm  reproj {err:.2f}px  "
                           f"{'OK' if err < cfg.reproj_err_max_px else 'HIGH'}")
            hud.append("SPACE record | e emitter | m cad | q quit" + (f"   last: {last.name}" if last else ""))
            for i, s in enumerate(hud):
                cv2.putText(img, s, (12, 40 + 38 * i), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 5, cv2.LINE_AA)
                cv2.putText(img, s, (12, 40 + 38 * i), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (60, 255, 60), 2, cv2.LINE_AA)
            dm = depth.astype(np.float32) * scale
            dv = cv2.applyColorMap(np.clip((dm - 0.15) / 0.6 * 255, 0, 255).astype(np.uint8), cv2.COLORMAP_TURBO)
            dv[depth == 0] = 0
            h = img.shape[0]
            dv = cv2.resize(dv, (int(dv.shape[1] * h / dv.shape[0]), h))
            cv2.imshow(win, np.hstack([img, dv]))
            k = cv2.waitKey(1) & 0xFF
            if k in (ord("q"), 27):
                break
            if k == ord("e"):
                emitter = not emitter
                set_emitter(prof, emitter)
            elif k == ord("m"):
                cad_on = not cad_on
            elif k in (ord(" "), ord("r")):
                if not emitter:
                    print("note: emitter is OFF, depth will be sparse")
                last = record(pipe, prof, new_out(), args.frames, cfg.path)
                args.out = None if args.out is None else args.out.with_name(args.out.name + "_next")
        return 0
    finally:
        pipe.stop()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    sys.exit(main())

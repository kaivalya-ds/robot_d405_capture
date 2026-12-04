"""Capture raw D405 RGB/depth frames while a Dobot Nova 5 follows X-Z semicircles.

Uses Dobot's official TCP/IP Python V4 SDK.  The robot must be in TCP/IP mode,
with the requested user/tool frames already configured in DobotStudio Pro.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from capture_semicircles import RawD405, save_frame, write_json
from path_geometry import (
    OrbitPoint,
    build_orbit,
    euler_xyz_to_quat,
    float_range,
    quat_to_euler_xyz,
)


HERE = Path(__file__).resolve().parent
_STATUS_RE = re.compile(r"^\s*(-?\d+)\s*,")
_POSE_RE = re.compile(r"\{([^{}]+)\}")


def _require_ok(reply: str, command: str) -> None:
    """Raise a helpful error when the Dobot controller rejected a command."""
    if isinstance(reply, str) and "control mode is not tcp" in reply.lower():
        raise RuntimeError(
            f"Dobot {command} was rejected: the controller is not in TCP/IP mode. "
            "Switch to TCP/IP mode in DobotStudio Pro, then retry. "
            "The script will not change control mode or disable the robot automatically."
        )
    match = _STATUS_RE.match(reply or "")
    if match is None or int(match.group(1)) != 0:
        raise RuntimeError(f"Dobot {command} failed: {reply!r}")


def _parse_dobot_pose(reply: str) -> list[float]:
    """Parse ``0,{x,y,z,rx,ry,rz},GetPose();`` from the Dobot V4 API."""
    _require_ok(reply, "GetPose")
    match = _POSE_RE.search(reply)
    if match is None:
        raise RuntimeError(f"could not parse Dobot GetPose response: {reply!r}")
    try:
        values = [float(value.strip()) for value in match.group(1).split(",")]
    except ValueError as exc:
        raise RuntimeError(f"could not parse Dobot GetPose response: {reply!r}") from exc
    if len(values) != 6 or not all(math.isfinite(value) for value in values):
        raise RuntimeError(f"invalid Dobot pose: {values!r}")
    return values


def orbit_to_dobot_pose(point: OrbitPoint) -> list[float]:
    """Convert a metre/quaternion orbit point to Dobot base pose mm/XYZ degrees."""
    roll, pitch, yaw = quat_to_euler_xyz(point.quat_xyzw)
    return [
        *(1000.0 * float(value) for value in point.position_m),
        math.degrees(roll),
        math.degrees(pitch),
        math.degrees(yaw),
    ]


def pose_record_from_dobot(pose_mm_deg: Sequence[float]) -> dict[str, Any]:
    """Normalise the Dobot base/TCP pose to this project's manifest schema."""
    x, y, z, rx, ry, rz = (float(value) for value in pose_mm_deg)
    quat = euler_xyz_to_quat(math.radians(rx), math.radians(ry), math.radians(rz))
    return {
        "position_m": [x / 1000.0, y / 1000.0, z / 1000.0],
        "quat_xyzw": list(quat),
        "dobot_pose_mm_deg": [x, y, z, rx, ry, rz],
    }


def quaternion_error_deg(a_xyzw: Sequence[float], b_xyzw: Sequence[float]) -> float:
    """Smallest angular distance between two unit quaternions, in degrees."""
    a = np.asarray(a_xyzw, dtype=float)
    b = np.asarray(b_xyzw, dtype=float)
    a /= np.linalg.norm(a)
    b /= np.linalg.norm(b)
    return math.degrees(2.0 * math.acos(float(np.clip(abs(np.dot(a, b)), -1.0, 1.0))))


class DobotNova5:
    """Small synchronous adapter around Dobot's official TCP/IP V4 SDK."""

    def __init__(self, ip: str, sdk_root: Path | None, user: int, tool: int,
                 speed_mm_s: int, accel_percent: int, motion: str,
                 position_tolerance_mm: float, orientation_tolerance_deg: float,
                 motion_timeout_s: float):
        if sdk_root is not None:
            sdk_root = sdk_root.resolve()
            api_file = sdk_root / "dobot_api.py"
            if not api_file.is_file():
                raise FileNotFoundError(f"Dobot SDK file not found: {api_file}")
            sys.path.insert(0, str(sdk_root))
        try:
            from dobot_api import DobotApiDashboard
        except ImportError as exc:
            raise RuntimeError(
                "Dobot's V4 SDK is required. Clone the official TCP-IP-Python-V4 "
                "repository and pass --dobot-sdk-root to its folder."
            ) from exc

        self.dashboard = DobotApiDashboard(ip, 29999)
        # The official SDK reports a socket exception to stdout but leaves an
        # unconnected socket object behind. Detect that here so we never prompt
        # the operator to jog before a usable controller connection exists.
        try:
            peer_ip, peer_port = self.dashboard.socket_dobot.getpeername()
        except (AttributeError, OSError) as exc:
            self.close()
            raise ConnectionError(
                f"could not connect to Dobot Nova 5 at {ip}:29999. "
                "Check --robot-ip, Ethernet subnet, controller TCP/IP mode, and port 29999."
            ) from exc
        if peer_ip != ip or peer_port != 29999:
            self.close()
            raise ConnectionError(f"unexpected Dobot TCP peer: {peer_ip}:{peer_port}")
        self.user = user
        self.tool = tool
        self.speed_mm_s = speed_mm_s
        self.accel_percent = accel_percent
        self.motion = motion
        self.position_tolerance_mm = position_tolerance_mm
        self.orientation_tolerance_deg = orientation_tolerance_deg
        self.motion_timeout_s = motion_timeout_s

    def configure_for_motion(self) -> None:
        _require_ok(self.dashboard.EnableRobot(), "EnableRobot")
        _require_ok(self.dashboard.User(self.user), f"User({self.user})")
        _require_ok(self.dashboard.Tool(self.tool), f"Tool({self.tool})")

    def read_pose_mm_deg(self) -> list[float]:
        return _parse_dobot_pose(self.dashboard.GetPose(self.user, self.tool))

    def read_tcp_pose(self) -> dict[str, Any]:
        return pose_record_from_dobot(self.read_pose_mm_deg())

    def move_to(self, point: OrbitPoint, motion_id: str) -> dict[str, Any]:
        target_mm_deg = orbit_to_dobot_pose(point)
        x, y, z, rx, ry, rz = target_mm_deg
        if self.motion == "movl":
            reply = self.dashboard.MovL(
                x, y, z, rx, ry, rz, 0,
                user=self.user, tool=self.tool, a=self.accel_percent,
                speed=self.speed_mm_s, cp=0,
            )
        else:
            # MovJ accepts a speed ratio rather than an absolute Cartesian speed.
            velocity_percent = max(1, min(100, round(self.speed_mm_s / 10.0)))
            reply = self.dashboard.MovJ(
                x, y, z, rx, ry, rz, 0,
                user=self.user, tool=self.tool, a=self.accel_percent,
                v=velocity_percent, cp=0,
            )
        _require_ok(reply, motion_id)
        return self.wait_for_arrival(target_mm_deg, motion_id)

    def wait_for_arrival(self, target_mm_deg: Sequence[float], motion_id: str) -> dict[str, Any]:
        target = pose_record_from_dobot(target_mm_deg)
        deadline = time.monotonic() + self.motion_timeout_s
        last_pose: dict[str, Any] | None = None
        while time.monotonic() < deadline:
            last_pose = self.read_tcp_pose()
            position_error_mm = 1000.0 * float(np.linalg.norm(
                np.subtract(last_pose["position_m"], target["position_m"])
            ))
            orientation_error_deg = quaternion_error_deg(
                last_pose["quat_xyzw"], target["quat_xyzw"]
            )
            if (position_error_mm <= self.position_tolerance_mm and
                    orientation_error_deg <= self.orientation_tolerance_deg):
                return last_pose
            time.sleep(0.1)
        raise TimeoutError(
            f"{motion_id} did not reach target within {self.motion_timeout_s:.1f}s; "
            f"last pose={last_pose}"
        )

    def stop(self) -> None:
        try:
            self.dashboard.Stop()
        except Exception as exc:
            print(f"warning: Dobot Stop() failed: {exc}")

    def close(self) -> None:
        # SDK's __del__ calls close again; clear its socket reference after the
        # first close so it does not attempt a second shutdown on Windows.
        if self.dashboard.socket_dobot != 0:
            try:
                self.dashboard.close()
            finally:
                self.dashboard.socket_dobot = 0


def point_dict(point: OrbitPoint) -> dict[str, Any]:
    return {
        "index": point.index,
        "radius_m": point.radius_m,
        "angle_deg": point.angle_deg,
        "position_m": list(point.position_m),
        "pitch_deg": point.pitch_deg,
        "quat_xyzw": list(point.quat_xyzw),
        "dobot_target_mm_deg": orbit_to_dobot_pose(point),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--robot-ip", default="192.168.5.1",
                        help="Dobot controller IP address")
    parser.add_argument("--dobot-sdk-root", type=Path,
                        help="folder containing official V4 dobot_api.py")
    parser.add_argument("--user", type=int, default=0,
                        help="Dobot user frame; 0 is the base frame")
    parser.add_argument("--tool", type=int, default=0,
                        help="Dobot tool/TCP frame containing the D405 mount")
    parser.add_argument("--camera-serial", default="260322279003")
    parser.add_argument("--output", type=Path,
                        default=HERE / "captures" / datetime.now().strftime("%Y%m%d_%H%M%S"))
    parser.add_argument("--center", nargs=3, type=float, metavar=("X", "Y", "Z"),
                        help="object center in Dobot base frame (metres)")
    parser.add_argument("--reference-quat", nargs=4, type=float,
                        metavar=("QX", "QY", "QZ", "QW"),
                        help="reference tool quaternion; required with --center")
    parser.add_argument("--center-file", type=Path,
                        help="center record made in the Dobot base/tool frame")
    parser.add_argument("--center-current-tcp", action="store_true",
                        help="use the current D405 TCP pose as object center")
    parser.add_argument("--jig-config", type=Path,
                        help="matching pose_gt jig JSON; required with --execute")
    parser.add_argument("--min-radius-cm", type=float, default=10.0)
    parser.add_argument("--max-radius-cm", type=float, default=50.0)
    parser.add_argument("--radius-step-cm", type=float, default=1.0)
    parser.add_argument("--radius-order", choices=("min-to-max", "max-to-min"),
                        default="min-to-max")
    parser.add_argument("--include-max-radius", action="store_true")
    parser.add_argument("--angle-start-deg", type=float, default=-180.0)
    parser.add_argument("--angle-end-deg", type=float, default=0.0)
    parser.add_argument("--angle-step-deg", type=float, default=0.5)
    parser.add_argument("--camera-forward-axis", choices=("+x", "-x", "+z", "-z"), default="+z")
    parser.add_argument("--pitch-frame", choices=("base_y", "local", "base_euler"), default="base_y")
    parser.add_argument("--reference-angle-deg", type=float, default=-90.0)
    parser.add_argument("--pitch-offset-deg", type=float, default=0.0)
    parser.add_argument("--start-endpoint", choices=("auto", "angle-start", "angle-end"),
                        default="auto", help="first semicircle endpoint")
    parser.add_argument("--motion", choices=("movl", "movj"), default="movl",
                        help="Dobot Cartesian motion mode")
    parser.add_argument("--speed-mm-s", type=int, default=30,
                        help="MovL Cartesian speed in mm/s (default: 30)")
    parser.add_argument("--accel-percent", type=int, default=10,
                        help="Dobot command acceleration ratio, 1-100")
    parser.add_argument("--settle-s", type=float, default=0.15)
    parser.add_argument("--motion-timeout-s", type=float, default=120.0)
    parser.add_argument("--position-tolerance-mm", type=float, default=2.0)
    parser.add_argument("--orientation-tolerance-deg", type=float, default=2.0)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--warmup-frames", type=int, default=30)
    parser.add_argument("--execute", action="store_true",
                        help="enable Dobot motion and camera capture")
    args = parser.parse_args()

    if args.user < 0 or args.tool < 0:
        parser.error("--user and --tool must be non-negative")
    if args.center is not None and args.center_file is not None:
        parser.error("use either --center or --center-file, not both")
    if args.center_current_tcp and (args.center is not None or args.center_file is not None):
        parser.error("--center-current-tcp cannot be combined with --center or --center-file")
    if args.center_file is not None and args.reference_quat is not None:
        parser.error("--reference-quat is read from --center-file")
    if (args.center is None) != (args.reference_quat is None) and args.center_file is None:
        parser.error("--center and --reference-quat must be supplied together")
    for name in ("radius_step_cm", "angle_step_deg", "speed_mm_s", "accel_percent",
                 "motion_timeout_s", "position_tolerance_mm", "orientation_tolerance_deg"):
        if getattr(args, name) <= 0:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    if args.settle_s < 0:
        parser.error("--settle-s must be non-negative")
    if args.jig_config is not None and not args.jig_config.is_file():
        parser.error(f"--jig-config does not exist: {args.jig_config}")
    if args.execute and args.jig_config is None:
        parser.error("--jig-config is required with --execute")
    return args


def choose_start(center: Sequence[float], reference_quat: Sequence[float],
                 radii_m: Sequence[float], angles_deg: Sequence[float],
                 current_position: Sequence[float], args: argparse.Namespace,
                 build_kwargs: dict[str, Any]) -> tuple[list[OrbitPoint], bool]:
    """Choose the closest valid serpentine-orbit endpoint."""
    normal = build_orbit(center, reference_quat, radii_m, angles_deg,
                         reverse_first=False, **build_kwargs)
    reverse = build_orbit(center, reference_quat, radii_m, angles_deg,
                          reverse_first=True, **build_kwargs)
    dx = center[0] - current_position[0]
    dz = center[2] - current_position[2]
    radius = math.hypot(dx, dz)
    angle = math.degrees(math.atan2(dz, dx)) if radius > 1e-6 else args.reference_angle_deg
    if radius > 0.55:
        raise RuntimeError("TCP is more than 55 cm from the object center; jog it nearer before capture")

    def angular_delta(source: float, target: float) -> float:
        return (target - source + 180.0) % 360.0 - 180.0

    if args.start_endpoint == "angle-start":
        return normal, False
    if args.start_endpoint == "angle-end":
        return reverse, True
    if abs(angular_delta(angle, reverse[0].angle_deg)) < abs(angular_delta(angle, normal[0].angle_deg)):
        return reverse, True
    return normal, False


def main() -> None:
    args = parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    robot: DobotNova5 | None = None
    camera: RawD405 | None = None
    completed = 0
    motion_started = False

    try:
        def connect_robot() -> DobotNova5:
            return DobotNova5(
                args.robot_ip, args.dobot_sdk_root, args.user, args.tool,
                args.speed_mm_s, args.accel_percent, args.motion,
                args.position_tolerance_mm, args.orientation_tolerance_deg,
                args.motion_timeout_s,
            )

        if args.center_file is not None:
            center_record = json.loads(args.center_file.resolve().read_text(encoding="utf-8"))
            if center_record.get("frame") not in (None, "base"):
                raise ValueError("--center-file frame must be 'base'")
            center = [float(value) for value in center_record["position_m"]]
            reference_quat = [float(value) for value in center_record["reference_quat_xyzw"]]
        elif args.center is not None:
            center = list(args.center)
            reference_quat = list(args.reference_quat)
        else:
            robot = connect_robot()
            if not args.center_current_tcp:
                input("Jog the D405 TCP reference point to the OBJECT CENTER, stop jogging, then press Enter... ")
            recorded = robot.read_tcp_pose()
            center = recorded["position_m"]
            reference_quat = recorded["quat_xyzw"]
            write_json(output / "recorded_center.json", {
                "schema": "dobot-nova5-object-center/1",
                "robot": "Dobot Nova 5",
                "robot_ip": args.robot_ip,
                "frame": "base",
                "user": args.user,
                "tool": args.tool,
                "position_m": center,
                "reference_quat_xyzw": reference_quat,
                "dobot_pose_mm_deg": recorded["dobot_pose_mm_deg"],
                "source": "current_tcp" if args.center_current_tcp else "jogged_tcp",
                "recorded_utc": datetime.now(timezone.utc).isoformat(),
            })
            print(f"Recorded object center from live TCP -> {output / 'recorded_center.json'}")

        radii_cm = float_range(args.min_radius_cm, args.max_radius_cm,
                               args.radius_step_cm, inclusive=args.include_max_radius)
        if args.radius_order == "max-to-min":
            radii_cm.reverse()
        angles_deg = float_range(args.angle_start_deg, args.angle_end_deg,
                                 args.angle_step_deg, inclusive=True)
        build_kwargs = {
            "forward_axis": args.camera_forward_axis,
            "pitch_offset_deg": args.pitch_offset_deg,
            "pitch_frame": args.pitch_frame,
            "reference_angle_deg": args.reference_angle_deg,
        }
        radii_m = [radius / 100.0 for radius in radii_cm]
        points = build_orbit(center, reference_quat, radii_m,
                             angles_deg, reverse_first=args.start_endpoint == "angle-end", **build_kwargs)
        config: dict[str, Any] = {
            "schema": "dobot-nova5-d405-semicircle-capture/1",
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "robot": {
                "model": "Dobot Nova 5",
                "ip": args.robot_ip,
                "user": args.user,
                "tool": args.tool,
                "motion": args.motion,
                "speed_mm_s": args.speed_mm_s,
                "accel_percent": args.accel_percent,
            },
            "object_center_base_link_m": center,
            "reference_quat_xyzw": reference_quat,
            "fixed_y_m": center[1],
            "radius_values_cm": radii_cm,
            "radius_order": args.radius_order,
            "angle_values_deg": angles_deg,
            "serpentine": True,
            "start_endpoint_requested": args.start_endpoint,
            "camera_forward_axis": args.camera_forward_axis,
            "pitch_frame": args.pitch_frame,
            "reference_angle_deg": args.reference_angle_deg,
            "pitch_offset_deg": args.pitch_offset_deg,
            "point_count": len(points),
            "motion_tolerance": {
                "position_mm": args.position_tolerance_mm,
                "orientation_deg": args.orientation_tolerance_deg,
                "timeout_s": args.motion_timeout_s,
                "settle_s": args.settle_s,
            },
        }
        if args.jig_config is not None:
            config["jig_config"] = str(args.jig_config.resolve())
        write_json(output / "capture_config.json", config)
        with (output / "planned_poses.jsonl").open("w", encoding="utf-8") as plan_file:
            for point in points:
                plan_file.write(json.dumps(point_dict(point)) + "\n")

        print(f"Plan: {len(radii_cm)} semicircles x {len(angles_deg)} poses = {len(points)} frames")
        print(f"Object center [m]: {[round(value, 6) for value in center]}; fixed Y={center[1]:.6f}")
        print(f"Plan written to {output}")
        if not args.execute:
            print("Dry run complete. Inspect planned_poses.jsonl, then rerun with --execute.")
            return

        if robot is None:
            robot = connect_robot()
        current_pose = robot.read_tcp_pose()
        points, reverse_first = choose_start(
            center, reference_quat, radii_m, angles_deg, current_pose["position_m"],
            args, build_kwargs,
        )
        config["first_direction"] = "reverse" if reverse_first else "normal"
        config["resolved_start_angle_deg"] = points[0].angle_deg
        config["safe_approach"] = {
            "strategy": "recorded_center_then_first_capture_pose",
            "recorded_center_position_m": center,
            "recorded_center_quat_xyzw": reference_quat,
            "capture_at_approach_waypoints": False,
        }
        write_json(output / "capture_config.json", config)
        with (output / "planned_poses.jsonl").open("w", encoding="utf-8") as plan_file:
            for point in points:
                plan_file.write(json.dumps(point_dict(point)) + "\n")

        answer = input("Verify the plan, workspace, TCP, and camera axis. Type MOVE to start: ")
        if answer.strip() != "MOVE":
            print("Capture cancelled; no robot motion was commanded.")
            return

        robot.configure_for_motion()
        print("Moving to the recorded center pose...", flush=True)
        center_point = OrbitPoint(
            index=-1, radius_m=0.0, angle_deg=args.reference_angle_deg,
            position_m=tuple(float(value) for value in center), pitch_deg=0.0,
            quat_xyzw=tuple(float(value) for value in reference_quat),
        )
        motion_started = True
        robot.move_to(center_point, "approach-center")
        print("Safe approach complete; starting frame capture.", flush=True)

        (output / "color_rgb").mkdir()
        (output / "depth_raw").mkdir()
        camera = RawD405(args.camera_serial, args.width, args.height, args.fps, args.warmup_frames)
        config["camera"] = camera.metadata()
        config["capture_started_utc"] = datetime.now(timezone.utc).isoformat()
        write_json(output / "capture_config.json", config)
        with (output / "manifest.jsonl").open("a", encoding="utf-8", buffering=1) as manifest:
            for point in points:
                actual_pose = robot.move_to(point, f"capture-{point.index:06d}")
                time.sleep(args.settle_s)
                rgb, depth_raw, frame_meta = camera.grab()
                actual_pose = robot.read_tcp_pose()
                record = save_frame(output, point, rgb, depth_raw, frame_meta, actual_pose)
                manifest.write(json.dumps(record) + "\n")
                completed += 1
                print(f"[{completed}/{len(points)}] r={point.radius_m * 100:.0f} cm "
                      f"angle={point.angle_deg:.1f} deg", flush=True)
    finally:
        if camera is not None:
            camera.stop()
        if robot is not None:
            if motion_started and completed < len(locals().get("points", [])):
                robot.stop()
            robot.close()
        if "config" in locals():
            config["completed_frames"] = completed
            config["capture_finished_utc"] = datetime.now(timezone.utc).isoformat()
            write_json(output / "capture_config.json", config)

    if completed == len(points):
        print(f"Capture complete ({completed}/{len(points)}); calculating AprilTag GT with {args.jig_config}...",
              flush=True)
        from process_pose_gt import process_capture
        gt_summary = process_capture(output, args.jig_config)
        print("Automatic GT processing complete:")
        print(json.dumps(gt_summary, indent=2))


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nInterrupted by user.")

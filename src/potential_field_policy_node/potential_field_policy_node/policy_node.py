#!/usr/bin/env python3
"""Two-rate direct-torque ROS 2 Humble node for the Tether Potential Field policy.

Bypasses deprecated Julia VMC and mujoco_vmc (ADR 0003):
- Slow vision thread (20-30 Hz):
    d405 + d415 RGB + /gripper/current_distance (+ optional lagged contact scalar)
    -> frozen EUPE-ViT-S/16 -> atomic SceneContextSlot update.
- Fast force/torque thread (event-driven by /robot2/franka/joint_states, up to 1 kHz):
    FK + analytic Jacobians + -grad_{p^r} U_theta(p^r | c)
    -> runtime force norm-clamping (ADR 0002)
    -> tether LinearDamper + soft JointLimitSprings
    -> TorqueSafetyFilter (NaN zeroing, magnitude & slew-rate limits)
    -> staleness-to-zero watchdog (joint > 50 ms, cameras > 250 ms)
    -> start-closed teleop_gate (SetBool) + teleop_toggle (Trigger)
    -> publishes /vmc2/arm/tether_forces (36 floats), RViz force arrows,
       /{namespace}/torque_subscriber_controller/external_torques (7 floats),
       and /hand/finger_distance (Float64).
"""

from __future__ import annotations

import argparse
import io
import os
import signal
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import rclpy
import torch
import torch.nn.functional as F
from geometry_msgs.msg import Point, WrenchStamped
from PIL import Image as PILImage
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from rclpy.utilities import remove_ros_args
from sensor_msgs.msg import CompressedImage, Image, JointState
from std_msgs.msg import Float64, Float64MultiArray, Header
from std_srvs.srv import SetBool, Trigger
from visualization_msgs.msg import Marker, MarkerArray

from potential_field_policy_node.fr3_kinematics import (
    NUM_JOINTS,
    NUM_TETHER_POINTS,
    forward_tether_points_and_jacobians,
    vmc_torques,
)
from potential_field_policy_node.potential_field_policy import PotentialFieldPolicy
from potential_field_policy_node.safety import (
    SceneContextSlot,
    SceneContextSnapshot,
    TorqueSafetyFilter,
    check_watchdog,
    clamp_tether_forces,
)

# Compatible with Pillow < 9.1 (Ubuntu 22.04 / Humble) and >= 9.1
_PIL_BICUBIC = getattr(PILImage, "Resampling", PILImage).BICUBIC

CANONICAL_JOINT_NAMES: tuple[str, ...] = (
    "fr3_joint1",
    "fr3_joint2",
    "fr3_joint3",
    "fr3_joint4",
    "fr3_joint5",
    "fr3_joint6",
    "fr3_joint7",
)

DEFAULT_CAM0_TOPIC = "/in_hand_camera/image_raw/compressed"
DEFAULT_CAM1_TOPIC = "/third_person_camera/image_raw/compressed"
DEFAULT_JOINT_STATE_TOPIC = "/robot2/franka/joint_states"
DEFAULT_GRIPPER_STATE_TOPIC = "/gripper/current_distance"
DEFAULT_WRENCH_TOPIC = "/robot2/franka/external_wrench_base"
DEFAULT_EXT_TORQUE_TOPIC = "/robot2/franka/external_joint_torques"
DEFAULT_TETHER_FORCES_TOPIC = "/vmc2/arm/tether_forces"
DEFAULT_FORCE_VIS_TOPIC = "/vmc2/arm/tether_force_markers"
DEFAULT_GRIPPER_COMMAND_TOPIC = "/hand/finger_distance"
DEFAULT_ROBOT_NAMESPACE = "robot2"


@dataclass(frozen=True)
class CameraFrame:
    stamp_ns: int
    recv_monotonic_ns: int
    is_compressed: bool
    seq: int
    compressed_bytes: bytes | None = None
    raw_bytes: bytes | None = None
    height: int = 0
    width: int = 0
    encoding: str = ""
    step: int = 0


@dataclass(frozen=True)
class ScalarSample:
    stamp_ns: int
    recv_monotonic_ns: int
    value: float


@dataclass(frozen=True)
class VectorSample:
    stamp_ns: int
    recv_monotonic_ns: int
    values: np.ndarray


class TimestampedFIFO:
    """Thread-safe bounded FIFO supporting closest-timestamp lookup and causal lag."""

    def __init__(self, maxlen: int = 200) -> None:
        if maxlen < 1:
            raise ValueError(f"maxlen must be >= 1, got {maxlen}")
        self._buf: deque[Any] = deque(maxlen=maxlen)
        self._lock = threading.Lock()

    def push(self, item: Any) -> None:
        with self._lock:
            self._buf.append(item)

    def __len__(self) -> int:
        with self._lock:
            return len(self._buf)

    def find_closest(self, target_stamp_ns: int, *, lag_ns: int = 0) -> Any | None:
        with self._lock:
            if not self._buf:
                return None
            snapshot = list(self._buf)
        query_ns = target_stamp_ns - max(0, int(lag_ns))
        return min(snapshot, key=lambda e: abs(e.stamp_ns - query_ns))


def _stamp_to_ns(stamp: Any, fallback_ns: int) -> int:
    ns = int(stamp.sec) * 1_000_000_000 + int(stamp.nanosec)
    return ns if ns > 0 else fallback_ns


def _infer_is_compressed(topic: str, transport_mode: str) -> bool:
    mode = transport_mode.strip().lower()
    if mode == "compressed":
        return True
    if mode == "raw":
        return False
    if mode == "auto":
        t = topic.rstrip("/")
        return t.endswith("/compressed") or t.endswith("compressed")
    raise ValueError(
        f"Unsupported image transport mode: {transport_mode!r} (expected auto|compressed|raw)"
    )


def _decode_and_resize_frame(frame: CameraFrame, img_size: int) -> torch.Tensor:
    """Decode ROS camera frame to float32 RGB tensor `(3, H, W)` in `[0, 1]`."""
    if frame.is_compressed:
        assert frame.compressed_bytes is not None
        pil_img = PILImage.open(io.BytesIO(frame.compressed_bytes))
        # Hint libjpeg to downsample during IDCT decode (~2.8x faster on 1280x720).
        pil_img.draft("RGB", (img_size, img_size))
        pil_img = pil_img.convert("RGB")
    else:
        assert frame.raw_bytes is not None
        h, w = frame.height, frame.width
        enc = frame.encoding.lower()
        buf = np.frombuffer(frame.raw_bytes, dtype=np.uint8)
        if enc in ("rgb8", "8uc3"):
            rb = frame.step if frame.step >= w * 3 else w * 3
            arr = buf[: h * rb].reshape(h, rb)[:, : w * 3].reshape(h, w, 3)
        elif enc == "bgr8":
            rb = frame.step if frame.step >= w * 3 else w * 3
            arr = buf[: h * rb].reshape(h, rb)[:, : w * 3].reshape(h, w, 3)[:, :, ::-1]
        elif enc in ("rgba8", "8uc4"):
            rb = frame.step if frame.step >= w * 4 else w * 4
            arr = buf[: h * rb].reshape(h, rb)[:, : w * 4].reshape(h, w, 4)[:, :, :3]
        elif enc == "bgra8":
            rb = frame.step if frame.step >= w * 4 else w * 4
            arr = buf[: h * rb].reshape(h, rb)[:, : w * 4].reshape(h, w, 4)[:, :, 2::-1]
        elif enc in ("mono8", "8uc1"):
            rb = frame.step if frame.step >= w else w
            gray = buf[: h * rb].reshape(h, rb)[:, :w]
            arr = np.repeat(gray[:, :, None], 3, axis=2)
        else:
            raise ValueError(f"Unsupported raw Image encoding: {frame.encoding!r}")
        pil_img = PILImage.fromarray(np.ascontiguousarray(arr), mode="RGB")

    if pil_img.size != (img_size, img_size):
        pil_img = pil_img.resize((img_size, img_size), _PIL_BICUBIC)
    rgb_np = np.asarray(pil_img, dtype=np.uint8)
    return torch.from_numpy(rgb_np.copy()).permute(2, 0, 1).contiguous().float().div_(255.0)


def _extract_canonical_joint_state(
    msg: JointState, canonical_names: Sequence[str]
) -> tuple[np.ndarray, np.ndarray] | None:
    """Reorder JointState positions and velocities into canonical joint order."""
    n = len(canonical_names)
    if len(msg.name) == 0:
        if len(msg.position) < n:
            return None
        q = np.asarray(msg.position[:n], dtype=np.float32)
        dq = (
            np.asarray(msg.velocity[:n], dtype=np.float32)
            if len(msg.velocity) >= n
            else np.zeros(n, dtype=np.float32)
        )
        return q, dq

    name_to_idx = {nm: i for i, nm in enumerate(msg.name)}
    idxs = [name_to_idx.get(nm) for nm in canonical_names]
    if any(i is None for i in idxs):
        return None
    idx_list = [int(i) for i in idxs if i is not None]
    if any(i >= len(msg.position) for i in idx_list):
        return None
    q = np.array([msg.position[i] for i in idx_list], dtype=np.float32)
    if len(msg.velocity) > max(idx_list):
        dq = np.array([msg.velocity[i] for i in idx_list], dtype=np.float32)
    else:
        dq = np.zeros(n, dtype=np.float32)
    return q, dq


def _build_tether_forces_msg(forces_xyz: np.ndarray) -> Float64MultiArray:
    """Build 36-float Float64MultiArray for `/vmc2/arm/tether_forces` (base frame, N)."""
    arr = np.asarray(forces_xyz, dtype=np.float64)
    if arr.shape != (NUM_TETHER_POINTS, 3):
        raise ValueError(f"Expected forces shape ({NUM_TETHER_POINTS}, 3), got {arr.shape}")
    msg = Float64MultiArray()
    msg.data = arr.reshape(-1).tolist()
    return msg


def _build_torque_command_msg(torques: np.ndarray) -> Float64MultiArray:
    """Build 7-float Float64MultiArray for `/{ns}/torque_subscriber_controller/external_torques`."""
    arr = np.asarray(torques, dtype=np.float64).reshape(-1)
    if arr.shape != (NUM_JOINTS,):
        raise ValueError(f"Expected torque shape ({NUM_JOINTS},), got {arr.shape}")
    msg = Float64MultiArray()
    msg.data = arr.tolist()
    return msg


def _build_gripper_command_msg(distance_m: float) -> Float64:
    msg = Float64()
    msg.data = float(distance_m)
    return msg


def _build_tether_force_markers(
    stamp: Any,
    p_robot_xyz: np.ndarray,
    forces_xyz: np.ndarray,
    *,
    frame_id: str,
    arrow_scale_m_per_n: float = 0.05,
) -> MarkerArray:
    """Build 12 RViz ARROW markers showing clamped Tether Spring Forces on Robot Tether Points."""
    pts = np.asarray(p_robot_xyz, dtype=np.float64)
    frc = np.asarray(forces_xyz, dtype=np.float64)
    if pts.shape != (NUM_TETHER_POINTS, 3) or frc.shape != (NUM_TETHER_POINTS, 3):
        raise ValueError(f"Expected (12, 3) pts & forces, got {pts.shape} & {frc.shape}")

    ma = MarkerArray()
    for i in range(NUM_TETHER_POINTS):
        m = Marker()
        m.header = Header()
        m.header.stamp = stamp
        m.header.frame_id = frame_id
        m.ns = "tether_forces"
        m.id = i
        m.type = Marker.ARROW
        m.action = Marker.ADD
        m.scale.x = 0.008  # shaft diameter
        m.scale.y = 0.016  # head diameter
        m.scale.z = 0.020  # head length
        m.color.a = 0.95
        if i >= 10:
            # EEF lever forces highlighted in cyan
            m.color.r = 0.1
            m.color.g = 0.9
            m.color.b = 1.0
        elif i < 2:
            # Stationary FR3 base points in muted grey
            m.color.r = 0.6
            m.color.g = 0.6
            m.color.b = 0.6
        else:
            # Arm forces in orange-green
            m.color.r = 1.0
            m.color.g = 0.55
            m.color.b = 0.1

        start = Point(x=float(pts[i, 0]), y=float(pts[i, 1]), z=float(pts[i, 2]))
        end = Point(
            x=float(pts[i, 0] + frc[i, 0] * arrow_scale_m_per_n),
            y=float(pts[i, 1] + frc[i, 1] * arrow_scale_m_per_n),
            z=float(pts[i, 2] + frc[i, 2] * arrow_scale_m_per_n),
        )
        m.points = [start, end]
        ma.markers.append(m)
    return ma


class PotentialFieldPolicyNode(Node):
    """Standalone two-rate direct-torque ROS 2 inference node."""

    def __init__(self, cli_defaults: dict[str, Any]) -> None:
        super().__init__("potential_field_policy_node")

        # Core parameters
        self.declare_parameter("policy_ckpt", str(cli_defaults["policy_ckpt"]))
        self.declare_parameter("robot_namespace", str(cli_defaults["robot_namespace"]))
        self.declare_parameter("cam0_topic", str(cli_defaults["cam0_topic"]))
        self.declare_parameter("cam1_topic", str(cli_defaults["cam1_topic"]))
        self.declare_parameter("cam0_type", str(cli_defaults["cam0_type"]))
        self.declare_parameter("cam1_type", str(cli_defaults["cam1_type"]))
        self.declare_parameter("joint_state_topic", str(cli_defaults["joint_state_topic"]))
        self.declare_parameter("gripper_state_topic", str(cli_defaults["gripper_state_topic"]))
        self.declare_parameter("wrench_topic", str(cli_defaults["wrench_topic"]))
        self.declare_parameter("ext_torque_topic", str(cli_defaults["ext_torque_topic"]))
        self.declare_parameter("tether_forces_topic", str(cli_defaults["tether_forces_topic"]))
        self.declare_parameter("force_vis_topic", str(cli_defaults["force_vis_topic"]))
        self.declare_parameter("force_vis_frame", str(cli_defaults["force_vis_frame"]))
        self.declare_parameter("torque_command_topic", str(cli_defaults["torque_command_topic"]))
        self.declare_parameter("gripper_command_topic", str(cli_defaults["gripper_command_topic"]))
        self.declare_parameter("joint_names", list(cli_defaults["joint_names"]))
        self.declare_parameter("default_gripper_distance", float(cli_defaults["default_gripper_distance"]))
        self.declare_parameter("qos_reliability", str(cli_defaults["qos_reliability"]))

        # Rates & compute
        self.declare_parameter("vision_hz", float(cli_defaults["vision_hz"]))
        self.declare_parameter("max_control_hz", float(cli_defaults["max_control_hz"]))
        self.declare_parameter("vis_hz", float(cli_defaults["vis_hz"]))
        self.declare_parameter("gripper_publish_hz", float(cli_defaults["gripper_publish_hz"]))
        self.declare_parameter("device", str(cli_defaults["device"]))
        self.declare_parameter("use_bf16", bool(cli_defaults["use_bf16"]))
        self.declare_parameter("compile_model", bool(cli_defaults["compile_model"]))
        self.declare_parameter("log_interval_sec", float(cli_defaults["log_interval_sec"]))

        # Runtime safety & VMC gains (ADR 0002 & ADR 0003)
        self.declare_parameter("max_force", float(cli_defaults["max_force"]))
        self.declare_parameter("eef_force_scale", float(cli_defaults["eef_force_scale"]))
        self.declare_parameter("damping_factor", float(cli_defaults["damping_factor"]))
        self.declare_parameter("include_joint_limits", bool(cli_defaults["include_joint_limits"]))
        self.declare_parameter("max_joint_torque_nm", float(cli_defaults["max_joint_torque_nm"]))
        self.declare_parameter("max_torque_rate_nm_per_s", float(cli_defaults["max_torque_rate_nm_per_s"]))
        self.declare_parameter("max_joint_age_ms", float(cli_defaults["max_joint_age_ms"]))
        self.declare_parameter("max_cam_age_ms", float(cli_defaults["max_cam_age_ms"]))
        self.declare_parameter("max_context_age_ms", float(cli_defaults["max_context_age_ms"]))
        self.declare_parameter("publish_zero_when_gated", bool(cli_defaults["publish_zero_when_gated"]))
        self.declare_parameter("publish_force_vis", bool(cli_defaults["publish_force_vis"]))
        self.declare_parameter("publish_gripper_command", bool(cli_defaults["publish_gripper_command"]))
        self.declare_parameter("contact_lag_sec", float(cli_defaults["contact_lag_sec"]))
        self.declare_parameter("arrow_scale_m_per_n", float(cli_defaults["arrow_scale_m_per_n"]))

        # Resolve parameters
        ckpt_str = str(self.get_parameter("policy_ckpt").value).strip()
        if not ckpt_str:
            raise ValueError(
                "No policy_ckpt provided. Pass --policy-ckpt <path>, -p policy_ckpt:=<path>, "
                "or set POTENTIAL_FIELD_CKPT."
            )
        self.policy_ckpt_path = Path(ckpt_str).expanduser()
        if not self.policy_ckpt_path.is_file():
            raise FileNotFoundError(f"Policy checkpoint not found: {self.policy_ckpt_path}")

        self.robot_namespace = str(self.get_parameter("robot_namespace").value).strip().strip("/")
        self.cam0_topic = str(self.get_parameter("cam0_topic").value)
        self.cam1_topic = str(self.get_parameter("cam1_topic").value)
        cam0_compressed = _infer_is_compressed(
            self.cam0_topic, str(self.get_parameter("cam0_type").value)
        )
        cam1_compressed = _infer_is_compressed(
            self.cam1_topic, str(self.get_parameter("cam1_type").value)
        )
        self.joint_state_topic = str(self.get_parameter("joint_state_topic").value)
        self.gripper_state_topic = str(self.get_parameter("gripper_state_topic").value)
        self.wrench_topic = str(self.get_parameter("wrench_topic").value)
        self.ext_torque_topic = str(self.get_parameter("ext_torque_topic").value)
        self.tether_forces_topic = str(self.get_parameter("tether_forces_topic").value)
        self.force_vis_topic = str(self.get_parameter("force_vis_topic").value)
        vis_frame_cfg = str(self.get_parameter("force_vis_frame").value).strip()
        self.force_vis_frame = vis_frame_cfg or (
            f"{self.robot_namespace}/base" if self.robot_namespace else "base"
        )
        torque_topic_cfg = str(self.get_parameter("torque_command_topic").value).strip()
        self.torque_command_topic = torque_topic_cfg or (
            f"/{self.robot_namespace}/torque_subscriber_controller/external_torques"
            if self.robot_namespace
            else "/torque_subscriber_controller/external_torques"
        )
        self.gripper_command_topic = str(self.get_parameter("gripper_command_topic").value)
        self.joint_names = tuple(str(x) for x in self.get_parameter("joint_names").value)
        self.default_gripper_distance = float(self.get_parameter("default_gripper_distance").value)

        self.vision_hz = float(self.get_parameter("vision_hz").value)
        self.max_control_hz = float(self.get_parameter("max_control_hz").value)
        self.vis_hz = float(self.get_parameter("vis_hz").value)
        self.gripper_publish_hz = float(self.get_parameter("gripper_publish_hz").value)
        self.log_interval_sec = float(self.get_parameter("log_interval_sec").value)

        self.max_force = float(self.get_parameter("max_force").value)
        self.eef_force_scale = float(self.get_parameter("eef_force_scale").value)
        self.damping_factor = float(self.get_parameter("damping_factor").value)
        self.include_joint_limits = bool(self.get_parameter("include_joint_limits").value)
        self.max_joint_age_ms = float(self.get_parameter("max_joint_age_ms").value)
        self.max_cam_age_ms = float(self.get_parameter("max_cam_age_ms").value)
        self.max_context_age_ms = float(self.get_parameter("max_context_age_ms").value)
        self.publish_zero_when_gated = bool(self.get_parameter("publish_zero_when_gated").value)
        self.publish_force_vis = bool(self.get_parameter("publish_force_vis").value)
        self.publish_gripper_command = bool(self.get_parameter("publish_gripper_command").value)
        self.arrow_scale_m_per_n = float(self.get_parameter("arrow_scale_m_per_n").value)

        self.torque_filter = TorqueSafetyFilter(
            num_joints=NUM_JOINTS,
            max_joint_torque_nm=float(self.get_parameter("max_joint_torque_nm").value),
            max_torque_rate_nm_per_s=float(self.get_parameter("max_torque_rate_nm_per_s").value),
        )

        # Device & model load
        req_device = str(self.get_parameter("device").value).strip().lower()
        if req_device == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(req_device)
        use_bf16 = bool(self.get_parameter("use_bf16").value)
        self.amp_dtype: torch.dtype | None = (
            torch.bfloat16
            if (self.device.type == "cuda" and use_bf16 and torch.cuda.is_bf16_supported())
            else None
        )

        self.policy = PotentialFieldPolicy.from_checkpoint(
            str(self.policy_ckpt_path), map_location=self.device, load_pretrained_backbone=False
        ).eval()
        self.cfg = self.policy.config
        lag_cfg = float(self.get_parameter("contact_lag_sec").value)
        if lag_cfg < 0.0:
            # Default to exact training lag assuming 20 Hz dataset
            self.contact_lag_ns = int(round(self.cfg.contact_lag_frames * 0.05 * 1e9))
        else:
            self.contact_lag_ns = int(round(lag_cfg * 1e9))

        self._fast_step_fn = self._build_fast_step_callable(
            compile_model=bool(self.get_parameter("compile_model").value)
        )

        # Shared state between callbacks, slow vision thread, and fast torque thread
        self._cam_lock = threading.Lock()
        self._latest_cam0: CameraFrame | None = None
        self._latest_cam1: CameraFrame | None = None
        self._cam0_seq = 0
        self._cam1_seq = 0
        self._cam0_hist: deque[CameraFrame] = deque(maxlen=32)
        self._cam1_hist: deque[CameraFrame] = deque(maxlen=32)

        self._joint_lock = threading.Lock()
        self._latest_q: np.ndarray | None = None
        self._latest_dq: np.ndarray | None = None
        self._joint_recv_ns: int | None = None
        self._joint_stamp_ns: int = 0
        self._new_joint_event = threading.Event()

        self._gripper_fifo = TimestampedFIFO(maxlen=256)
        self._wrench_fifo = TimestampedFIFO(maxlen=512)
        self._ext_torque_fifo = TimestampedFIFO(maxlen=512)
        self._context_slot = SceneContextSlot()
        self._context_seq = 0

        # Start-closed teleop gate (SetBool `teleop_gate` + Trigger `teleop_toggle`)
        self._teleop_gate_lock = threading.Lock()
        self.teleop_gate = False
        self.teleop_gate_srv = self.create_service(
            SetBool, "teleop_gate", self.teleop_gate_callback
        )
        self.teleop_toggle_srv = self.create_service(
            Trigger, "teleop_toggle", self.teleop_toggle_callback
        )

        # QoS profiles
        rel_str = str(self.get_parameter("qos_reliability").value).strip().lower()
        sub_reliability = (
            ReliabilityPolicy.RELIABLE if rel_str == "reliable" else ReliabilityPolicy.BEST_EFFORT
        )
        sensor_qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
            reliability=sub_reliability,
        )
        joint_qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=5,
            reliability=ReliabilityPolicy.BEST_EFFORT,
        )
        pub_qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
        )

        # Subscribers
        self._cam0_sub = self.create_subscription(
            CompressedImage if cam0_compressed else Image,
            self.cam0_topic,
            lambda msg: self._on_camera(0, msg, cam0_compressed),
            sensor_qos,
        )
        self._cam1_sub = self.create_subscription(
            CompressedImage if cam1_compressed else Image,
            self.cam1_topic,
            lambda msg: self._on_camera(1, msg, cam1_compressed),
            sensor_qos,
        )
        self._joint_sub = self.create_subscription(
            JointState, self.joint_state_topic, self._on_joint_state, joint_qos
        )
        self._gripper_sub = (
            self.create_subscription(
                Float64, self.gripper_state_topic, self._on_gripper_state, joint_qos
            )
            if self.cfg.include_gripper_proprio
            else None
        )
        self._wrench_sub = (
            self.create_subscription(
                WrenchStamped, self.wrench_topic, self._on_wrench, joint_qos
            )
            if self.cfg.contact_input_mode == "wrench_scalar"
            else None
        )
        self._ext_torque_sub = (
            self.create_subscription(
                Float64MultiArray, self.ext_torque_topic, self._on_ext_torque, joint_qos
            )
            if self.cfg.contact_input_mode == "ext_torque"
            else None
        )

        # Publishers
        self._tether_forces_pub = self.create_publisher(
            Float64MultiArray, self.tether_forces_topic, pub_qos
        )
        self._torque_pub = self.create_publisher(
            Float64MultiArray, self.torque_command_topic, pub_qos
        )
        self._force_vis_pub = (
            self.create_publisher(MarkerArray, self.force_vis_topic, QoSProfile(depth=2))
            if self.publish_force_vis
            else None
        )
        self._gripper_cmd_pub = (
            self.create_publisher(Float64, self.gripper_command_topic, QoSProfile(depth=5))
            if (self.cfg.predict_gripper and self.publish_gripper_command)
            else None
        )

        if self.cfg.contact_input_mode == "ext_torque":
            self.get_logger().warning(
                "Loaded checkpoint uses contact_input_mode='ext_torque'. "
                "Verify this is the regularized lagged model (e.g. Exp 7d), NOT naive Exp 7."
            )

        self.get_logger().info(
            f"PotentialFieldPolicyNode ready | field={self.cfg.field_type} "
            f"contact={self.cfg.contact_input_mode} (lag={self.contact_lag_ns/1e6:.0f}ms) | "
            f"device={self.device} amp={'bf16' if self.amp_dtype else 'fp32'} | "
            f"vision_hz={self.vision_hz:.1f} max_ctrl_hz={self.max_control_hz:.1f} | "
            f"max_force={self.max_force:.2f}N (eef={self.max_force*self.eef_force_scale:.2f}N) "
            f"damp={self.damping_factor:.1f} | "
            f"tau_lim={self.torque_filter.max_joint_torque_nm:.1f}Nm "
            f"rate_lim={self.torque_filter.max_torque_rate_nm_per_s:.1f}Nm/s | "
            f"watchdog=(joint>{self.max_joint_age_ms:.0f}ms, cam>{self.max_cam_age_ms:.0f}ms) | "
            f"torque_topic={self.torque_command_topic} | "
            f"forces_topic={self.tether_forces_topic} | teleop_gate=CLOSED"
        )

        self._stop_event = threading.Event()
        self._vision_thread = threading.Thread(
            target=self._vision_loop, name="pf_vision_loop", daemon=True
        )
        self._control_thread = threading.Thread(
            target=self._control_loop, name="pf_control_loop", daemon=True
        )
        self._vision_thread.start()
        self._control_thread.start()

    def _build_fast_step_callable(self, *, compile_model: bool):
        """Build fast force+torque callable (optional CUDA Graph compile via torch.func.grad)."""
        cfg = self.cfg
        max_f = self.max_force
        eef_s = self.eef_force_scale
        damp = self.damping_factor
        inc_lim = self.include_joint_limits
        policy = self.policy

        def _potential_energy_functional(p_in: torch.Tensor, ctx_in: torch.Tensor) -> torch.Tensor:
            fh = policy.field_head
            p_n = fh.normalize_points(p_in)
            h = fh._run_trunk(p_n, ctx_in)
            u = fh.energy_out(h).squeeze(-1)  # type: ignore[attr-defined]
            if (
                getattr(fh, "coercive_prior", False)
                and fh.coercive_anchor is not None  # type: ignore[attr-defined]
                and fh.coercive_log_alpha is not None  # type: ignore[attr-defined]
            ):
                mu_n = fh.coercive_anchor(ctx_in)  # type: ignore[attr-defined]
                alpha = F.softplus(fh.coercive_log_alpha(ctx_in)).squeeze(-1)  # type: ignore[attr-defined]
                diff = p_n.reshape(p_n.shape[0], -1) - mu_n
                d2 = float(fh.coercive_delta) ** 2  # type: ignore[attr-defined]
                bowl = (d2 * (torch.sqrt(1.0 + (diff * diff) / d2) - 1.0)).sum(dim=-1)
                u = u + alpha * bowl
            return u.sum()

        grad_energy_fn = (
            torch.func.grad(_potential_energy_functional, argnums=0)
            if cfg.field_type == "potential"
            else None
        )

        def _core_fn(
            q_t: torch.Tensor, dq_t: torch.Tensor, ctx_t: torch.Tensor
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
            p_r, jac = forward_tether_points_and_jacobians(q_t)
            if grad_energy_fn is not None:
                f_raw = -grad_energy_fn(p_r.float(), ctx_t.float())
            else:
                f_raw, _ = policy.field_head(p_r, ctx_t, create_graph=False)
            f_clamped = clamp_tether_forces(f_raw, max_force=max_f, eef_force_scale=eef_s)
            tau = vmc_torques(
                q_t, dq_t, f_clamped, damping=damp, include_joint_limits=inc_lim, J=jac
            )
            grip_out: torch.Tensor | None = None
            if policy.gripper_head is not None:
                p_norm = policy.field_head.normalize_points(p_r.float()).reshape(p_r.shape[0], -1)
                g_in = torch.cat([ctx_t.float(), p_norm], dim=-1)
                lo = cfg.gripper_clip_min
                hi = cfg.gripper_clip_max
                grip_out = lo + (hi - lo) * torch.sigmoid(policy.gripper_head(g_in))
            return p_r, f_clamped, tau, grip_out

        if compile_model and self.device.type == "cuda":
            try:
                q_w = torch.zeros(1, NUM_JOINTS, device=self.device, dtype=torch.float32)
                dq_w = torch.zeros_like(q_w)
                c_w = torch.zeros(1, cfg.obs_cond_dim, device=self.device, dtype=torch.float32)
                # Pre-populate fr3_kinematics constant cache eagerly BEFORE CUDAGraph capture
                # so cached tensors are never owned by the CUDAGraph static memory pool.
                with torch.no_grad():
                    _ = _core_fn(q_w, dq_w, c_w)
                torch.cuda.synchronize()

                compiled = torch.compile(_core_fn, mode="reduce-overhead")
                mark_step = getattr(torch.compiler, "cudagraph_mark_step_begin", None)

                def _compiled_wrapper(
                    q_t: torch.Tensor, dq_t: torch.Tensor, ctx_t: torch.Tensor
                ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
                    if mark_step is not None:
                        mark_step()
                    p_r, f_c, tau, grip = compiled(q_t, dq_t, ctx_t)
                    return (
                        p_r.clone(),
                        f_c.clone(),
                        tau.clone(),
                        grip.clone() if grip is not None else None,
                    )

                with torch.no_grad():
                    for _ in range(3):
                        _ = _compiled_wrapper(q_w, dq_w, c_w)
                torch.cuda.synchronize()
                self.get_logger().info("Compiled fast force+torque loop (func.grad+reduce-overhead).")
                return _compiled_wrapper
            except Exception as exc:
                self.get_logger().warning(f"torch.compile skipped ({exc}); using eager fast loop.")
        return _core_fn

    # --- Subscribers & Services ---

    def _on_camera(self, cam_id: int, msg: CompressedImage | Image, is_compressed: bool) -> None:
        recv_ns = time.monotonic_ns()
        stamp_ns = _stamp_to_ns(msg.header.stamp, recv_ns)
        with self._cam_lock:
            if cam_id == 0:
                self._cam0_seq += 1
                seq = self._cam0_seq
            else:
                self._cam1_seq += 1
                seq = self._cam1_seq

            if is_compressed:
                assert isinstance(msg, CompressedImage)
                frame = CameraFrame(
                    stamp_ns=stamp_ns,
                    recv_monotonic_ns=recv_ns,
                    is_compressed=True,
                    seq=seq,
                    compressed_bytes=bytes(msg.data),
                )
            else:
                assert isinstance(msg, Image)
                frame = CameraFrame(
                    stamp_ns=stamp_ns,
                    recv_monotonic_ns=recv_ns,
                    is_compressed=False,
                    seq=seq,
                    raw_bytes=bytes(msg.data),
                    height=int(msg.height),
                    width=int(msg.width),
                    encoding=str(msg.encoding),
                    step=int(msg.step),
                )

            if cam_id == 0:
                self._latest_cam0 = frame
                self._cam0_hist.append(frame)
            else:
                self._latest_cam1 = frame
                self._cam1_hist.append(frame)

    def _on_joint_state(self, msg: JointState) -> None:
        parsed = _extract_canonical_joint_state(msg, self.joint_names)
        if parsed is None:
            return
        q, dq = parsed
        recv_ns = time.monotonic_ns()
        stamp_ns = _stamp_to_ns(msg.header.stamp, recv_ns)
        with self._joint_lock:
            self._latest_q = q
            self._latest_dq = dq
            self._joint_recv_ns = recv_ns
            self._joint_stamp_ns = stamp_ns
        self._new_joint_event.set()

    def _on_gripper_state(self, msg: Float64) -> None:
        recv_ns = time.monotonic_ns()
        self._gripper_fifo.push(ScalarSample(stamp_ns=recv_ns, recv_monotonic_ns=recv_ns, value=float(msg.data)))

    def _on_wrench(self, msg: WrenchStamped) -> None:
        recv_ns = time.monotonic_ns()
        stamp_ns = _stamp_to_ns(msg.header.stamp, recv_ns)
        fx = float(msg.wrench.force.x)
        fy = float(msg.wrench.force.y)
        fz = float(msg.wrench.force.z)
        fnorm = float(np.sqrt(fx * fx + fy * fy + fz * fz))
        self._wrench_fifo.push(
            VectorSample(
                stamp_ns=stamp_ns,
                recv_monotonic_ns=recv_ns,
                values=np.array([fnorm, fz], dtype=np.float32),
            )
        )

    def _on_ext_torque(self, msg: Float64MultiArray) -> None:
        if len(msg.data) < NUM_JOINTS:
            return
        recv_ns = time.monotonic_ns()
        arr = np.asarray(msg.data[:NUM_JOINTS], dtype=np.float32)
        self._ext_torque_fifo.push(VectorSample(stamp_ns=recv_ns, recv_monotonic_ns=recv_ns, values=arr))

    def _set_teleop_gate(self, enabled: bool) -> str:
        with self._teleop_gate_lock:
            self.teleop_gate = bool(enabled)
            state = "opened" if self.teleop_gate else "closed"
        if not enabled:
            self.torque_filter.reset()
            self._publish_zero_torque()
        self.get_logger().info(f"Teleop gate {state}.")
        return state

    def teleop_gate_callback(
        self, request: SetBool.Request, response: SetBool.Response
    ) -> SetBool.Response:
        state = self._set_teleop_gate(bool(request.data))
        response.success = True
        response.message = f"Teleop gate {state}"
        return response

    def teleop_toggle_callback(
        self, request: Trigger.Request, response: Trigger.Response
    ) -> Trigger.Response:
        del request
        with self._teleop_gate_lock:
            target = not self.teleop_gate
        state = self._set_teleop_gate(target)
        response.success = True
        response.message = f"Teleop gate {state}"
        return response

    def _publish_zero_torque(self) -> None:
        self._torque_pub.publish(_build_torque_command_msg(np.zeros(NUM_JOINTS, dtype=np.float64)))

    # --- Slow Vision Thread (20-30 Hz) ---

    def _pick_hist_frame(self, hist: list[CameraFrame], cur: CameraFrame) -> CameraFrame:
        if len(hist) < 2:
            return cur
        target_ns = cur.stamp_ns - 200_000_000  # 200 ms history
        return min(hist, key=lambda f: abs(f.stamp_ns - target_ns))

    def _vision_loop(self) -> None:
        period_s = (1.0 / self.vision_hz) if self.vision_hz > 0.0 else 0.0
        last_stat_log = time.monotonic()
        last_wait_log = 0.0
        last_seqs: tuple[int, int] | None = None
        iters = 0
        vis_ms_accum = 0.0
        dec_ms_accum = 0.0
        enc_ms_accum = 0.0

        while not self._stop_event.is_set() and rclpy.ok():
            t0 = time.monotonic()
            with self._cam_lock:
                cam0 = self._latest_cam0
                cam1 = self._latest_cam1
                c0_hist = list(self._cam0_hist) if self.cfg.vis_history_steps > 1 else []
                c1_hist = list(self._cam1_hist) if self.cfg.vis_history_steps > 1 else []

            if cam0 is None or cam1 is None:
                if t0 - last_wait_log > 5.0:
                    self.get_logger().info(
                        f"Waiting for camera frames (cam0={'ok' if cam0 else 'missing'}, "
                        f"cam1={'ok' if cam1 else 'missing'})..."
                    )
                    last_wait_log = t0
                time.sleep(0.02)
                continue

            cur_seqs = (cam0.seq, cam1.seq)
            if cur_seqs == last_seqs:
                time.sleep(0.002)
                continue

            try:
                t_dec0 = time.monotonic()
                if self.cfg.vis_history_steps == 2:
                    c0_prev = self._pick_hist_frame(c0_hist, cam0)
                    c1_prev = self._pick_hist_frame(c1_hist, cam1)
                    t_imgs = torch.stack(
                        [
                            torch.stack(
                                [
                                    _decode_and_resize_frame(c0_prev, self.cfg.img_size),
                                    _decode_and_resize_frame(c1_prev, self.cfg.img_size),
                                ],
                                dim=0,
                            ),
                            torch.stack(
                                [
                                    _decode_and_resize_frame(cam0, self.cfg.img_size),
                                    _decode_and_resize_frame(cam1, self.cfg.img_size),
                                ],
                                dim=0,
                            ),
                        ],
                        dim=0,
                    ).unsqueeze(0)  # (1, 2, 2, 3, H, W)
                else:
                    t_imgs = torch.stack(
                        [
                            _decode_and_resize_frame(cam0, self.cfg.img_size),
                            _decode_and_resize_frame(cam1, self.cfg.img_size),
                        ],
                        dim=0,
                    ).unsqueeze(0).unsqueeze(0)  # (1, 1, 2, 3, H, W)
                dec_ms = (time.monotonic() - t_dec0) * 1000.0

                t_enc0 = time.monotonic()
                t_imgs = t_imgs.to(self.device, non_blocking=True)

                grip_t: torch.Tensor | None = None
                if self.cfg.include_gripper_proprio:
                    g_sample = self._gripper_fifo.find_closest(cam0.recv_monotonic_ns)
                    if g_sample is not None:
                        g_val = g_sample.value
                    elif self.default_gripper_distance >= 0.0:
                        g_val = self.default_gripper_distance
                    else:
                        if t0 - last_wait_log > 5.0:
                            self.get_logger().info(
                                f"Waiting for gripper state on {self.gripper_state_topic}..."
                            )
                            last_wait_log = t0
                        time.sleep(0.02)
                        continue
                    grip_t = torch.tensor([[g_val]], device=self.device, dtype=torch.float32)

                ext_t: torch.Tensor | None = None
                cf_t: torch.Tensor | None = None
                if self.cfg.contact_input_mode == "wrench_scalar":
                    w_sample = self._wrench_fifo.find_closest(
                        cam0.stamp_ns, lag_ns=self.contact_lag_ns
                    )
                    w_vals = (
                        w_sample.values
                        if w_sample is not None
                        else np.zeros(2, dtype=np.float32)
                    )
                    cf_t = torch.from_numpy(w_vals).unsqueeze(0).to(self.device)
                elif self.cfg.contact_input_mode == "ext_torque":
                    e_sample = self._ext_torque_fifo.find_closest(
                        cam0.recv_monotonic_ns, lag_ns=self.contact_lag_ns
                    )
                    e_vals = (
                        e_sample.values
                        if e_sample is not None
                        else np.zeros(NUM_JOINTS, dtype=np.float32)
                    )
                    ext_t = torch.from_numpy(e_vals).unsqueeze(0).to(self.device)

                with torch.no_grad(), torch.amp.autocast(
                    device_type=self.device.type,
                    dtype=self.amp_dtype,
                    enabled=(self.amp_dtype is not None),
                ):
                    ctx = self.policy.encode_context(
                        images=t_imgs,
                        gripper_distance=grip_t,
                        external_torques=ext_t,
                        contact_features=cf_t,
                    )
                enc_ms = (time.monotonic() - t_enc0) * 1000.0

                last_seqs = cur_seqs
                self._context_seq += 1
                self._context_slot.set(
                    SceneContextSnapshot(
                        context=ctx.detach().float(),
                        cam0_recv_ns=cam0.recv_monotonic_ns,
                        cam1_recv_ns=cam1.recv_monotonic_ns,
                        cam0_stamp_ns=cam0.stamp_ns,
                        cam1_stamp_ns=cam1.stamp_ns,
                        seq=self._context_seq,
                        update_ns=time.monotonic_ns(),
                    )
                )

                dt_ms = (time.monotonic() - t0) * 1000.0
                vis_ms_accum += dt_ms
                dec_ms_accum += dec_ms
                enc_ms_accum += enc_ms
                iters += 1
                if t0 - last_stat_log >= self.log_interval_sec and iters > 0:
                    self.get_logger().info(
                        f"[vision] {iters / max(1e-6, t0 - last_stat_log):.1f} Hz | "
                        f"avg={vis_ms_accum / iters:.2f} ms "
                        f"(decode={dec_ms_accum / iters:.2f}ms, enc={enc_ms_accum / iters:.2f}ms) | "
                        f"ctx_seq={self._context_seq}"
                    )
                    vis_ms_accum = 0.0
                    dec_ms_accum = 0.0
                    enc_ms_accum = 0.0
                    iters = 0
                    last_stat_log = t0
            except Exception as exc:
                self.get_logger().error(f"Vision loop error: {exc}")
                time.sleep(0.05)

            elapsed = time.monotonic() - t0
            if period_s > elapsed:
                time.sleep(period_s - elapsed)

    # --- Fast Force/Torque Thread (event-driven up to 1 kHz) ---

    def _control_loop(self) -> None:
        min_period_s = (1.0 / self.max_control_hz) if self.max_control_hz > 0.0 else 0.0
        vis_period_s = (1.0 / self.vis_hz) if self.vis_hz > 0.0 else float("inf")
        grip_period_s = (
            (1.0 / self.gripper_publish_hz) if self.gripper_publish_hz > 0.0 else float("inf")
        )
        last_vis_s = 0.0
        last_grip_s = 0.0
        last_stat_s = time.monotonic()
        last_wd_warn_s = 0.0
        iters = 0
        ctrl_ms_accum = 0.0
        last_watchdog_ok = True

        while not self._stop_event.is_set() and rclpy.ok():
            self._new_joint_event.wait(timeout=0.01)
            self._new_joint_event.clear()
            if self._stop_event.is_set() or not rclpy.ok():
                break

            t0 = time.monotonic()
            now_ns = time.monotonic_ns()

            with self._joint_lock:
                q_np = None if self._latest_q is None else self._latest_q.copy()
                dq_np = None if self._latest_dq is None else self._latest_dq.copy()
                joint_recv_ns = self._joint_recv_ns

            with self._cam_lock:
                live_cam0_ns = (
                    self._latest_cam0.recv_monotonic_ns if self._latest_cam0 is not None else None
                )
                live_cam1_ns = (
                    self._latest_cam1.recv_monotonic_ns if self._latest_cam1 is not None else None
                )

            ctx_snap = self._context_slot.get()
            wd = check_watchdog(
                now_ns,
                joint_recv_ns=joint_recv_ns,
                has_context=(ctx_snap is not None),
                cam0_recv_ns=live_cam0_ns,
                cam1_recv_ns=live_cam1_ns,
                context_recv_ns=(
                    (ctx_snap.update_ns or ctx_snap.cam0_recv_ns)
                    if ctx_snap is not None
                    else None
                ),
                max_joint_age_ms=self.max_joint_age_ms,
                max_cam_age_ms=self.max_cam_age_ms,
                max_context_age_ms=self.max_context_age_ms,
            )

            with self._teleop_gate_lock:
                gate_open = self.teleop_gate

            if not wd.ok or q_np is None or dq_np is None or ctx_snap is None:
                self.torque_filter.reset()
                if self.publish_zero_when_gated:
                    self._publish_zero_torque()
                if gate_open and (t0 - last_wd_warn_s > 1.0 or last_watchdog_ok):
                    self.get_logger().warning(f"Watchdog zeroed torques: {wd.reason}")
                    last_wd_warn_s = t0
                last_watchdog_ok = False
                continue
            last_watchdog_ok = True

            try:
                q_t = torch.from_numpy(q_np).unsqueeze(0).to(self.device)
                dq_t = torch.from_numpy(dq_np).unsqueeze(0).to(self.device)
                with torch.no_grad():
                    p_r_t, f_clamped_t, tau_t, grip_t = self._fast_step_fn(
                        q_t, dq_t, ctx_snap.context
                    )

                p_r_np = p_r_t[0].cpu().numpy()
                f_np = f_clamped_t[0].cpu().numpy()
                tau_raw_np = tau_t[0].cpu().numpy()

                # Always publish clamped Tether Spring Forces for telemetry / monitoring
                self._tether_forces_pub.publish(_build_tether_forces_msg(f_np))

                # RViz force-arrow markers (throttled)
                if (
                    self.publish_force_vis
                    and self._force_vis_pub is not None
                    and (t0 - last_vis_s) >= vis_period_s
                ):
                    self._force_vis_pub.publish(
                        _build_tether_force_markers(
                            self.get_clock().now().to_msg(),
                            p_r_np,
                            f_np,
                            frame_id=self.force_vis_frame,
                            arrow_scale_m_per_n=self.arrow_scale_m_per_n,
                        )
                    )
                    last_vis_s = t0

                # Gate direct torque & gripper commands
                if gate_open:
                    tau_safe = self.torque_filter.filter(tau_raw_np, t0)
                    self._torque_pub.publish(_build_torque_command_msg(tau_safe))
                    if (
                        self._gripper_cmd_pub is not None
                        and grip_t is not None
                        and (t0 - last_grip_s) >= grip_period_s
                    ):
                        g_cmd = float(grip_t[0, 0].item())
                        self._gripper_cmd_pub.publish(_build_gripper_command_msg(g_cmd))
                        last_grip_s = t0
                else:
                    self.torque_filter.reset()
                    if self.publish_zero_when_gated:
                        self._publish_zero_torque()

                dt_ms = (time.monotonic() - t0) * 1000.0
                ctrl_ms_accum += dt_ms
                iters += 1
                if t0 - last_stat_s >= self.log_interval_sec and iters > 0:
                    self.get_logger().info(
                        f"[control] {iters / max(1e-6, t0 - last_stat_s):.1f} Hz | "
                        f"avg={ctrl_ms_accum / iters:.3f} ms | gate={'OPEN' if gate_open else 'CLOSED'} | "
                        f"j_age={wd.joint_age_ms:.1f}ms cam_age={wd.cam_age_ms:.1f}ms "
                        f"ctx_age={wd.context_age_ms:.1f}ms | "
                        f"|f_max|={float(np.linalg.norm(f_np, axis=-1).max()):.2f}N "
                        f"|tau_max|={float(np.abs(tau_raw_np).max()):.2f}Nm"
                    )
                    ctrl_ms_accum = 0.0
                    iters = 0
                    last_stat_s = t0
            except Exception as exc:
                self.torque_filter.reset()
                self._publish_zero_torque()
                self.get_logger().error(f"Control loop error (zeroed torques): {exc}")
                time.sleep(0.01)

            elapsed = time.monotonic() - t0
            if min_period_s > elapsed:
                time.sleep(min_period_s - elapsed)

    def shutdown(self) -> None:
        if self._stop_event.is_set():
            return
        self._stop_event.set()
        self._new_joint_event.set()
        try:
            self.torque_filter.reset()
            self._publish_zero_torque()
        except Exception:
            pass
        for th in (self._vision_thread, self._control_thread):
            if th.is_alive():
                th.join(timeout=1.5)


def parse_cli_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Two-rate direct-torque Tether Potential Field ROS 2 node.")
    p.add_argument("--policy-ckpt", type=str, default=os.environ.get("POTENTIAL_FIELD_CKPT", ""))
    p.add_argument("--robot-namespace", type=str, default=DEFAULT_ROBOT_NAMESPACE)
    p.add_argument("--cam0-topic", type=str, default=DEFAULT_CAM0_TOPIC)
    p.add_argument("--cam1-topic", type=str, default=DEFAULT_CAM1_TOPIC)
    p.add_argument("--cam0-type", choices=["auto", "compressed", "raw"], default="auto")
    p.add_argument("--cam1-type", choices=["auto", "compressed", "raw"], default="auto")
    p.add_argument("--joint-state-topic", type=str, default=DEFAULT_JOINT_STATE_TOPIC)
    p.add_argument("--gripper-state-topic", type=str, default=DEFAULT_GRIPPER_STATE_TOPIC)
    p.add_argument("--wrench-topic", type=str, default=DEFAULT_WRENCH_TOPIC)
    p.add_argument("--ext-torque-topic", type=str, default=DEFAULT_EXT_TORQUE_TOPIC)
    p.add_argument("--tether-forces-topic", type=str, default=DEFAULT_TETHER_FORCES_TOPIC)
    p.add_argument("--force-vis-topic", type=str, default=DEFAULT_FORCE_VIS_TOPIC)
    p.add_argument("--force-vis-frame", type=str, default="")
    p.add_argument("--torque-command-topic", type=str, default="")
    p.add_argument("--gripper-command-topic", type=str, default=DEFAULT_GRIPPER_COMMAND_TOPIC)
    p.add_argument("--joint-names", type=str, default=",".join(CANONICAL_JOINT_NAMES))
    p.add_argument("--default-gripper-distance", type=float, default=-1.0)
    p.add_argument("--qos-reliability", choices=["best_effort", "reliable"], default="best_effort")
    p.add_argument("--vision-hz", type=float, default=25.0)
    p.add_argument("--max-control-hz", type=float, default=1000.0)
    p.add_argument("--vis-hz", type=float, default=20.0)
    p.add_argument("--gripper-publish-hz", type=float, default=20.0)
    p.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    p.add_argument("--no-bf16", action="store_true")
    p.add_argument("--no-compile-model", action="store_true")
    p.add_argument("--log-interval-sec", type=float, default=5.0)
    p.add_argument("--max-force", type=float, default=2.0)
    p.add_argument("--eef-force-scale", type=float, default=1.8)
    p.add_argument("--damping-factor", type=float, default=13.0)
    p.add_argument("--no-joint-limits", action="store_true")
    p.add_argument("--max-joint-torque-nm", type=float, default=25.0)
    p.add_argument("--max-torque-rate-nm-per-s", type=float, default=100.0)
    p.add_argument("--max-joint-age-ms", type=float, default=50.0)
    p.add_argument("--max-cam-age-ms", type=float, default=250.0)
    p.add_argument("--max-context-age-ms", type=float, default=500.0)
    p.add_argument("--no-zero-when-gated", action="store_true")
    p.add_argument("--disable-force-vis", action="store_true")
    p.add_argument("--disable-gripper-command", action="store_true")
    p.add_argument("--contact-lag-sec", type=float, default=-1.0)
    p.add_argument("--arrow-scale-m-per-n", type=float, default=0.05)
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    raw_argv = list(sys.argv if argv is None else argv)
    args = parse_cli_args(remove_ros_args(raw_argv)[1:])

    cli_defaults: dict[str, Any] = {
        "policy_ckpt": args.policy_ckpt,
        "robot_namespace": args.robot_namespace,
        "cam0_topic": args.cam0_topic,
        "cam1_topic": args.cam1_topic,
        "cam0_type": args.cam0_type,
        "cam1_type": args.cam1_type,
        "joint_state_topic": args.joint_state_topic,
        "gripper_state_topic": args.gripper_state_topic,
        "wrench_topic": args.wrench_topic,
        "ext_torque_topic": args.ext_torque_topic,
        "tether_forces_topic": args.tether_forces_topic,
        "force_vis_topic": args.force_vis_topic,
        "force_vis_frame": args.force_vis_frame,
        "torque_command_topic": args.torque_command_topic,
        "gripper_command_topic": args.gripper_command_topic,
        "joint_names": [s.strip() for s in args.joint_names.split(",") if s.strip()],
        "default_gripper_distance": args.default_gripper_distance,
        "qos_reliability": args.qos_reliability,
        "vision_hz": args.vision_hz,
        "max_control_hz": args.max_control_hz,
        "vis_hz": args.vis_hz,
        "gripper_publish_hz": args.gripper_publish_hz,
        "device": args.device,
        "use_bf16": not args.no_bf16,
        "compile_model": not args.no_compile_model,
        "log_interval_sec": args.log_interval_sec,
        "max_force": args.max_force,
        "eef_force_scale": args.eef_force_scale,
        "damping_factor": args.damping_factor,
        "include_joint_limits": not args.no_joint_limits,
        "max_joint_torque_nm": args.max_joint_torque_nm,
        "max_torque_rate_nm_per_s": args.max_torque_rate_nm_per_s,
        "max_joint_age_ms": args.max_joint_age_ms,
        "max_cam_age_ms": args.max_cam_age_ms,
        "max_context_age_ms": args.max_context_age_ms,
        "publish_zero_when_gated": not args.no_zero_when_gated,
        "publish_force_vis": not args.disable_force_vis,
        "publish_gripper_command": not args.disable_gripper_command,
        "contact_lag_sec": args.contact_lag_sec,
        "arrow_scale_m_per_n": args.arrow_scale_m_per_n,
    }

    rclpy.init(args=raw_argv)
    node: PotentialFieldPolicyNode | None = None
    executor = MultiThreadedExecutor(num_threads=4)
    try:
        node = PotentialFieldPolicyNode(cli_defaults)
        rclpy.get_default_context().on_shutdown(node.shutdown)

        def _handle_sigterm(_signum: int, _frame: Any) -> None:
            if node is not None:
                node.shutdown()
            rclpy.try_shutdown()

        signal.signal(signal.SIGTERM, _handle_sigterm)
        executor.add_node(node)
        executor.spin()
    except KeyboardInterrupt:
        pass
    finally:
        if node is not None:
            node.shutdown()
            executor.remove_node(node)
            node.destroy_node()
        executor.shutdown()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()

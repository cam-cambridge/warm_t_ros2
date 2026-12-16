#!/usr/bin/env python3
"""ROS 2 Humble inference node for the Human Pose Diffusion Policy (with or without VAE decoder).

Subscribes to:
  - 2 RGB camera topics (sensor_msgs/CompressedImage or sensor_msgs/Image)
  - Robot joint state topic (sensor_msgs/JointState), buffered into a bounded FIFO

Runs a self-contained inference loop in a dedicated thread that:
  1. Takes the latest frames from both camera topics
  2. Finds the best timestamp-matched robot joint state from the limited-size FIFO
  3. Decodes, resizes, and serializes images + proprioception into model input tensors
  4. Runs Diffusion Policy inference (and optional VAE decoding when target_space == 'latent')
  5. Publishes the predicted 3D Cartesian human pose trajectory as a MultiArray message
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
from typing import Any

import numpy as np
import rclpy
import torch
from PIL import Image as PILImage
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from rclpy.utilities import remove_ros_args
from sensor_msgs.msg import CompressedImage, Image, JointState
from std_msgs.msg import (
    Float32MultiArray,
    Float64MultiArray,
    MultiArrayDimension,
    MultiArrayLayout,
)

from human_pose_policy_node.diffusion_policy import HumanPoseDiffusionPolicy
from human_pose_policy_node.model import TetherDecoder, TetherVAE

# Compatible with both Pillow < 9.1 (Ubuntu 22.04 / ROS 2 Humble) and Pillow >= 9.1
_PIL_BICUBIC = getattr(PILImage, "Resampling", PILImage).BICUBIC

DEFAULT_CAM0_TOPIC = "/in_hand_camera/image_raw/compressed"
DEFAULT_CAM1_TOPIC = "/third_person_camera/image_raw/compressed"
DEFAULT_JOINT_STATE_TOPIC = "/robot2/franka/joint_states"
DEFAULT_OUTPUT_TOPIC = "/human_pose_trajectory"

CANONICAL_JOINT_NAMES = (
    "fr3_joint1",
    "fr3_joint2",
    "fr3_joint3",
    "fr3_joint4",
    "fr3_joint5",
    "fr3_joint6",
    "fr3_joint7",
)


@dataclass(frozen=True)
class CameraFrame:
    timestamp_ns: int
    is_compressed: bool
    seq: int
    # For CompressedImage: raw compressed bytes
    compressed_bytes: bytes | None = None
    # For raw Image: copied bytes + metadata
    raw_bytes: bytes | None = None
    height: int = 0
    width: int = 0
    encoding: str = ""
    step: int = 0


@dataclass(frozen=True)
class JointStateEntry:
    timestamp_ns: int
    proprio: np.ndarray  # shape: (proprio_dim,), dtype: float32


class JointStateFIFO:
    """Thread-safe bounded FIFO buffer for timestamped robot joint states."""

    def __init__(self, maxlen: int) -> None:
        if maxlen < 1:
            raise ValueError(f"joint_fifo_size must be >= 1, got {maxlen}")
        self._buf: deque[JointStateEntry] = deque(maxlen=maxlen)
        self._lock = threading.Lock()

    @property
    def maxlen(self) -> int:
        assert self._buf.maxlen is not None
        return self._buf.maxlen

    def push(self, timestamp_ns: int, proprio: np.ndarray) -> None:
        entry = JointStateEntry(timestamp_ns=timestamp_ns, proprio=proprio)
        with self._lock:
            self._buf.append(entry)

    def __len__(self) -> int:
        with self._lock:
            return len(self._buf)

    def find_closest(
        self, target_timestamp_ns: int
    ) -> tuple[JointStateEntry, int, int] | None:
        """Find the FIFO entry whose timestamp is closest to target_timestamp_ns.

        Returns:
            (best_entry, abs_time_diff_ns, fifo_len) or None if FIFO is empty.
        """
        with self._lock:
            if not self._buf:
                return None
            snapshot = list(self._buf)

        best_entry = min(
            snapshot, key=lambda e: abs(e.timestamp_ns - target_timestamp_ns)
        )
        diff_ns = abs(best_entry.timestamp_ns - target_timestamp_ns)
        return best_entry, diff_ns, len(snapshot)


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
        return topic.rstrip("/").endswith("/compressed") or topic.rstrip("/").endswith(
            "compressed"
        )
    raise ValueError(
        f"Unsupported image transport mode: {transport_mode!r} (expected auto|compressed|raw)"
    )


def _decode_and_resize_frame(frame: CameraFrame, img_size: int) -> torch.Tensor:
    """Decode ROS camera frame, resize to (img_size, img_size) RGB, and return float32 (3, H, W) in [0, 1]."""
    if frame.is_compressed:
        assert frame.compressed_bytes is not None
        pil_img = PILImage.open(io.BytesIO(frame.compressed_bytes)).convert("RGB")
    else:
        assert frame.raw_bytes is not None
        h, w = frame.height, frame.width
        enc = frame.encoding.lower()
        buf = np.frombuffer(frame.raw_bytes, dtype=np.uint8)

        if enc in ("rgb8", "8uc3"):
            row_bytes = frame.step if frame.step >= w * 3 else w * 3
            arr = (
                buf[: h * row_bytes]
                .reshape(h, row_bytes)[:, : w * 3]
                .reshape(h, w, 3)
            )
        elif enc == "bgr8":
            row_bytes = frame.step if frame.step >= w * 3 else w * 3
            arr = (
                buf[: h * row_bytes]
                .reshape(h, row_bytes)[:, : w * 3]
                .reshape(h, w, 3)[:, :, ::-1]
            )
        elif enc in ("rgba8", "8uc4"):
            row_bytes = frame.step if frame.step >= w * 4 else w * 4
            arr = (
                buf[: h * row_bytes]
                .reshape(h, row_bytes)[:, : w * 4]
                .reshape(h, w, 4)[:, :, :3]
            )
        elif enc == "bgra8":
            row_bytes = frame.step if frame.step >= w * 4 else w * 4
            arr = (
                buf[: h * row_bytes]
                .reshape(h, row_bytes)[:, : w * 4]
                .reshape(h, w, 4)[:, :, 2::-1]
            )
        elif enc in ("mono8", "8uc1"):
            row_bytes = frame.step if frame.step >= w else w
            gray = buf[: h * row_bytes].reshape(h, row_bytes)[:, :w]
            arr = np.repeat(gray[:, :, None], 3, axis=2)
        else:
            raise ValueError(
                f"Unsupported raw sensor_msgs/Image encoding: {frame.encoding!r}"
            )

        pil_img = PILImage.fromarray(np.ascontiguousarray(arr), mode="RGB")

    if pil_img.size != (img_size, img_size):
        pil_img = pil_img.resize((img_size, img_size), _PIL_BICUBIC)

    rgb_np = np.asarray(pil_img, dtype=np.uint8)  # (H, W, 3)
    # Copy to ensure writable, contiguous tensor for PyTorch
    tensor = (
        torch.from_numpy(rgb_np.copy()).permute(2, 0, 1).contiguous().float().div_(255.0)
    )
    return tensor


def _resolve_vae_decoder_path(
    explicit_path: str | None,
    ckpt_vae_dir: str | None,
    policy_ckpt_path: Path,
) -> Path:
    """Resolve decoder.pt from explicit argument or policy checkpoint metadata."""
    candidates: list[Path] = []
    resolved_policy_path = policy_ckpt_path.resolve()

    # Derive workspace/checkpoint root if policy_ckpt_path contains a 'checkpoints' directory
    ckpt_root: Path | None = None
    if "checkpoints" in resolved_policy_path.parts:
        idx = resolved_policy_path.parts.index("checkpoints")
        ckpt_root = Path(*resolved_policy_path.parts[:idx]) if idx > 0 else Path("/")

    def append_file_or_decoder(p: Path) -> None:
        if p.is_file():
            candidates.append(p)
        else:
            candidates.append(p / "decoder.pt")

    def add_candidate(raw: str) -> None:
        p = Path(raw)
        append_file_or_decoder(p)

        if not p.is_absolute():
            if ckpt_root is not None:
                append_file_or_decoder(ckpt_root / p)
            # Also try resolving relative to policy checkpoint ancestors
            for base in (
                resolved_policy_path.parent,
                resolved_policy_path.parent.parent,
                resolved_policy_path.parent.parent.parent,
            ):
                append_file_or_decoder(base / p)
                if p.parts and p.parts[0] == "checkpoints" and len(p.parts) > 1:
                    append_file_or_decoder(base.joinpath(*p.parts[1:]))
        elif "checkpoints" in p.parts and ckpt_root is not None:
            # Handle host-specific absolute prefix containing 'checkpoints/...' inside containers
            idx = p.parts.index("checkpoints")
            append_file_or_decoder(ckpt_root.joinpath(*p.parts[idx:]))

    if explicit_path:
        add_candidate(explicit_path)
    elif ckpt_vae_dir:
        add_candidate(ckpt_vae_dir)

    seen: set[Path] = set()
    for c in candidates:
        if c in seen:
            continue
        seen.add(c)
        if c.is_file():
            return c

    tried = ", ".join(str(c) for c in candidates) if candidates else "<none>"
    raise FileNotFoundError(
        f"Policy target_space is 'latent' and requires a VAE decoder checkpoint, "
        f"but none was found (tried: {tried}). Pass --vae-decoder-ckpt / -p vae_decoder_ckpt:=<path>."
    )


def _select_proprio_mode(proprio_dim: int, requested_mode: str) -> str:
    mode = requested_mode.strip().lower()
    if mode != "auto":
        expected = {"pos": 7, "pos_vel": 14, "pos_vel_eff": 21}.get(mode)
        if expected is None:
            raise ValueError(
                f"Unsupported proprio_mode {requested_mode!r}; use auto|pos|pos_vel|pos_vel_eff"
            )
        if expected != proprio_dim:
            raise ValueError(
                f"proprio_mode={mode!r} produces {expected} dims, but policy expects proprio_dim={proprio_dim}"
            )
        return mode

    if proprio_dim == 7:
        return "pos"
    if proprio_dim == 14:
        return "pos_vel"
    if proprio_dim == 21:
        return "pos_vel_eff"
    raise ValueError(
        f"Cannot auto-infer JointState proprioception mode for policy proprio_dim={proprio_dim} "
        "(supported JointState dims: 7=pos, 14=pos_vel, 21=pos_vel_eff)"
    )


class HumanPosePolicyNode(Node):
    """ROS 2 node executing HumanPoseDiffusionPolicy (latent+VAE or direct Cartesian)."""

    def __init__(self, cli_defaults: dict[str, Any]) -> None:
        super().__init__("human_pose_policy_node")

        # Declare ROS 2 parameters (defaults come from CLI arguments)
        self.declare_parameter("policy_ckpt", str(cli_defaults["policy_ckpt"]))
        self.declare_parameter(
            "vae_decoder_ckpt", str(cli_defaults["vae_decoder_ckpt"] or "")
        )
        self.declare_parameter("use_vae_decoder", str(cli_defaults["use_vae_decoder"]))
        self.declare_parameter("cam0_topic", str(cli_defaults["cam0_topic"]))
        self.declare_parameter("cam1_topic", str(cli_defaults["cam1_topic"]))
        self.declare_parameter("cam0_type", str(cli_defaults["cam0_type"]))
        self.declare_parameter("cam1_type", str(cli_defaults["cam1_type"]))
        self.declare_parameter(
            "joint_state_topic", str(cli_defaults["joint_state_topic"])
        )
        self.declare_parameter("output_topic", str(cli_defaults["output_topic"]))
        self.declare_parameter("output_msg_type", str(cli_defaults["output_msg_type"]))
        self.declare_parameter("joint_names", list(cli_defaults["joint_names"]))
        self.declare_parameter("proprio_mode", str(cli_defaults["proprio_mode"]))
        self.declare_parameter("joint_fifo_size", int(cli_defaults["joint_fifo_size"]))
        self.declare_parameter("inference_hz", float(cli_defaults["inference_hz"]))
        self.declare_parameter(
            "num_inference_steps", int(cli_defaults["num_inference_steps"])
        )
        self.declare_parameter("ddim_eta", float(cli_defaults["ddim_eta"]))
        self.declare_parameter("fixed_seed", int(cli_defaults["fixed_seed"]))
        self.declare_parameter(
            "timestamp_match_mode", str(cli_defaults["timestamp_match_mode"])
        )
        self.declare_parameter(
            "max_joint_time_diff_ms", float(cli_defaults["max_joint_time_diff_ms"])
        )
        self.declare_parameter("qos_reliability", str(cli_defaults["qos_reliability"]))
        self.declare_parameter("device", str(cli_defaults["device"]))
        self.declare_parameter("use_bf16", bool(cli_defaults["use_bf16"]))
        self.declare_parameter("num_points", int(cli_defaults["num_points"]))
        self.declare_parameter(
            "log_interval_sec", float(cli_defaults["log_interval_sec"])
        )

        # Read resolved parameter values
        policy_ckpt_str = str(self.get_parameter("policy_ckpt").value).strip()
        if not policy_ckpt_str:
            raise ValueError(
                "No policy checkpoint specified. Provide --policy-ckpt <path>, "
                "-p policy_ckpt:=<path>, or set the POLICY_CKPT environment variable."
            )
        self.policy_ckpt_path = Path(policy_ckpt_str)
        vae_param = str(self.get_parameter("vae_decoder_ckpt").value).strip()
        use_vae_mode = str(self.get_parameter("use_vae_decoder").value).strip().lower()
        self.cam0_topic = str(self.get_parameter("cam0_topic").value)
        self.cam1_topic = str(self.get_parameter("cam1_topic").value)
        cam0_type = str(self.get_parameter("cam0_type").value)
        cam1_type = str(self.get_parameter("cam1_type").value)
        self.joint_state_topic = str(self.get_parameter("joint_state_topic").value)
        self.output_topic = str(self.get_parameter("output_topic").value)
        self.output_msg_type = (
            str(self.get_parameter("output_msg_type").value).strip().lower()
        )
        self.joint_names = tuple(
            str(x) for x in self.get_parameter("joint_names").value
        )
        requested_proprio_mode = str(self.get_parameter("proprio_mode").value)
        self.joint_fifo_size = int(self.get_parameter("joint_fifo_size").value)
        self.inference_hz = float(self.get_parameter("inference_hz").value)
        req_infer_steps = int(self.get_parameter("num_inference_steps").value)
        self.ddim_eta = float(self.get_parameter("ddim_eta").value)
        self.fixed_seed = int(self.get_parameter("fixed_seed").value)
        self.timestamp_match_mode = (
            str(self.get_parameter("timestamp_match_mode").value).strip().lower()
        )
        self.max_joint_time_diff_ms = float(
            self.get_parameter("max_joint_time_diff_ms").value
        )
        qos_rel = str(self.get_parameter("qos_reliability").value).strip().lower()
        device_str = str(self.get_parameter("device").value).strip()
        use_bf16 = bool(self.get_parameter("use_bf16").value)
        self.num_points = int(self.get_parameter("num_points").value)
        self.log_interval_sec = float(self.get_parameter("log_interval_sec").value)

        if self.timestamp_match_mode not in ("midpoint", "cam0", "cam1", "latest"):
            raise ValueError(
                f"Unsupported timestamp_match_mode={self.timestamp_match_mode!r}; "
                "use midpoint|cam0|cam1|latest"
            )
        if self.output_msg_type not in ("float64", "float32"):
            raise ValueError(
                f"Unsupported output_msg_type={self.output_msg_type!r}; use float64|float32"
            )
        if use_vae_mode not in ("auto", "true", "false"):
            raise ValueError(
                f"Unsupported use_vae_decoder={use_vae_mode!r}; use auto|true|false"
            )

        # Resolve compute device
        if device_str == "auto":
            device_str = "cuda" if torch.cuda.is_available() else "cpu"
        if device_str.startswith("cuda") and not torch.cuda.is_available():
            self.get_logger().warning(
                "CUDA requested but not available; falling back to CPU."
            )
            device_str = "cpu"
        self.device = torch.device(device_str)
        self.amp_dtype = (
            torch.bfloat16
            if (use_bf16 and self.device.type == "cuda" and torch.cuda.is_bf16_supported())
            else None
        )

        # Load Diffusion Policy checkpoint (and optional VAE decoder)
        if not self.policy_ckpt_path.is_file():
            raise FileNotFoundError(
                f"Policy checkpoint not found: {self.policy_ckpt_path}"
            )

        self.get_logger().info(
            f"Loading policy checkpoint: {self.policy_ckpt_path} on {self.device}"
        )
        raw_ckpt = torch.load(
            str(self.policy_ckpt_path), map_location="cpu", weights_only=True
        )
        ckpt_vae_dir = raw_ckpt.get("vae_ckpt_dir")
        del raw_ckpt

        self.policy = HumanPoseDiffusionPolicy.from_checkpoint(
            str(self.policy_ckpt_path),
            map_location=self.device,
            pretrained_vision=False,
        ).eval()
        self.cfg = self.policy.config
        self.num_inference_steps = (
            req_infer_steps if req_infer_steps > 0 else self.cfg.num_inference_steps
        )
        self.proprio_mode = _select_proprio_mode(
            self.cfg.proprio_dim, requested_proprio_mode
        )

        # Determine whether to use the human pose VAE decoder
        if use_vae_mode == "true":
            need_vae = True
        elif use_vae_mode == "false":
            need_vae = False
        else:
            need_vae = self.cfg.target_space == "latent"

        self.vae_decoder: TetherDecoder | None = None
        if need_vae:
            decoder_path = _resolve_vae_decoder_path(
                vae_param or None,
                str(ckpt_vae_dir) if ckpt_vae_dir else None,
                self.policy_ckpt_path,
            )
            self.get_logger().info(f"Loading human pose VAE decoder: {decoder_path}")
            self.vae_decoder = TetherVAE.load_decoder(
                decoder_path, map_location=self.device
            ).eval()
            if self.vae_decoder.config.latent_dim != self.cfg.action_dim:
                raise ValueError(
                    f"VAE decoder latent_dim={self.vae_decoder.config.latent_dim} does not match "
                    f"policy action_dim={self.cfg.action_dim}"
                )
            self.num_points = self.vae_decoder.config.num_points
            self.point_dim = self.vae_decoder.config.point_dim
        else:
            self.point_dim = 3
            if self.cfg.action_dim != self.num_points * self.point_dim:
                if self.cfg.action_dim % 3 == 0:
                    self.num_points = self.cfg.action_dim // 3
                else:
                    raise ValueError(
                        f"Direct Cartesian mode requires action_dim divisible by 3, got {self.cfg.action_dim}"
                    )
            self.get_logger().info(
                f"Running WITHOUT human pose VAE decoder (direct Cartesian output: "
                f"{self.cfg.pred_horizon} x {self.num_points} x {self.point_dim})"
            )

        # Warmup model so first live inference has low latency
        self._warmup_model()

        # Sensor state buffers
        self._cam_lock = threading.Lock()
        self._latest_cam0: CameraFrame | None = None
        self._latest_cam1: CameraFrame | None = None
        self._cam0_seq = 0
        self._cam1_seq = 0
        self._joint_fifo = JointStateFIFO(maxlen=self.joint_fifo_size)
        self._warned_unnamed_joints = False

        # Rolling observation history for obs_horizon (e.g., T_o = 2)
        self._obs_img_hist: deque[torch.Tensor] = deque(maxlen=self.cfg.obs_horizon)
        self._obs_prop_hist: deque[torch.Tensor] = deque(maxlen=self.cfg.obs_horizon)

        # QoS profiles
        reliability = (
            ReliabilityPolicy.RELIABLE
            if qos_rel == "reliable"
            else ReliabilityPolicy.BEST_EFFORT
        )
        cam_qos = QoSProfile(
            reliability=reliability,
            durability=DurabilityPolicy.VOLATILE,
            history=HistoryPolicy.KEEP_LAST,
            depth=2,
        )
        joint_qos = QoSProfile(
            reliability=reliability,
            durability=DurabilityPolicy.VOLATILE,
            history=HistoryPolicy.KEEP_LAST,
            depth=20,
        )
        pub_qos = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.VOLATILE,
            history=HistoryPolicy.KEEP_LAST,
            depth=10,
        )

        # Subscriptions
        cam0_compressed = _infer_is_compressed(self.cam0_topic, cam0_type)
        cam1_compressed = _infer_is_compressed(self.cam1_topic, cam1_type)

        if cam0_compressed:
            self._cam0_sub = self.create_subscription(
                CompressedImage, self.cam0_topic, self._on_cam0_compressed, cam_qos
            )
        else:
            self._cam0_sub = self.create_subscription(
                Image, self.cam0_topic, self._on_cam0_raw, cam_qos
            )

        if cam1_compressed:
            self._cam1_sub = self.create_subscription(
                CompressedImage, self.cam1_topic, self._on_cam1_compressed, cam_qos
            )
        else:
            self._cam1_sub = self.create_subscription(
                Image, self.cam1_topic, self._on_cam1_raw, cam_qos
            )

        self._joint_sub = self.create_subscription(
            JointState, self.joint_state_topic, self._on_joint_state, joint_qos
        )

        # Publisher
        msg_cls = (
            Float64MultiArray
            if self.output_msg_type == "float64"
            else Float32MultiArray
        )
        self._traj_pub = self.create_publisher(msg_cls, self.output_topic, pub_qos)
        self._output_layout = MultiArrayLayout(
            dim=[
                MultiArrayDimension(
                    label="step",
                    size=self.cfg.pred_horizon,
                    stride=self.cfg.pred_horizon * self.num_points * self.point_dim,
                ),
                MultiArrayDimension(
                    label="point",
                    size=self.num_points,
                    stride=self.num_points * self.point_dim,
                ),
                MultiArrayDimension(
                    label="xyz",
                    size=self.point_dim,
                    stride=self.point_dim,
                ),
            ],
            data_offset=0,
        )

        self.get_logger().info(
            f"Node ready | mode={'latent+VAE' if self.vae_decoder is not None else 'cartesian'} | "
            f"obs_horizon={self.cfg.obs_horizon} pred_horizon={self.cfg.pred_horizon} "
            f"img_size={self.cfg.img_size} proprio={self.proprio_mode}({self.cfg.proprio_dim}D) | "
            f"cam0={self.cam0_topic} ({'CompressedImage' if cam0_compressed else 'Image'}) | "
            f"cam1={self.cam1_topic} ({'CompressedImage' if cam1_compressed else 'Image'}) | "
            f"joint={self.joint_state_topic} (fifo={self.joint_fifo_size}) | "
            f"pub={self.output_topic} ({msg_cls.__name__}, {self.cfg.pred_horizon}x{self.num_points}x{self.point_dim}) | "
            f"loop={self.inference_hz:.1f}Hz ddim_steps={self.num_inference_steps} "
            f"amp={'bf16' if self.amp_dtype is not None else 'fp32'}"
        )

        # Start self-contained inference loop thread
        self._stop_event = threading.Event()
        self._inference_thread = threading.Thread(
            target=self._inference_loop,
            name="policy_inference_loop",
            daemon=True,
        )
        self._inference_thread.start()

    def _warmup_model(self) -> None:
        t0 = time.perf_counter()
        dummy_imgs = torch.zeros(
            (
                1,
                self.cfg.obs_horizon,
                self.cfg.num_cameras,
                3,
                self.cfg.img_size,
                self.cfg.img_size,
            ),
            device=self.device,
            dtype=torch.float32,
        )
        dummy_prop = torch.zeros(
            (1, self.cfg.obs_horizon, self.cfg.proprio_dim),
            device=self.device,
            dtype=torch.float32,
        )
        with torch.no_grad():
            _ = self._run_model_forward(dummy_imgs, dummy_prop)
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        self.get_logger().info(f"Model warmup completed in {dt_ms:.1f} ms")

    # ------------------------------------------------------------------
    # ROS 2 Subscription Callbacks (lightweight; decode runs in loop)
    # ------------------------------------------------------------------
    def _on_cam0_compressed(self, msg: CompressedImage) -> None:
        now_ns = self.get_clock().now().nanoseconds
        ts_ns = _stamp_to_ns(msg.header.stamp, now_ns)
        with self._cam_lock:
            self._cam0_seq += 1
            self._latest_cam0 = CameraFrame(
                timestamp_ns=ts_ns,
                is_compressed=True,
                seq=self._cam0_seq,
                compressed_bytes=bytes(msg.data),
            )

    def _on_cam1_compressed(self, msg: CompressedImage) -> None:
        now_ns = self.get_clock().now().nanoseconds
        ts_ns = _stamp_to_ns(msg.header.stamp, now_ns)
        with self._cam_lock:
            self._cam1_seq += 1
            self._latest_cam1 = CameraFrame(
                timestamp_ns=ts_ns,
                is_compressed=True,
                seq=self._cam1_seq,
                compressed_bytes=bytes(msg.data),
            )

    def _on_cam0_raw(self, msg: Image) -> None:
        now_ns = self.get_clock().now().nanoseconds
        ts_ns = _stamp_to_ns(msg.header.stamp, now_ns)
        with self._cam_lock:
            self._cam0_seq += 1
            self._latest_cam0 = CameraFrame(
                timestamp_ns=ts_ns,
                is_compressed=False,
                seq=self._cam0_seq,
                raw_bytes=bytes(msg.data),
                height=int(msg.height),
                width=int(msg.width),
                encoding=str(msg.encoding),
                step=int(msg.step),
            )

    def _on_cam1_raw(self, msg: Image) -> None:
        now_ns = self.get_clock().now().nanoseconds
        ts_ns = _stamp_to_ns(msg.header.stamp, now_ns)
        with self._cam_lock:
            self._cam1_seq += 1
            self._latest_cam1 = CameraFrame(
                timestamp_ns=ts_ns,
                is_compressed=False,
                seq=self._cam1_seq,
                raw_bytes=bytes(msg.data),
                height=int(msg.height),
                width=int(msg.width),
                encoding=str(msg.encoding),
                step=int(msg.step),
            )

    def _parse_joint_state(self, msg: JointState) -> np.ndarray | None:
        n_joints = len(self.joint_names)
        if msg.name:
            name_to_idx = {name: i for i, name in enumerate(msg.name)}
            order: list[int] = []
            for jn in self.joint_names:
                if jn not in name_to_idx:
                    return None
                order.append(name_to_idx[jn])
        else:
            if len(msg.position) < n_joints:
                return None
            if not self._warned_unnamed_joints:
                self._warned_unnamed_joints = True
                self.get_logger().warning(
                    "Received JointState with empty 'name' array; assuming canonical joint order."
                )
            order = list(range(n_joints))

        max_idx = max(order)
        if len(msg.position) <= max_idx:
            return None

        pos = np.asarray([msg.position[i] for i in order], dtype=np.float32)
        if self.proprio_mode == "pos":
            out = pos
        else:
            vel = (
                np.asarray([msg.velocity[i] for i in order], dtype=np.float32)
                if len(msg.velocity) > max_idx
                else np.zeros(n_joints, dtype=np.float32)
            )
            if self.proprio_mode == "pos_vel":
                out = np.concatenate([pos, vel], axis=0)
            else:
                eff = (
                    np.asarray([msg.effort[i] for i in order], dtype=np.float32)
                    if len(msg.effort) > max_idx
                    else np.zeros(n_joints, dtype=np.float32)
                )
                out = np.concatenate([pos, vel, eff], axis=0)

        if not np.isfinite(out).all():
            return None
        return out

    def _on_joint_state(self, msg: JointState) -> None:
        proprio = self._parse_joint_state(msg)
        if proprio is None:
            return
        now_ns = self.get_clock().now().nanoseconds
        ts_ns = _stamp_to_ns(msg.header.stamp, now_ns)
        self._joint_fifo.push(ts_ns, proprio)

    # ------------------------------------------------------------------
    # Self-Contained Inference Loop
    # ------------------------------------------------------------------
    def _select_target_timestamp(self, ts0_ns: int, ts1_ns: int) -> int:
        if self.timestamp_match_mode == "midpoint":
            return (ts0_ns + ts1_ns) // 2
        if self.timestamp_match_mode == "cam0":
            return ts0_ns
        if self.timestamp_match_mode == "cam1":
            return ts1_ns
        return max(ts0_ns, ts1_ns)

    @torch.no_grad()
    def _run_model_forward(
        self, images: torch.Tensor, proprio: torch.Tensor
    ) -> np.ndarray:
        gen = None
        if self.fixed_seed >= 0:
            gen = torch.Generator(device=self.device).manual_seed(self.fixed_seed)

        with torch.autocast(
            device_type=self.device.type,
            dtype=self.amp_dtype,
            enabled=self.amp_dtype is not None,
        ):
            pred_action = self.policy.predict_action(
                images,
                proprio,
                num_inference_steps=self.num_inference_steps,
                eta=self.ddim_eta,
                generator=gen,
            )

        pred_f32 = pred_action.float()  # (1, pred_horizon, action_dim)
        b, t_p, d = pred_f32.shape
        if self.vae_decoder is not None:
            cart = self.vae_decoder(pred_f32.reshape(b * t_p, d)).reshape(
                b, t_p, self.num_points, self.point_dim
            )
        else:
            cart = pred_f32.reshape(b, t_p, self.num_points, self.point_dim)
        return cart[0].detach().cpu().numpy()  # (pred_horizon, num_points, 3)

    def _publish_trajectory(self, traj_xyz: np.ndarray) -> None:
        if self.output_msg_type == "float64":
            msg = Float64MultiArray()
            msg.layout = self._output_layout
            msg.data = traj_xyz.astype(np.float64, copy=False).reshape(-1).tolist()
        else:
            msg = Float32MultiArray()
            msg.layout = self._output_layout
            msg.data = traj_xyz.astype(np.float32, copy=False).reshape(-1).tolist()
        self._traj_pub.publish(msg)

    def _inference_loop(self) -> None:
        period_sec = (1.0 / self.inference_hz) if self.inference_hz > 0.0 else 0.0
        last_wait_log = 0.0
        last_stat_log = time.perf_counter()
        last_stale_warn = 0.0
        iters_since_log = 0
        infer_ms_accum = 0.0
        match_ms_accum = 0.0
        cam_skew_ms_accum = 0.0

        while not self._stop_event.is_set() and rclpy.ok():
            loop_t0 = time.perf_counter()

            # 1. Take latest camera frames atomically
            with self._cam_lock:
                cam0 = self._latest_cam0
                cam1 = self._latest_cam1

            if cam0 is None or cam1 is None or len(self._joint_fifo) == 0:
                now = time.perf_counter()
                if now - last_wait_log >= 2.0:
                    last_wait_log = now
                    self.get_logger().info(
                        f"Waiting for inputs: cam0={'OK' if cam0 else 'waiting'}, "
                        f"cam1={'OK' if cam1 else 'waiting'}, "
                        f"joint_fifo={len(self._joint_fifo)}/{self._joint_fifo.maxlen}"
                    )
                self._stop_event.wait(0.02)
                continue

            # 2. Match best robot joint state by timestamp from bounded FIFO
            target_ts_ns = self._select_target_timestamp(
                cam0.timestamp_ns, cam1.timestamp_ns
            )
            matched = self._joint_fifo.find_closest(target_ts_ns)
            if matched is None:
                self._stop_event.wait(0.01)
                continue
            joint_entry, match_diff_ns, fifo_len = matched
            match_diff_ms = match_diff_ns / 1e6
            cam_skew_ms = abs(cam0.timestamp_ns - cam1.timestamp_ns) / 1e6

            if (
                self.max_joint_time_diff_ms > 0
                and match_diff_ms > self.max_joint_time_diff_ms
            ):
                now = time.perf_counter()
                if now - last_stale_warn >= 2.0:
                    last_stale_warn = now
                    self.get_logger().warning(
                        f"Timestamp match gap {match_diff_ms:.1f} ms exceeds threshold "
                        f"{self.max_joint_time_diff_ms:.1f} ms (cam skew={cam_skew_ms:.1f} ms, fifo={fifo_len})"
                    )

            try:
                # 3. Decode, resize, and serialize camera frames + matched robot state
                img0 = _decode_and_resize_frame(cam0, self.cfg.img_size)
                img1 = _decode_and_resize_frame(cam1, self.cfg.img_size)
                cam_pair = torch.stack([img0, img1], dim=0)  # (2, 3, H, W)
                prop_t = torch.from_numpy(joint_entry.proprio.copy())  # (proprio_dim,)

                # Maintain rolling obs_horizon window (pad first steps by clamping earliest obs)
                self._obs_img_hist.append(cam_pair)
                self._obs_prop_hist.append(prop_t)

                img_seq = list(self._obs_img_hist)
                prop_seq = list(self._obs_prop_hist)
                while len(img_seq) < self.cfg.obs_horizon:
                    img_seq.insert(0, img_seq[0])
                    prop_seq.insert(0, prop_seq[0])

                images_in = (
                    torch.stack(img_seq, dim=0)
                    .unsqueeze(0)
                    .to(self.device, non_blocking=True)
                )
                proprio_in = (
                    torch.stack(prop_seq, dim=0)
                    .unsqueeze(0)
                    .to(self.device, non_blocking=True)
                )

                # 4. Run model inference (+ optional VAE decode -> Cartesian trajectory)
                infer_t0 = time.perf_counter()
                traj_xyz = self._run_model_forward(
                    images_in, proprio_in
                )  # (pred_horizon, 12, 3)
                if self.device.type == "cuda":
                    torch.cuda.synchronize(self.device)
                infer_ms = (time.perf_counter() - infer_t0) * 1000.0

                # 5. Publish Cartesian trajectory as MultiArray
                if self._stop_event.is_set() or not rclpy.ok():
                    break
                self._publish_trajectory(traj_xyz)

                # Track periodic telemetry
                iters_since_log += 1
                infer_ms_accum += infer_ms
                match_ms_accum += match_diff_ms
                cam_skew_ms_accum += cam_skew_ms

                now = time.perf_counter()
                if (
                    self.log_interval_sec > 0
                    and (now - last_stat_log) >= self.log_interval_sec
                ):
                    elapsed = now - last_stat_log
                    hz = iters_since_log / max(elapsed, 1e-6)
                    self.get_logger().info(
                        f"Inference: {hz:.1f} Hz | avg_infer={infer_ms_accum / iters_since_log:.1f} ms | "
                        f"avg_joint_dt={match_ms_accum / iters_since_log:.2f} ms | "
                        f"avg_cam_skew={cam_skew_ms_accum / iters_since_log:.2f} ms | "
                        f"fifo={fifo_len}/{self._joint_fifo.maxlen}"
                    )
                    last_stat_log = now
                    iters_since_log = 0
                    infer_ms_accum = 0.0
                    match_ms_accum = 0.0
                    cam_skew_ms_accum = 0.0

            except Exception as exc:  # noqa: BLE001
                if self._stop_event.is_set() or not rclpy.ok():
                    break
                self.get_logger().error(f"Inference iteration error: {exc!r}")

            # Pace loop to target inference_hz
            if period_sec > 0.0:
                remaining = period_sec - (time.perf_counter() - loop_t0)
                if remaining > 0.0:
                    self._stop_event.wait(remaining)

    def shutdown(self) -> None:
        self._stop_event.set()
        if (
            self._inference_thread.is_alive()
            and threading.current_thread() is not self._inference_thread
        ):
            try:
                self._inference_thread.join(timeout=3.0)
            except KeyboardInterrupt:
                pass


def parse_cli_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="ROS 2 inference node for HumanPoseDiffusionPolicy (latent+VAE or direct Cartesian)."
    )
    parser.add_argument(
        "--policy-ckpt",
        type=str,
        default=os.environ.get("POLICY_CKPT", ""),
        help="Path to HumanPoseDiffusionPolicy checkpoint (.pt).",
    )
    parser.add_argument(
        "--vae-decoder-ckpt",
        type=str,
        default=os.environ.get("VAE_DECODER_CKPT", ""),
        help="Optional path to VAE decoder.pt or its directory (auto-resolved if latent policy; ignored if cartesian).",
    )
    parser.add_argument(
        "--use-vae-decoder",
        choices=["auto", "true", "false"],
        default="auto",
        help="Whether to decode outputs with the human pose VAE decoder (auto follows checkpoint target_space).",
    )
    parser.add_argument("--cam0-topic", type=str, default=DEFAULT_CAM0_TOPIC)
    parser.add_argument("--cam1-topic", type=str, default=DEFAULT_CAM1_TOPIC)
    parser.add_argument(
        "--cam0-type", choices=["auto", "compressed", "raw"], default="auto"
    )
    parser.add_argument(
        "--cam1-type", choices=["auto", "compressed", "raw"], default="auto"
    )
    parser.add_argument(
        "--joint-state-topic", type=str, default=DEFAULT_JOINT_STATE_TOPIC
    )
    parser.add_argument("--output-topic", type=str, default=DEFAULT_OUTPUT_TOPIC)
    parser.add_argument(
        "--output-msg-type", choices=["float64", "float32"], default="float64"
    )
    parser.add_argument(
        "--joint-names",
        type=str,
        default=",".join(CANONICAL_JOINT_NAMES),
        help="Comma-separated canonical joint names matching training order.",
    )
    parser.add_argument(
        "--proprio-mode",
        choices=["auto", "pos", "pos_vel", "pos_vel_eff"],
        default="auto",
    )
    parser.add_argument("--joint-fifo-size", type=int, default=500)
    parser.add_argument("--inference-hz", type=float, default=20.0)
    parser.add_argument(
        "--num-inference-steps",
        type=int,
        default=0,
        help="DDIM sampling steps (0 = use checkpoint config default).",
    )
    parser.add_argument("--ddim-eta", type=float, default=0.0)
    parser.add_argument(
        "--fixed-seed",
        type=int,
        default=42,
        help="Fixed DDIM noise seed for smooth trajectories (-1 for random each step).",
    )
    parser.add_argument(
        "--timestamp-match-mode",
        choices=["midpoint", "cam0", "cam1", "latest"],
        default="midpoint",
    )
    parser.add_argument("--max-joint-time-diff-ms", type=float, default=100.0)
    parser.add_argument(
        "--qos-reliability", choices=["best_effort", "reliable"], default="best_effort"
    )
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--no-bf16", action="store_true")
    parser.add_argument("--num-points", type=int, default=12)
    parser.add_argument("--log-interval-sec", type=float, default=5.0)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    raw_argv = sys.argv if argv is None else argv
    non_ros_args = remove_ros_args(raw_argv)[1:]
    args = parse_cli_args(non_ros_args)

    cli_defaults = {
        "policy_ckpt": args.policy_ckpt,
        "vae_decoder_ckpt": args.vae_decoder_ckpt,
        "use_vae_decoder": args.use_vae_decoder,
        "cam0_topic": args.cam0_topic,
        "cam1_topic": args.cam1_topic,
        "cam0_type": args.cam0_type,
        "cam1_type": args.cam1_type,
        "joint_state_topic": args.joint_state_topic,
        "output_topic": args.output_topic,
        "output_msg_type": args.output_msg_type,
        "joint_names": [s.strip() for s in args.joint_names.split(",") if s.strip()],
        "proprio_mode": args.proprio_mode,
        "joint_fifo_size": args.joint_fifo_size,
        "inference_hz": args.inference_hz,
        "num_inference_steps": args.num_inference_steps,
        "ddim_eta": args.ddim_eta,
        "fixed_seed": args.fixed_seed,
        "timestamp_match_mode": args.timestamp_match_mode,
        "max_joint_time_diff_ms": args.max_joint_time_diff_ms,
        "qos_reliability": args.qos_reliability,
        "device": args.device,
        "use_bf16": not args.no_bf16,
        "num_points": args.num_points,
        "log_interval_sec": args.log_interval_sec,
    }

    rclpy.init(args=raw_argv)
    node: HumanPosePolicyNode | None = None
    executor = MultiThreadedExecutor(num_threads=4)
    try:
        node = HumanPosePolicyNode(cli_defaults)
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

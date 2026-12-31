#!/usr/bin/env python3
"""ROS 2 Humble inference node for the Human Pose Diffusion Policy (with or without VAE decoder).

Subscribes to:
  - 2 RGB camera topics (sensor_msgs/CompressedImage or sensor_msgs/Image), buffered into bounded FIFOs
  - Robot joint state topic (sensor_msgs/JointState), buffered into a bounded FIFO
  - Optional robot gripper distance topic (std_msgs/Float64), buffered into a bounded FIFO

Runs a self-contained inference loop in a dedicated thread that:
  1. Uses the reference camera's latest timestamp (default: cam0) and historical offsets
     (t_ref - k * obs_step_ms, default 50 ms) to retrieve timestamp-synchronized camera,
     joint state, and gripper readings from their bounded FIFOs
  2. Decodes (with a bounded LRU cache), resizes, and serializes images + proprioception
     into model input tensors ordered oldest-to-newest
  3. Runs Diffusion Policy inference (and optional VAE decoding when target_space == 'latent')
  4. Publishes the predicted 3D Cartesian human pose trajectory as a MultiArray message
"""

from __future__ import annotations

import argparse
import io
import math
import os
import signal
import sys
import threading
import time
from collections import OrderedDict, deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import rclpy
import tf2_geometry_msgs
import torch
from geometry_msgs.msg import Point, PointStamped
from PIL import Image as PILImage
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from rclpy.utilities import remove_ros_args
from sensor_msgs.msg import CompressedImage, Image, JointState
from std_msgs.msg import (
    Float32MultiArray,
    Float64,
    Float64MultiArray,
    Header,
    MultiArrayDimension,
    MultiArrayLayout,
    String,
)
from std_srvs.srv import Trigger
from tf2_ros import Buffer, TransformListener
from urdf_parser_py.urdf import URDF
from visualization_msgs.msg import Marker, MarkerArray

from human_pose_policy_node.diffusion_policy import HumanPoseDiffusionPolicy
from human_pose_policy_node.model import TetherDecoder, TetherVAE

# Compatible with both Pillow < 9.1 (Ubuntu 22.04 / ROS 2 Humble) and Pillow >= 9.1
_PIL_BICUBIC = getattr(PILImage, "Resampling", PILImage).BICUBIC

DEFAULT_CAM0_TOPIC = "/in_hand_camera/image_raw/compressed"
DEFAULT_CAM1_TOPIC = "/third_person_camera/image_raw/compressed"
DEFAULT_CAM_FIFO_SIZE = 60
DEFAULT_OBS_STEP_MS = 50.0
DEFAULT_TIMESTAMP_MATCH_MODE = "cam0"
DEFAULT_JOINT_STATE_TOPIC = "/robot2/franka/joint_states"
DEFAULT_GRIPPER_STATE_TOPIC = "/gripper/current_distance"
DEFAULT_OUTPUT_TOPIC = "/human_pose_trajectory"
DEFAULT_GRIPPER_TRAJECTORY_TOPIC = "/human_gripper_trajectory"
DEFAULT_GRIPPER_COMMAND_TOPIC = "/hand/finger_distance"
DEFAULT_ARM_TETHER_POINTS_TOPIC = "/vmc2/arm/tether_points"
DEFAULT_ARM_TETHER_VIS_TOPIC = "retarget_marker"
DEFAULT_ARM_TETHER_PUBLISH_HZ = 20.0
DEFAULT_ARM_TETHER_ACTION_HORIZON = 0
DEFAULT_ARM_TETHER_TRACKING_MODE = "pure_pursuit"
DEFAULT_ARM_TETHER_LOOKAHEAD_STEPS = 8
DEFAULT_ARM_TETHER_EMA_ALPHA = 0.35
DEFAULT_ARM_TETHER_PURSUIT_WINDOW = 16
DEFAULT_ARM_TETHER_MAX_SPEED_MPS = 0.0
DEFAULT_ARM_TETHER_CHUNK_HZ = 20.0
DEFAULT_ARM_TETHER_ANTI_STALL_MAX_BOOST = 16
DEFAULT_ARM_TETHER_ANTI_STALL_VEL_THRESH_MPS = 0.015
DEFAULT_ARM_TETHER_ANTI_STALL_MOVE_THRESH_MPS = 0.030
DEFAULT_ARM_TETHER_ANTI_STALL_DELAY_SEC = 0.25
DEFAULT_ARM_TETHER_ANTI_STALL_RAMP_STEPS_PER_SEC = 12.0
DEFAULT_ARM_TETHER_ANTI_STALL_DECAY_STEPS_PER_SEC = 20.0
DEFAULT_ARM_TETHER_ANTI_STALL_INTENT_MIN_M = 0.015
DEFAULT_ARM_TETHER_ANTI_STALL_VEL_WINDOW_SEC = 0.15
DEFAULT_ARM_TETHER_ANTI_STALL_REVERSAL_TOL_M = 0.005
DEFAULT_ROBOT_NAMESPACE = "robot2"
DEFAULT_ROBOT_SIDE = "right"
DEFAULT_ROBOT_TETHER_SOURCE_FRAME = "world"
DEFAULT_N_ROBOT_TETHER_POINTS = 10
DEFAULT_EEF_LEVER_DISTANCE = 0.3
DEFAULT_EEF_OFFSET_VECTOR = (0.0, 0.0, 0.1)
DEFAULT_EEF_FRAME_Y_VECTOR = (-1.0, 0.0, 0.0)
DEFAULT_ROBOT_TETHER_PUBLISH_HZ = 20.0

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


class CameraFrameFIFO:
    """Thread-safe bounded FIFO buffer for timestamped camera frames."""

    def __init__(self, maxlen: int) -> None:
        if maxlen < 1:
            raise ValueError(f"cam_fifo_size must be >= 1, got {maxlen}")
        self._buf: deque[CameraFrame] = deque(maxlen=maxlen)
        self._lock = threading.Lock()

    @property
    def maxlen(self) -> int:
        assert self._buf.maxlen is not None
        return self._buf.maxlen

    def push(self, frame: CameraFrame) -> None:
        with self._lock:
            self._buf.append(frame)

    def latest(self) -> CameraFrame | None:
        with self._lock:
            return self._buf[-1] if self._buf else None

    def __len__(self) -> int:
        with self._lock:
            return len(self._buf)

    def find_closest(
        self, target_timestamp_ns: int
    ) -> tuple[CameraFrame, int, int] | None:
        """Find the FIFO frame whose timestamp is closest to target_timestamp_ns.

        Returns:
            (best_frame, abs_time_diff_ns, fifo_len) or None if FIFO is empty.
        """
        with self._lock:
            if not self._buf:
                return None
            snapshot = list(self._buf)

        best_frame = min(
            snapshot, key=lambda f: abs(f.timestamp_ns - target_timestamp_ns)
        )
        diff_ns = abs(best_frame.timestamp_ns - target_timestamp_ns)
        return best_frame, diff_ns, len(snapshot)


class _DecodedFrameCache:
    """Bounded LRU cache for decoded/resized camera tensors on the inference thread.

    Avoids decoding and resizing the same frame twice when it reappears in a
    historical observation slot (e.g., t_ref - 50 ms). Returned tensors must be
    treated as read-only (do not mutate in-place).
    """

    def __init__(self, maxlen: int) -> None:
        if maxlen < 1:
            raise ValueError(f"cache maxlen must be >= 1, got {maxlen}")
        self._maxlen = int(maxlen)
        self._cache: OrderedDict[tuple[int, int], torch.Tensor] = OrderedDict()

    def get_or_decode(
        self, cam_idx: int, frame: CameraFrame, img_size: int
    ) -> torch.Tensor:
        key = (int(cam_idx), int(frame.seq))
        cached = self._cache.get(key)
        if cached is not None:
            self._cache.move_to_end(key)
            return cached
        decoded = _decode_and_resize_frame(frame, img_size)
        self._cache[key] = decoded
        while len(self._cache) > self._maxlen:
            self._cache.popitem(last=False)
        return decoded


@dataclass(frozen=True)
class SyncedObsWindow:
    """Timestamp-synchronized observation window ordered oldest-to-newest."""

    ref_timestamp_ns: int
    index_timestamps_ns: list[int]
    cam0_frames: list[CameraFrame]
    cam1_frames: list[CameraFrame]
    proprios: list[np.ndarray]
    max_joint_diff_ms: float
    max_cam_skew_ms: float
    max_gripper_diff_ms: float
    hist_span_ms: float
    joint_fifo_len: int
    cam0_fifo_len: int
    cam1_fifo_len: int


def _select_reference_timestamp(mode: str, ts0_ns: int, ts1_ns: int) -> int:
    if mode == "cam0":
        return ts0_ns
    if mode == "cam1":
        return ts1_ns
    if mode == "midpoint":
        return (ts0_ns + ts1_ns) // 2
    if mode == "latest":
        return max(ts0_ns, ts1_ns)
    raise ValueError(
        f"Unsupported timestamp_match_mode={mode!r}; use cam0|cam1|midpoint|latest"
    )


def _sample_synchronized_window(
    cam0_fifo: CameraFrameFIFO,
    cam1_fifo: CameraFrameFIFO,
    joint_fifo: JointStateFIFO,
    gripper_fifo: GripperStateFIFO | None,
    *,
    obs_horizon: int,
    obs_step_ms: float,
    timestamp_match_mode: str,
    include_gripper_proprio: bool,
    default_gripper_distance: float,
) -> SyncedObsWindow | None:
    """Sample an `obs_horizon` observation window indexed by reference timestamps.

    For each slot k in [0 .. obs_horizon - 1] (oldest to newest), computes the desired
    timestamp `t_ref - (obs_horizon - 1 - k) * obs_step_ms`. In ``cam0`` / ``cam1``
    modes, selects the reference camera frame closest to that desired timestamp and
    uses that frame's actual timestamp to index the other camera, joint state, and
    gripper buffers. In ``midpoint`` / ``latest`` modes, selects both cameras closest
    to the desired timestamp and indexes joint/gripper from their combined timestamp.
    """
    if obs_horizon < 1:
        raise ValueError(f"obs_horizon must be >= 1, got {obs_horizon}")
    if obs_step_ms <= 0.0:
        raise ValueError(f"obs_step_ms must be > 0.0, got {obs_step_ms}")

    latest_cam0 = cam0_fifo.latest()
    latest_cam1 = cam1_fifo.latest()
    if latest_cam0 is None or latest_cam1 is None or len(joint_fifo) == 0:
        return None
    if (
        include_gripper_proprio
        and (gripper_fifo is None or len(gripper_fifo) == 0)
        and default_gripper_distance < 0.0
    ):
        return None

    ref_ts_ns = _select_reference_timestamp(
        timestamp_match_mode, latest_cam0.timestamp_ns, latest_cam1.timestamp_ns
    )
    step_ns = int(round(obs_step_ms * 1e6))

    index_timestamps_ns: list[int] = []
    cam0_frames: list[CameraFrame] = []
    cam1_frames: list[CameraFrame] = []
    proprios: list[np.ndarray] = []

    max_joint_diff_ms = 0.0
    max_cam_skew_ms = 0.0
    max_gripper_diff_ms = 0.0
    joint_fifo_len = 0
    cam0_fifo_len = 0
    cam1_fifo_len = 0

    for k in range(obs_horizon):
        desired_ts_ns = ref_ts_ns - (obs_horizon - 1 - k) * step_ns

        if timestamp_match_mode == "cam0":
            c0_match = cam0_fifo.find_closest(desired_ts_ns)
            if c0_match is None:
                return None
            c0_frame, _, c0_len = c0_match
            idx_ts_ns = c0_frame.timestamp_ns
            c1_match = cam1_fifo.find_closest(idx_ts_ns)
            if c1_match is None:
                return None
            c1_frame, _, c1_len = c1_match
        elif timestamp_match_mode == "cam1":
            c1_match = cam1_fifo.find_closest(desired_ts_ns)
            if c1_match is None:
                return None
            c1_frame, _, c1_len = c1_match
            idx_ts_ns = c1_frame.timestamp_ns
            c0_match = cam0_fifo.find_closest(idx_ts_ns)
            if c0_match is None:
                return None
            c0_frame, _, c0_len = c0_match
        else:
            c0_match = cam0_fifo.find_closest(desired_ts_ns)
            c1_match = cam1_fifo.find_closest(desired_ts_ns)
            if c0_match is None or c1_match is None:
                return None
            c0_frame, _, c0_len = c0_match
            c1_frame, _, c1_len = c1_match
            idx_ts_ns = _select_reference_timestamp(
                timestamp_match_mode, c0_frame.timestamp_ns, c1_frame.timestamp_ns
            )

        j_match = joint_fifo.find_closest(idx_ts_ns)
        if j_match is None:
            return None
        joint_entry, j_diff_ns, j_len = j_match
        proprio_vec = joint_entry.proprio.copy()

        g_diff_ms = 0.0
        if include_gripper_proprio:
            g_match = (
                gripper_fifo.find_closest(idx_ts_ns)
                if gripper_fifo is not None
                else None
            )
            if g_match is not None:
                grip_val = g_match[0].distance
                g_diff_ms = g_match[1] / 1e6
            elif default_gripper_distance >= 0.0:
                grip_val = default_gripper_distance
            else:
                return None
            proprio_vec = np.concatenate(
                [proprio_vec, np.array([grip_val], dtype=np.float32)], axis=0
            )

        index_timestamps_ns.append(idx_ts_ns)
        cam0_frames.append(c0_frame)
        cam1_frames.append(c1_frame)
        proprios.append(proprio_vec)

        max_joint_diff_ms = max(max_joint_diff_ms, j_diff_ns / 1e6)
        max_cam_skew_ms = max(
            max_cam_skew_ms, abs(c0_frame.timestamp_ns - c1_frame.timestamp_ns) / 1e6
        )
        max_gripper_diff_ms = max(max_gripper_diff_ms, g_diff_ms)
        joint_fifo_len = j_len
        cam0_fifo_len = c0_len
        cam1_fifo_len = c1_len

    hist_span_ms = (index_timestamps_ns[-1] - index_timestamps_ns[0]) / 1e6
    return SyncedObsWindow(
        ref_timestamp_ns=ref_ts_ns,
        index_timestamps_ns=index_timestamps_ns,
        cam0_frames=cam0_frames,
        cam1_frames=cam1_frames,
        proprios=proprios,
        max_joint_diff_ms=max_joint_diff_ms,
        max_cam_skew_ms=max_cam_skew_ms,
        max_gripper_diff_ms=max_gripper_diff_ms,
        hist_span_ms=hist_span_ms,
        joint_fifo_len=joint_fifo_len,
        cam0_fifo_len=cam0_fifo_len,
        cam1_fifo_len=cam1_fifo_len,
    )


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


@dataclass(frozen=True)
class GripperStateEntry:
    timestamp_ns: int
    distance: float


class GripperStateFIFO:
    """Thread-safe bounded FIFO buffer for timestamped robot gripper distances (m)."""

    def __init__(self, maxlen: int) -> None:
        if maxlen < 1:
            raise ValueError(f"gripper_fifo_size must be >= 1, got {maxlen}")
        self._buf: deque[GripperStateEntry] = deque(maxlen=maxlen)
        self._lock = threading.Lock()

    @property
    def maxlen(self) -> int:
        assert self._buf.maxlen is not None
        return self._buf.maxlen

    def push(self, timestamp_ns: int, distance: float) -> None:
        entry = GripperStateEntry(timestamp_ns=timestamp_ns, distance=float(distance))
        with self._lock:
            self._buf.append(entry)

    def __len__(self) -> int:
        with self._lock:
            return len(self._buf)

    def find_closest(
        self, target_timestamp_ns: int
    ) -> tuple[GripperStateEntry, int, int] | None:
        """Find the FIFO entry whose timestamp is closest to target_timestamp_ns."""
        with self._lock:
            if not self._buf:
                return None
            snapshot = list(self._buf)

        best_entry = min(
            snapshot, key=lambda e: abs(e.timestamp_ns - target_timestamp_ns)
        )
        diff_ns = abs(best_entry.timestamp_ns - target_timestamp_ns)
        return best_entry, diff_ns, len(snapshot)


def _extract_traj_eef_positions(traj_xyz: np.ndarray) -> np.ndarray:
    """Extract the per-step EEF anchor position (T, 3) from a tether trajectory (T, N, 3).

    Uses the midpoint of the two symmetric EEF lever tether points ([-2] and [-1]),
    which matches `eef_offset_vector` in `end_effector_frame` in both full (12-point)
    and `eef_only_mode` (3-point) trajectories.
    """
    if traj_xyz.shape[1] >= 2:
        return 0.5 * (traj_xyz[:, -2, :] + traj_xyz[:, -1, :])
    return traj_xyz[:, 0, :]


class AntiStallController:
    """Layer 1 on-path adaptive lookahead anti-stall controller for pure pursuit.

    Monitors live EEF speed from a short sliding window (net displacement over time
    to reject high-frequency TF jitter), verifies that the upcoming trajectory segment
    intends meaningful horizontal (XY) motion, and ramps an extra lookahead offset
    while stalled (with hysteresis on breakaway). Smoothly decays the boost back to
    zero once moving, resets immediately when gated off, and guards against walking
    past a horizontal U-turn/reversal peak.
    """

    def __init__(
        self,
        *,
        max_boost_steps: int = 0,
        vel_thresh_mps: float = DEFAULT_ARM_TETHER_ANTI_STALL_VEL_THRESH_MPS,
        move_thresh_mps: float = DEFAULT_ARM_TETHER_ANTI_STALL_MOVE_THRESH_MPS,
        delay_sec: float = DEFAULT_ARM_TETHER_ANTI_STALL_DELAY_SEC,
        ramp_steps_per_sec: float = DEFAULT_ARM_TETHER_ANTI_STALL_RAMP_STEPS_PER_SEC,
        decay_steps_per_sec: float = DEFAULT_ARM_TETHER_ANTI_STALL_DECAY_STEPS_PER_SEC,
        intent_min_m: float = DEFAULT_ARM_TETHER_ANTI_STALL_INTENT_MIN_M,
        vel_window_sec: float = DEFAULT_ARM_TETHER_ANTI_STALL_VEL_WINDOW_SEC,
        reversal_tol_m: float = DEFAULT_ARM_TETHER_ANTI_STALL_REVERSAL_TOL_M,
    ) -> None:
        if max_boost_steps < 0:
            raise ValueError(f"max_boost_steps must be >= 0, got {max_boost_steps}")
        if vel_thresh_mps < 0.0:
            raise ValueError(f"vel_thresh_mps must be >= 0.0, got {vel_thresh_mps}")
        if move_thresh_mps < vel_thresh_mps:
            raise ValueError(
                f"move_thresh_mps ({move_thresh_mps}) must be >= vel_thresh_mps ({vel_thresh_mps})"
            )
        if delay_sec < 0.0:
            raise ValueError(f"delay_sec must be >= 0.0, got {delay_sec}")
        if ramp_steps_per_sec < 0.0:
            raise ValueError(
                f"ramp_steps_per_sec must be >= 0.0, got {ramp_steps_per_sec}"
            )
        if decay_steps_per_sec < 0.0:
            raise ValueError(
                f"decay_steps_per_sec must be >= 0.0, got {decay_steps_per_sec}"
            )
        if intent_min_m < 0.0:
            raise ValueError(f"intent_min_m must be >= 0.0, got {intent_min_m}")
        if vel_window_sec <= 0.0:
            raise ValueError(f"vel_window_sec must be > 0.0, got {vel_window_sec}")
        if reversal_tol_m < 0.0:
            raise ValueError(f"reversal_tol_m must be >= 0.0, got {reversal_tol_m}")

        self._max_boost_steps = int(max_boost_steps)
        self._vel_thresh_mps = float(vel_thresh_mps)
        self._move_thresh_mps = float(move_thresh_mps)
        self._delay_sec = float(delay_sec)
        self._ramp_steps_per_sec = float(ramp_steps_per_sec)
        self._decay_steps_per_sec = float(decay_steps_per_sec)
        self._intent_min_m = float(intent_min_m)
        self._vel_window_sec = float(vel_window_sec)
        self._reversal_tol_m = float(reversal_tol_m)

        self._eef_hist: deque[tuple[float, np.ndarray]] = deque()
        self._last_update_time: float | None = None
        self._low_speed_accum_sec: float = 0.0
        self._is_stalled: bool = False
        self._boost_steps: float = 0.0
        self._last_speed_mps: float = 0.0

    def reset(self) -> None:
        self._eef_hist.clear()
        self._last_update_time = None
        self._low_speed_accum_sec = 0.0
        self._is_stalled = False
        self._boost_steps = 0.0
        self._last_speed_mps = 0.0

    def status(self) -> tuple[bool, float, float]:
        return (self._is_stalled, self._boost_steps, self._last_speed_mps)

    def update(
        self,
        *,
        current_eef_pos: np.ndarray | None,
        traj_eef: np.ndarray,
        k_star: int,
        base_lookahead_steps: int,
        now_sec: float | None,
        active: bool,
    ) -> int:
        if (
            self._max_boost_steps <= 0
            or not active
            or current_eef_pos is None
            or now_sec is None
        ):
            self.reset()
            return 0

        eef = np.asarray(current_eef_pos, dtype=np.float64).reshape(-1)
        if eef.shape != (3,) or not np.isfinite(eef).all():
            self.reset()
            return 0

        if self._last_update_time is None:
            dt = 0.0
        else:
            dt = min(max(0.0, now_sec - self._last_update_time), 0.5)
        self._last_update_time = now_sec

        if not self._eef_hist or now_sec > self._eef_hist[-1][0]:
            self._eef_hist.append((now_sec, eef.copy()))
        while (
            len(self._eef_hist) >= 2
            and (now_sec - self._eef_hist[1][0]) >= self._vel_window_sec
        ):
            self._eef_hist.popleft()

        span = (now_sec - self._eef_hist[0][0]) if len(self._eef_hist) >= 2 else 0.0
        has_vel = span > 1e-6
        speed_mps = (
            float(np.linalg.norm(eef - self._eef_hist[0][1]) / span) if has_vel else 0.0
        )
        self._last_speed_mps = speed_mps

        t_len = traj_eef.shape[0]
        max_probe = min(
            k_star + base_lookahead_steps + self._max_boost_steps, t_len - 1
        )
        xy_deltas = traj_eef[k_star : max_probe + 1, :2] - traj_eef[k_star, :2]
        max_upcoming_xy = (
            float(np.max(np.linalg.norm(xy_deltas, axis=1)))
            if xy_deltas.shape[0] > 0
            else 0.0
        )
        motion_intended = max_upcoming_xy >= self._intent_min_m

        if not motion_intended:
            self._is_stalled = False
            self._low_speed_accum_sec = 0.0
            self._boost_steps = max(
                0.0, self._boost_steps - self._decay_steps_per_sec * dt
            )
        elif not self._is_stalled:
            if has_vel and speed_mps < self._vel_thresh_mps:
                self._low_speed_accum_sec += dt
                if self._low_speed_accum_sec >= self._delay_sec:
                    self._is_stalled = True
            else:
                self._low_speed_accum_sec = 0.0

            if self._is_stalled:
                self._boost_steps = min(
                    float(self._max_boost_steps),
                    self._boost_steps + self._ramp_steps_per_sec * dt,
                )
            else:
                self._boost_steps = max(
                    0.0, self._boost_steps - self._decay_steps_per_sec * dt
                )
        else:
            if has_vel and speed_mps > self._move_thresh_mps:
                self._is_stalled = False
                self._low_speed_accum_sec = 0.0
                self._boost_steps = max(
                    0.0, self._boost_steps - self._decay_steps_per_sec * dt
                )
            else:
                self._boost_steps = min(
                    float(self._max_boost_steps),
                    self._boost_steps + self._ramp_steps_per_sec * dt,
                )

        return int(math.floor(self._boost_steps))

    def select_boosted_index(
        self,
        *,
        traj_eef: np.ndarray,
        current_eef_pos: np.ndarray,
        base_idx: int,
        boost_steps: int,
    ) -> int:
        """Advance lookahead from `base_idx` without walking past a horizontal U-turn peak."""
        t_len = traj_eef.shape[0]
        max_idx = min(base_idx + max(0, boost_steps), t_len - 1)
        if max_idx <= base_idx:
            return base_idx

        eef_xy = current_eef_pos[:2]
        best_idx = base_idx
        best_dist = float(np.linalg.norm(traj_eef[base_idx, :2] - eef_xy))
        for k in range(base_idx + 1, max_idx + 1):
            d = float(np.linalg.norm(traj_eef[k, :2] - eef_xy))
            if d >= best_dist:
                best_dist = d
                best_idx = k
            elif d < best_dist - self._reversal_tol_m:
                break
        return best_idx


class TrajectoryStepQueue:
    """Thread-safe trajectory tracker for publishing predicted tether poses.

    Supports three modes:
      - ``chunk`` (legacy): pops steps sequentially from the active chunk for
        `action_horizon` steps (or full `T` when `action_horizon == 0`) before
        switching to the newest pending chunk.
      - ``lookahead``: immediately adopts the newest pending chunk and tracks a
        constant lead offset (`k_star + lookahead_steps`) using elapsed time
        (or step count when `now_sec` is omitted).
      - ``pure_pursuit``: immediately adopts the newest pending chunk, finds the
        closest forward index `k_star` to `current_eef_pos` within
        `pursuit_search_window` (preventing U-turn jumps and advancing monotonically
        within a chunk), and publishes `min(k_star + lookahead_steps, T - 1)`.

    Optional EMA temporal blending (`ema_alpha`) and per-point velocity clamping
    (`max_speed_mps`) smooth transitions across chunk replans so targets do not
    teleport backward.
    """

    def __init__(
        self,
        action_horizon: int = 0,
        *,
        tracking_mode: str = "chunk",
        lookahead_steps: int = 0,
        ema_alpha: float = 1.0,
        pursuit_search_window: int = DEFAULT_ARM_TETHER_PURSUIT_WINDOW,
        max_speed_mps: float = 0.0,
        chunk_control_hz: float = DEFAULT_ARM_TETHER_CHUNK_HZ,
        anti_stall_max_boost_steps: int = 0,
        anti_stall_vel_thresh_mps: float = DEFAULT_ARM_TETHER_ANTI_STALL_VEL_THRESH_MPS,
        anti_stall_move_thresh_mps: float = DEFAULT_ARM_TETHER_ANTI_STALL_MOVE_THRESH_MPS,
        anti_stall_delay_sec: float = DEFAULT_ARM_TETHER_ANTI_STALL_DELAY_SEC,
        anti_stall_ramp_steps_per_sec: float = DEFAULT_ARM_TETHER_ANTI_STALL_RAMP_STEPS_PER_SEC,
        anti_stall_decay_steps_per_sec: float = DEFAULT_ARM_TETHER_ANTI_STALL_DECAY_STEPS_PER_SEC,
        anti_stall_intent_min_m: float = DEFAULT_ARM_TETHER_ANTI_STALL_INTENT_MIN_M,
        anti_stall_vel_window_sec: float = DEFAULT_ARM_TETHER_ANTI_STALL_VEL_WINDOW_SEC,
    ) -> None:
        if action_horizon < 0:
            raise ValueError(f"action_horizon must be >= 0, got {action_horizon}")
        mode = tracking_mode.strip().lower()
        if mode not in ("chunk", "lookahead", "pure_pursuit"):
            raise ValueError(
                f"Unsupported tracking_mode={tracking_mode!r}; "
                "use chunk|lookahead|pure_pursuit"
            )
        if lookahead_steps < 0:
            raise ValueError(f"lookahead_steps must be >= 0, got {lookahead_steps}")
        if not (0.0 < ema_alpha <= 1.0):
            raise ValueError(f"ema_alpha must be in (0, 1], got {ema_alpha}")
        if pursuit_search_window < 0:
            raise ValueError(
                f"pursuit_search_window must be >= 0, got {pursuit_search_window}"
            )
        if max_speed_mps < 0.0:
            raise ValueError(f"max_speed_mps must be >= 0.0, got {max_speed_mps}")
        if chunk_control_hz <= 0.0:
            raise ValueError(f"chunk_control_hz must be > 0.0, got {chunk_control_hz}")

        self._action_horizon = int(action_horizon)
        self._tracking_mode = mode
        self._lookahead_steps = int(lookahead_steps)
        self._ema_alpha = float(ema_alpha)
        self._pursuit_search_window = int(pursuit_search_window)
        self._max_speed_mps = float(max_speed_mps)
        self._chunk_control_hz = float(chunk_control_hz)

        self._lock = threading.Lock()
        self._active_steps: deque[tuple[np.ndarray, float | None]] = deque()
        self._pending_traj: np.ndarray | None = None
        self._pending_gripper: np.ndarray | None = None
        self._pending_seq: int = 0
        self._loaded_seq: int = 0

        self._active_traj: np.ndarray | None = None
        self._active_gripper: np.ndarray | None = None
        self._active_cursor: int = 0
        self._active_steps_since_load: int = 0
        self._active_loaded_time: float | None = None
        self._smoothed_pose: np.ndarray | None = None
        self._smoothed_gripper: float | None = None
        self._last_pub_time: float | None = None
        self._last_k_star: int = 0
        self._last_target_idx: int = 0
        self._last_used_eef_tf: bool = False
        self._anti_stall = AntiStallController(
            max_boost_steps=anti_stall_max_boost_steps,
            vel_thresh_mps=anti_stall_vel_thresh_mps,
            move_thresh_mps=anti_stall_move_thresh_mps,
            delay_sec=anti_stall_delay_sec,
            ramp_steps_per_sec=anti_stall_ramp_steps_per_sec,
            decay_steps_per_sec=anti_stall_decay_steps_per_sec,
            intent_min_m=anti_stall_intent_min_m,
            vel_window_sec=anti_stall_vel_window_sec,
        )

    def update_trajectory(
        self, traj_xyz: np.ndarray, gripper_traj: np.ndarray | None = None
    ) -> None:
        arr = np.asarray(traj_xyz, dtype=np.float64)
        if arr.ndim != 3 or arr.shape[0] < 1 or arr.shape[2] != 3:
            raise ValueError(
                f"Expected trajectory of shape (T, N, 3) with T >= 1, got {arr.shape}"
            )
        grip_arr: np.ndarray | None = None
        if gripper_traj is not None:
            grip_arr = np.asarray(gripper_traj, dtype=np.float64).reshape(-1)
            if grip_arr.shape != (arr.shape[0],):
                raise ValueError(
                    f"Expected gripper_traj of length {arr.shape[0]}, got {grip_arr.shape}"
                )
        with self._lock:
            self._pending_traj = arr.copy()
            self._pending_gripper = grip_arr.copy() if grip_arr is not None else None
            self._pending_seq += 1

    def _apply_smoothing(
        self,
        raw_pose: np.ndarray,
        raw_gripper: float | None,
        now_sec: float | None,
    ) -> tuple[np.ndarray, float | None]:
        """Apply optional EMA temporal blending and velocity slew-rate cap (caller holds lock)."""
        if self._smoothed_pose is None:
            pub_pose = raw_pose.copy()
            pub_gripper = raw_gripper
        else:
            if self._ema_alpha < 1.0:
                blended = (
                    1.0 - self._ema_alpha
                ) * self._smoothed_pose + self._ema_alpha * raw_pose
            else:
                blended = raw_pose.copy()

            if self._max_speed_mps > 0.0:
                if (
                    now_sec is not None
                    and self._last_pub_time is not None
                    and now_sec > self._last_pub_time
                ):
                    dt = now_sec - self._last_pub_time
                else:
                    dt = 1.0 / self._chunk_control_hz
                max_step = self._max_speed_mps * dt
                delta = blended - self._smoothed_pose
                norms = np.linalg.norm(delta, axis=1, keepdims=True)
                scale = np.minimum(1.0, max_step / np.maximum(norms, 1e-12))
                pub_pose = self._smoothed_pose + delta * scale
            else:
                pub_pose = blended

            if raw_gripper is None:
                pub_gripper = None
            elif self._smoothed_gripper is None:
                pub_gripper = raw_gripper
            else:
                pub_gripper = (
                    1.0 - self._ema_alpha
                ) * self._smoothed_gripper + self._ema_alpha * raw_gripper

        self._smoothed_pose = pub_pose.copy()
        self._smoothed_gripper = pub_gripper
        self._last_pub_time = now_sec
        return pub_pose, pub_gripper

    def pop_next_step_with_gripper(
        self,
        *,
        current_eef_pos: np.ndarray | None = None,
        now_sec: float | None = None,
        anti_stall_active: bool = True,
    ) -> tuple[np.ndarray, float | None] | None:
        with self._lock:
            if self._tracking_mode == "chunk":
                if not self._active_steps:
                    if (
                        self._pending_traj is None
                        or self._pending_seq == self._loaded_seq
                    ):
                        return None
                    n_steps = (
                        min(self._action_horizon, self._pending_traj.shape[0])
                        if self._action_horizon > 0
                        else self._pending_traj.shape[0]
                    )
                    for i in range(n_steps):
                        g_val = (
                            float(self._pending_gripper[i])
                            if self._pending_gripper is not None
                            else None
                        )
                        self._active_steps.append((self._pending_traj[i], g_val))
                    self._loaded_seq = self._pending_seq
                raw_pose, raw_gripper = self._active_steps.popleft()
                return self._apply_smoothing(raw_pose, raw_gripper, now_sec)

            # Continuous tracking modes: 'lookahead' and 'pure_pursuit'
            if self._pending_traj is not None and self._pending_seq != self._loaded_seq:
                self._active_traj = self._pending_traj
                self._active_gripper = self._pending_gripper
                self._loaded_seq = self._pending_seq
                self._active_cursor = 0
                self._active_steps_since_load = 0
                self._active_loaded_time = now_sec

            if self._active_traj is None:
                return None

            t_len = self._active_traj.shape[0]
            used_eef = False
            k_star: int | None = None
            eef: np.ndarray | None = None
            traj_eef: np.ndarray | None = None

            if self._tracking_mode == "pure_pursuit" and current_eef_pos is not None:
                eef_cand = np.asarray(current_eef_pos, dtype=np.float64).reshape(-1)
                if eef_cand.shape == (3,) and np.isfinite(eef_cand).all():
                    eef = eef_cand
                    traj_eef = _extract_traj_eef_positions(self._active_traj)
                    search_start = min(self._active_cursor, t_len - 1)
                    if self._pursuit_search_window > 0:
                        search_end = min(
                            t_len - 1, search_start + self._pursuit_search_window
                        )
                    else:
                        search_end = t_len - 1
                    dists_sq = np.sum(
                        (traj_eef[search_start : search_end + 1] - eef) ** 2, axis=1
                    )
                    k_star = search_start + int(np.argmin(dists_sq))
                    self._active_cursor = k_star
                    used_eef = True

            if k_star is None:
                if now_sec is not None and self._active_loaded_time is not None:
                    elapsed_steps = int(
                        round(
                            max(0.0, now_sec - self._active_loaded_time)
                            * self._chunk_control_hz
                        )
                    )
                    k_star = min(max(self._active_cursor, elapsed_steps), t_len - 1)
                else:
                    k_star = min(
                        max(self._active_cursor, self._active_steps_since_load),
                        t_len - 1,
                    )
                self._active_cursor = k_star

            self._active_steps_since_load += 1
            base_idx = min(k_star + self._lookahead_steps, t_len - 1)
            if (
                self._tracking_mode == "pure_pursuit"
                and used_eef
                and eef is not None
                and traj_eef is not None
            ):
                boost_int = self._anti_stall.update(
                    current_eef_pos=eef,
                    traj_eef=traj_eef,
                    k_star=k_star,
                    base_lookahead_steps=self._lookahead_steps,
                    now_sec=now_sec,
                    active=anti_stall_active,
                )
                target_idx = self._anti_stall.select_boosted_index(
                    traj_eef=traj_eef,
                    current_eef_pos=eef,
                    base_idx=base_idx,
                    boost_steps=boost_int,
                )
            else:
                self._anti_stall.reset()
                target_idx = base_idx
            raw_pose = self._active_traj[target_idx]
            raw_gripper = (
                float(self._active_gripper[target_idx])
                if self._active_gripper is not None
                else None
            )
            self._last_k_star = k_star
            self._last_target_idx = target_idx
            self._last_used_eef_tf = used_eef
            return self._apply_smoothing(raw_pose, raw_gripper, now_sec)

    def pop_next_step(
        self,
        *,
        current_eef_pos: np.ndarray | None = None,
        now_sec: float | None = None,
        anti_stall_active: bool = True,
    ) -> np.ndarray | None:
        item = self.pop_next_step_with_gripper(
            current_eef_pos=current_eef_pos,
            now_sec=now_sec,
            anti_stall_active=anti_stall_active,
        )
        return item[0] if item is not None else None

    def reset_anti_stall(self) -> None:
        with self._lock:
            self._anti_stall.reset()

    def get_anti_stall_status(self) -> tuple[bool, float, float]:
        with self._lock:
            return self._anti_stall.status()

    def get_tracking_status(self) -> tuple[int, int, bool]:
        with self._lock:
            return (
                self._last_k_star,
                self._last_target_idx,
                self._last_used_eef_tf,
            )

    def __len__(self) -> int:
        with self._lock:
            return len(self._active_steps)


def _build_gripper_command_msg(gripper_distance_m: float) -> Float64:
    """Build a Float64 gripper command message (m) for /hand/finger_distance."""
    msg = Float64()
    msg.data = float(gripper_distance_m)
    return msg


def _build_arm_tether_points_msg(
    pose_xyz: np.ndarray, *, eef_only_mode: bool = False
) -> Float64MultiArray:
    """Build a Float64MultiArray target tether message matching phantom_ops_retarget_node.

    Matches PhantomOpsRetarget._cb_landmarks: a Float64MultiArray with default layout
    and flat data [x0, y0, z0, x1, y1, z1, ...].
    """
    pts = np.asarray(pose_xyz, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 3:
        raise ValueError(f"Expected single-step pose of shape (N, 3), got {pts.shape}")
    if eef_only_mode:
        pts = pts[-3:]
    msg = Float64MultiArray()
    msg.data = pts.reshape(-1).tolist()
    return msg


def _build_arm_tether_vis_marker_array(
    stamp: Any,
    pose_xyz: np.ndarray,
    *,
    frame_id: str,
    side: str,
    eef_only_mode: bool = False,
) -> MarkerArray:
    """Build a MarkerArray visualizing single-step arm tether points like phantom_ops_retarget_node."""
    pts = np.asarray(pose_xyz, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 3:
        raise ValueError(f"Expected single-step pose of shape (N, 3), got {pts.shape}")
    if eef_only_mode:
        pts = pts[-3:]

    ma = MarkerArray()
    for i, point in enumerate(pts):
        m = Marker()
        m.header = Header()
        m.header.stamp = stamp
        m.header.frame_id = frame_id
        m.type = Marker.SPHERE
        m.action = Marker.ADD
        m.scale.x = 0.04
        m.scale.y = 0.04
        m.scale.z = 0.04
        m.color.a = 1.0
        if "left" in side:
            m.color.r = 1.0
            m.color.g = 0.5
            m.color.b = 0.0
        else:
            m.color.r = 0.0
            m.color.g = 0.5
            m.color.b = 1.0
        m.ns = f"{side}_arm_tether_points"
        m.id = i
        m.pose.position.x = float(point[0])
        m.pose.position.y = float(point[1])
        m.pose.position.z = float(point[2])
        ma.markers.append(m)
    return ma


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
                buf[: h * row_bytes].reshape(h, row_bytes)[:, : w * 3].reshape(h, w, 3)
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
        torch.from_numpy(rgb_np.copy())
        .permute(2, 0, 1)
        .contiguous()
        .float()
        .div_(255.0)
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


def _select_proprio_mode(
    proprio_dim: int, requested_mode: str, *, include_gripper_proprio: bool = False
) -> str:
    joint_dim = proprio_dim - 1 if include_gripper_proprio else proprio_dim
    mode = requested_mode.strip().lower()
    if mode != "auto":
        expected = {"pos": 7, "pos_vel": 14, "pos_vel_eff": 21}.get(mode)
        if expected is None:
            raise ValueError(
                f"Unsupported proprio_mode {requested_mode!r}; use auto|pos|pos_vel|pos_vel_eff"
            )
        if expected != joint_dim:
            raise ValueError(
                f"proprio_mode={mode!r} produces {expected} joint dims"
                f"{' (+1 gripper)' if include_gripper_proprio else ''}, "
                f"but policy expects proprio_dim={proprio_dim}"
            )
        return mode

    if joint_dim == 7:
        return "pos"
    if joint_dim == 14:
        return "pos_vel"
    if joint_dim == 21:
        return "pos_vel_eff"
    raise ValueError(
        f"Cannot auto-infer JointState proprioception mode for policy proprio_dim={proprio_dim} "
        f"(include_gripper_proprio={include_gripper_proprio}; supported JointState dims: 7=pos, 14=pos_vel, 21=pos_vel_eff)"
    )


def _qualify_frame(namespace: str, link_name: str) -> str:
    """Prefix a TF frame id with a namespace, unless the namespace is empty."""
    return f"{namespace}/{link_name}" if namespace else link_name


def _parse_float_vec3(raw: str) -> list[float]:
    parts = [s.strip() for s in raw.replace(",", " ").split() if s.strip()]
    if len(parts) != 3:
        raise ValueError(f"Expected 3 floats for vector argument, got {raw!r}")
    return [float(x) for x in parts]


def _parse_string_list(raw: str) -> list[str]:
    return [s.strip() for s in raw.replace(",", " ").split() if s.strip()]


def _sample_tether_points_along_chain(
    link_positions: Sequence[np.ndarray], n_points: int = 10
) -> tuple[list[np.ndarray], list[int]]:
    """Sample n_points uniformly by arc length along a chain of 3D link positions.

    Matches PhantomOpsRetarget.sample_tether_points_along_arm.
    """
    arm_xyz = np.asarray(link_positions, dtype=float)
    if arm_xyz.ndim != 2 or arm_xyz.shape[1] != 3 or arm_xyz.shape[0] < 2:
        return [], []
    if n_points < 1:
        return [], []

    arm_segment_lengths = np.linalg.norm(arm_xyz[1:] - arm_xyz[:-1], axis=1)
    arm_cumulative_length = np.cumsum(arm_segment_lengths)
    scaled_arm_length = float(arm_cumulative_length[-1])
    if scaled_arm_length <= 0.0:
        return [], []

    distances_along_arm = (
        np.linspace(0.0, 1.0, num=n_points + 1)[1:] * scaled_arm_length
    )

    tether_points: list[np.ndarray] = []
    segment_indices: list[int] = []
    for d in distances_along_arm:
        segment_index = int(np.searchsorted(arm_cumulative_length, d))
        if segment_index == len(arm_cumulative_length):
            segment_index -= 1
        segment_indices.append(segment_index)
        segment_start = arm_xyz[segment_index]
        segment_end = arm_xyz[segment_index + 1]
        segment_vector = segment_end - segment_start
        seg_len = float(np.linalg.norm(segment_vector))
        d_in_seg = float(d) - (
            float(arm_cumulative_length[segment_index - 1])
            if segment_index > 0
            else 0.0
        )
        if seg_len > 0.0:
            tether_point = segment_start + (d_in_seg / seg_len) * segment_vector
        else:
            tether_point = segment_start.copy()
        tether_points.append(tether_point)

    return tether_points, segment_indices


def _compute_eef_tether_points(
    eef_offset_vector: Sequence[float] | np.ndarray,
    eef_frame_y_vector: Sequence[float] | np.ndarray,
    lever_distance: float,
) -> list[np.ndarray]:
    """Compute the two end-effector lever tether points in the EEF frame.

    Matches PhantomOpsRetarget._get_eef_tether_points.
    """
    offset = np.asarray(eef_offset_vector, dtype=float)
    frame_y = np.asarray(eef_frame_y_vector, dtype=float)
    norm = float(np.linalg.norm(frame_y))
    if norm > 0.0:
        frame_y = frame_y / norm
    else:
        frame_y = np.array([1.0, 0.0, 0.0], dtype=float)

    return [
        frame_y * float(lever_distance) + offset,
        -frame_y * float(lever_distance) + offset,
    ]


def _build_robot_tether_marker_array(
    stamp: Any,
    target_points: Sequence[np.ndarray],
    segment_names: Sequence[str],
    *,
    robot_namespace: str,
    side: str,
) -> MarkerArray:
    """Build the robot tether points MarkerArray identically to PhantomOpsRetarget."""
    marker_namespace = (
        f"{robot_namespace}_{side}_arm_tether_points"
        if robot_namespace
        else f"{side}_arm_tether_points"
    )
    ma = MarkerArray()
    for i, (point, segment_name) in enumerate(zip(target_points, segment_names)):
        m = Marker()
        m.header = Header()
        m.header.stamp = stamp
        m.header.frame_id = _qualify_frame(robot_namespace, segment_name)
        m.type = Marker.CUBE
        m.action = Marker.ADD
        m.scale.x = 0.04
        m.scale.y = 0.04
        m.scale.z = 0.04
        m.color.a = 1.0
        if "left" in side:
            m.color.r = 1.0
            m.color.g = 0.5
            m.color.b = 0.0
        else:
            m.color.r = 0.0
            m.color.g = 0.5
            m.color.b = 1.0
        m.ns = marker_namespace
        m.id = i
        m.pose.position.x = float(point[0])
        m.pose.position.y = float(point[1])
        m.pose.position.z = float(point[2])
        ma.markers.append(m)
    return ma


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
        self.declare_parameter(
            "gripper_state_topic", str(cli_defaults["gripper_state_topic"])
        )
        self.declare_parameter("output_topic", str(cli_defaults["output_topic"]))
        self.declare_parameter(
            "gripper_trajectory_topic", str(cli_defaults["gripper_trajectory_topic"])
        )
        self.declare_parameter("output_msg_type", str(cli_defaults["output_msg_type"]))
        self.declare_parameter("joint_names", list(cli_defaults["joint_names"]))
        self.declare_parameter("proprio_mode", str(cli_defaults["proprio_mode"]))
        self.declare_parameter("cam_fifo_size", int(cli_defaults["cam_fifo_size"]))
        self.declare_parameter("obs_step_ms", float(cli_defaults["obs_step_ms"]))
        self.declare_parameter("joint_fifo_size", int(cli_defaults["joint_fifo_size"]))
        self.declare_parameter(
            "gripper_fifo_size", int(cli_defaults["gripper_fifo_size"])
        )
        self.declare_parameter(
            "default_gripper_distance", float(cli_defaults["default_gripper_distance"])
        )
        self.declare_parameter(
            "publish_gripper_command", bool(cli_defaults["publish_gripper_command"])
        )
        self.declare_parameter(
            "gripper_command_topic", str(cli_defaults["gripper_command_topic"])
        )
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
        self.declare_parameter(
            "compile_model", bool(cli_defaults.get("compile_model", True))
        )
        self.declare_parameter("num_points", int(cli_defaults["num_points"]))
        self.declare_parameter(
            "log_interval_sec", float(cli_defaults["log_interval_sec"])
        )
        # Robot tether point publishing parameters (matching phantom_ops_retarget_node)
        self.declare_parameter(
            "publish_robot_tether_points",
            bool(cli_defaults["publish_robot_tether_points"]),
        )
        self.declare_parameter("robot_namespace", str(cli_defaults["robot_namespace"]))
        self.declare_parameter("robot_side", str(cli_defaults["robot_side"]))
        self.declare_parameter(
            "robot_tether_points_topic",
            str(cli_defaults["robot_tether_points_topic"]),
        )
        self.declare_parameter(
            "robot_description_topic",
            str(cli_defaults["robot_description_topic"]),
        )
        self.declare_parameter(
            "robot_tether_source_frame",
            str(cli_defaults["robot_tether_source_frame"]),
        )
        self.declare_parameter(
            "link_names",
            list(cli_defaults["link_names"]) if cli_defaults["link_names"] else [""],
        )
        self.declare_parameter(
            "end_effector_frame", str(cli_defaults["end_effector_frame"])
        )
        self.declare_parameter(
            "n_robot_tether_points", int(cli_defaults["n_robot_tether_points"])
        )
        self.declare_parameter(
            "eef_tether_point_lever_distance",
            float(cli_defaults["eef_tether_point_lever_distance"]),
        )
        self.declare_parameter(
            "eef_offset_vector",
            [float(x) for x in cli_defaults["eef_offset_vector"]],
        )
        self.declare_parameter(
            "eef_frame_y_vector",
            [float(x) for x in cli_defaults["eef_frame_y_vector"]],
        )
        self.declare_parameter("eef_only_mode", bool(cli_defaults["eef_only_mode"]))
        self.declare_parameter(
            "robot_tether_publish_hz",
            float(cli_defaults["robot_tether_publish_hz"]),
        )
        # Step-by-step arm tether target publishing parameters (matching phantom_ops_retarget_node)
        self.declare_parameter(
            "publish_arm_tether_points",
            bool(cli_defaults["publish_arm_tether_points"]),
        )
        self.declare_parameter(
            "arm_tether_points_topic",
            str(cli_defaults["arm_tether_points_topic"]),
        )
        self.declare_parameter(
            "arm_tether_publish_hz",
            float(cli_defaults["arm_tether_publish_hz"]),
        )
        self.declare_parameter(
            "arm_tether_action_horizon",
            int(cli_defaults["arm_tether_action_horizon"]),
        )
        self.declare_parameter(
            "arm_tether_tracking_mode",
            str(cli_defaults["arm_tether_tracking_mode"]),
        )
        self.declare_parameter(
            "arm_tether_lookahead_steps",
            int(cli_defaults["arm_tether_lookahead_steps"]),
        )
        self.declare_parameter(
            "arm_tether_ema_alpha",
            float(cli_defaults["arm_tether_ema_alpha"]),
        )
        self.declare_parameter(
            "arm_tether_pursuit_window",
            int(cli_defaults["arm_tether_pursuit_window"]),
        )
        self.declare_parameter(
            "arm_tether_max_speed_mps",
            float(cli_defaults["arm_tether_max_speed_mps"]),
        )
        self.declare_parameter(
            "arm_tether_chunk_hz",
            float(cli_defaults["arm_tether_chunk_hz"]),
        )
        self.declare_parameter(
            "arm_tether_anti_stall_max_boost",
            int(cli_defaults["arm_tether_anti_stall_max_boost"]),
        )
        self.declare_parameter(
            "arm_tether_anti_stall_vel_thresh_mps",
            float(cli_defaults["arm_tether_anti_stall_vel_thresh_mps"]),
        )
        self.declare_parameter(
            "arm_tether_anti_stall_move_thresh_mps",
            float(cli_defaults["arm_tether_anti_stall_move_thresh_mps"]),
        )
        self.declare_parameter(
            "arm_tether_anti_stall_delay_sec",
            float(cli_defaults["arm_tether_anti_stall_delay_sec"]),
        )
        self.declare_parameter(
            "arm_tether_anti_stall_ramp_steps_per_sec",
            float(cli_defaults["arm_tether_anti_stall_ramp_steps_per_sec"]),
        )
        self.declare_parameter(
            "arm_tether_anti_stall_decay_steps_per_sec",
            float(cli_defaults["arm_tether_anti_stall_decay_steps_per_sec"]),
        )
        self.declare_parameter(
            "arm_tether_anti_stall_intent_min_m",
            float(cli_defaults["arm_tether_anti_stall_intent_min_m"]),
        )
        self.declare_parameter(
            "arm_tether_anti_stall_vel_window_sec",
            float(cli_defaults["arm_tether_anti_stall_vel_window_sec"]),
        )
        self.declare_parameter(
            "publish_arm_tether_vis",
            bool(cli_defaults["publish_arm_tether_vis"]),
        )
        self.declare_parameter(
            "arm_tether_vis_topic",
            str(cli_defaults["arm_tether_vis_topic"]),
        )
        self.declare_parameter(
            "arm_tether_vis_frame",
            str(cli_defaults["arm_tether_vis_frame"]),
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
        self.gripper_state_topic = str(self.get_parameter("gripper_state_topic").value)
        self.output_topic = str(self.get_parameter("output_topic").value)
        self.gripper_trajectory_topic = str(
            self.get_parameter("gripper_trajectory_topic").value
        )
        self.output_msg_type = (
            str(self.get_parameter("output_msg_type").value).strip().lower()
        )
        self.joint_names = tuple(
            str(x) for x in self.get_parameter("joint_names").value
        )
        requested_proprio_mode = str(self.get_parameter("proprio_mode").value)
        self.cam_fifo_size = int(self.get_parameter("cam_fifo_size").value)
        self.obs_step_ms = float(self.get_parameter("obs_step_ms").value)
        self.joint_fifo_size = int(self.get_parameter("joint_fifo_size").value)
        self.gripper_fifo_size = int(self.get_parameter("gripper_fifo_size").value)
        self.default_gripper_distance = float(
            self.get_parameter("default_gripper_distance").value
        )
        self.publish_gripper_command = bool(
            self.get_parameter("publish_gripper_command").value
        )
        self.gripper_command_topic = (
            str(self.get_parameter("gripper_command_topic").value).strip()
            or DEFAULT_GRIPPER_COMMAND_TOPIC
        )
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
        self.compile_model = bool(self.get_parameter("compile_model").value)
        self.num_points = int(self.get_parameter("num_points").value)
        self.log_interval_sec = float(self.get_parameter("log_interval_sec").value)

        # Robot tether point publishing config (matching phantom_ops_retarget_node)
        self.publish_robot_tether_points = bool(
            self.get_parameter("publish_robot_tether_points").value
        )
        self.robot_namespace = str(self.get_parameter("robot_namespace").value).strip()
        self.robot_side = str(self.get_parameter("robot_side").value).strip().lower()
        if self.robot_side not in ("left", "right"):
            raise ValueError(
                f"Unsupported robot_side={self.robot_side!r}; use left|right"
            )
        tether_topic_param = str(
            self.get_parameter("robot_tether_points_topic").value
        ).strip()
        self.robot_tether_points_topic = (
            tether_topic_param
            if tether_topic_param
            else (
                f"{self.robot_namespace}/tether_points"
                if self.robot_namespace
                else "tether_points"
            )
        )
        robot_desc_param = str(
            self.get_parameter("robot_description_topic").value
        ).strip()
        self.robot_description_topic = (
            robot_desc_param
            if robot_desc_param
            else (
                f"{self.robot_namespace}/robot_description"
                if self.robot_namespace
                else "robot_description"
            )
        )
        self.robot_tether_source_frame = (
            str(self.get_parameter("robot_tether_source_frame").value).strip()
            or DEFAULT_ROBOT_TETHER_SOURCE_FRAME
        )
        self._robot_cfg_lock = threading.Lock()
        self._link_names: list[str] = [
            str(x).strip()
            for x in self.get_parameter("link_names").value
            if str(x).strip()
        ]
        self._end_effector_frame: str = str(
            self.get_parameter("end_effector_frame").value
        ).strip()
        self.n_robot_tether_points = int(
            self.get_parameter("n_robot_tether_points").value
        )
        self.eef_tether_point_lever_distance = float(
            self.get_parameter("eef_tether_point_lever_distance").value
        )
        self.eef_offset_vector = np.asarray(
            self.get_parameter("eef_offset_vector").value, dtype=float
        )
        self.eef_frame_y_vector = np.asarray(
            self.get_parameter("eef_frame_y_vector").value, dtype=float
        )
        if self.eef_offset_vector.shape != (3,):
            raise ValueError(
                f"eef_offset_vector must have 3 elements, got {self.eef_offset_vector.tolist()}"
            )
        if self.eef_frame_y_vector.shape != (3,):
            raise ValueError(
                f"eef_frame_y_vector must have 3 elements, got {self.eef_frame_y_vector.tolist()}"
            )
        self.eef_only_mode = bool(self.get_parameter("eef_only_mode").value)
        self.robot_tether_publish_hz = float(
            self.get_parameter("robot_tether_publish_hz").value
        )
        # Step-by-step arm tether target publishing config (matching phantom_ops_retarget_node)
        self.publish_arm_tether_points = bool(
            self.get_parameter("publish_arm_tether_points").value
        )
        self.arm_tether_points_topic = (
            str(self.get_parameter("arm_tether_points_topic").value).strip()
            or DEFAULT_ARM_TETHER_POINTS_TOPIC
        )
        self.arm_tether_publish_hz = float(
            self.get_parameter("arm_tether_publish_hz").value
        )
        self.arm_tether_action_horizon = int(
            self.get_parameter("arm_tether_action_horizon").value
        )
        if self.arm_tether_action_horizon < 0:
            raise ValueError(
                f"arm_tether_action_horizon must be >= 0, got {self.arm_tether_action_horizon}"
            )
        self.arm_tether_tracking_mode = (
            str(self.get_parameter("arm_tether_tracking_mode").value).strip().lower()
        )
        self.arm_tether_lookahead_steps = int(
            self.get_parameter("arm_tether_lookahead_steps").value
        )
        self.arm_tether_ema_alpha = float(
            self.get_parameter("arm_tether_ema_alpha").value
        )
        self.arm_tether_pursuit_window = int(
            self.get_parameter("arm_tether_pursuit_window").value
        )
        self.arm_tether_max_speed_mps = float(
            self.get_parameter("arm_tether_max_speed_mps").value
        )
        self.arm_tether_chunk_hz = float(
            self.get_parameter("arm_tether_chunk_hz").value
        )
        self.arm_tether_anti_stall_max_boost = int(
            self.get_parameter("arm_tether_anti_stall_max_boost").value
        )
        self.arm_tether_anti_stall_vel_thresh_mps = float(
            self.get_parameter("arm_tether_anti_stall_vel_thresh_mps").value
        )
        self.arm_tether_anti_stall_move_thresh_mps = float(
            self.get_parameter("arm_tether_anti_stall_move_thresh_mps").value
        )
        self.arm_tether_anti_stall_delay_sec = float(
            self.get_parameter("arm_tether_anti_stall_delay_sec").value
        )
        self.arm_tether_anti_stall_ramp_steps_per_sec = float(
            self.get_parameter("arm_tether_anti_stall_ramp_steps_per_sec").value
        )
        self.arm_tether_anti_stall_decay_steps_per_sec = float(
            self.get_parameter("arm_tether_anti_stall_decay_steps_per_sec").value
        )
        self.arm_tether_anti_stall_intent_min_m = float(
            self.get_parameter("arm_tether_anti_stall_intent_min_m").value
        )
        self.arm_tether_anti_stall_vel_window_sec = float(
            self.get_parameter("arm_tether_anti_stall_vel_window_sec").value
        )
        self.publish_arm_tether_vis = bool(
            self.get_parameter("publish_arm_tether_vis").value
        )
        self.arm_tether_vis_topic = (
            str(self.get_parameter("arm_tether_vis_topic").value).strip()
            or DEFAULT_ARM_TETHER_VIS_TOPIC
        )
        arm_tether_vis_frame_param = str(
            self.get_parameter("arm_tether_vis_frame").value
        ).strip()
        self.arm_tether_vis_frame = (
            arm_tether_vis_frame_param
            if arm_tether_vis_frame_param
            else _qualify_frame(self.robot_namespace, "world")
        )

        if self.obs_step_ms <= 0.0:
            raise ValueError(f"obs_step_ms must be > 0.0, got {self.obs_step_ms}")
        if self.timestamp_match_mode not in ("midpoint", "cam0", "cam1", "latest"):
            raise ValueError(
                f"Unsupported timestamp_match_mode={self.timestamp_match_mode!r}; "
                "use cam0|cam1|midpoint|latest"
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
            if (
                use_bf16
                and self.device.type == "cuda"
                and torch.cuda.is_bf16_supported()
            )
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
        self._compiled_active = False
        if self.compile_model:
            if self.device.type == "cuda" and hasattr(torch, "compile"):
                try:
                    torch.set_float32_matmul_precision("high")
                    self.policy.unet = torch.compile(
                        self.policy.unet, mode="reduce-overhead"
                    )
                    self.policy.vision_encoder = torch.compile(
                        self.policy.vision_encoder, mode="default"
                    )
                    self._compiled_active = True
                    self.get_logger().info(
                        "Enabled torch.compile (unet=reduce-overhead, vision_encoder=default)"
                    )
                except Exception as exc:  # noqa: BLE001
                    self.get_logger().warning(
                        f"torch.compile failed ({exc!r}); continuing in eager mode."
                    )
            else:
                self.get_logger().info(
                    f"compile_model=True ignored on device={self.device.type} (CUDA required)."
                )
        self.cfg = self.policy.config
        self.include_gripper_proprio = bool(self.cfg.include_gripper_proprio)
        self.predict_gripper = bool(self.cfg.predict_gripper)
        self.pose_action_dim = (
            self.cfg.action_dim - 1 if self.predict_gripper else self.cfg.action_dim
        )
        self.num_inference_steps = (
            req_infer_steps if req_infer_steps > 0 else self.cfg.num_inference_steps
        )
        self.proprio_mode = _select_proprio_mode(
            self.cfg.proprio_dim,
            requested_proprio_mode,
            include_gripper_proprio=self.include_gripper_proprio,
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
            if self.vae_decoder.config.latent_dim != self.pose_action_dim:
                raise ValueError(
                    f"VAE decoder latent_dim={self.vae_decoder.config.latent_dim} does not match "
                    f"policy pose action_dim={self.pose_action_dim} "
                    f"(total action_dim={self.cfg.action_dim}, predict_gripper={self.predict_gripper})"
                )
            self.num_points = self.vae_decoder.config.num_points
            self.point_dim = self.vae_decoder.config.point_dim
        else:
            self.point_dim = 3
            if self.pose_action_dim != self.num_points * self.point_dim:
                if self.pose_action_dim % 3 == 0:
                    self.num_points = self.pose_action_dim // 3
                else:
                    raise ValueError(
                        f"Direct Cartesian mode requires pose action_dim divisible by 3, "
                        f"got {self.pose_action_dim} (total action_dim={self.cfg.action_dim}, "
                        f"predict_gripper={self.predict_gripper})"
                    )
            self.get_logger().info(
                f"Running WITHOUT human pose VAE decoder (direct Cartesian output: "
                f"{self.cfg.pred_horizon} x {self.num_points} x {self.point_dim})"
            )

        # Warmup model so first live inference has low latency
        self._warmup_model()

        # Sensor state buffers (all streams buffered with timestamps)
        self._cam_lock = threading.Lock()
        self._cam0_seq = 0
        self._cam1_seq = 0
        self._cam0_fifo = CameraFrameFIFO(maxlen=self.cam_fifo_size)
        self._cam1_fifo = CameraFrameFIFO(maxlen=self.cam_fifo_size)
        self._decoded_cam_cache = _DecodedFrameCache(
            maxlen=max(16, self.cfg.obs_horizon * 4)
        )
        self._joint_fifo = JointStateFIFO(maxlen=self.joint_fifo_size)
        self._gripper_fifo: GripperStateFIFO | None = (
            GripperStateFIFO(maxlen=self.gripper_fifo_size)
            if self.include_gripper_proprio
            else None
        )
        self._warned_unnamed_joints = False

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
            depth=10,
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
        self._gripper_sub = None
        if self.include_gripper_proprio:
            self._gripper_sub = self.create_subscription(
                Float64, self.gripper_state_topic, self._on_gripper_state, joint_qos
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
        self._gripper_traj_pub = None
        self._gripper_output_layout: MultiArrayLayout | None = None
        if self.predict_gripper:
            self._gripper_traj_pub = self.create_publisher(
                msg_cls, self.gripper_trajectory_topic, pub_qos
            )
            self._gripper_output_layout = MultiArrayLayout(
                dim=[
                    MultiArrayDimension(
                        label="step",
                        size=self.cfg.pred_horizon,
                        stride=self.cfg.pred_horizon,
                    )
                ],
                data_offset=0,
            )

        # Step-by-step arm tether points & gripper command publisher + visualization
        self._teleop_gate_lock = threading.Lock()
        self.teleop_gate = False
        self.teleop_gate_srv = self.create_service(
            Trigger, "teleop_toggle", self.teleop_gate_callback
        )
        self._arm_tether_pub = None
        self._arm_tether_vis_pub = None
        self._gripper_cmd_pub = None
        self._arm_tether_timer = None
        self._arm_tether_queue = TrajectoryStepQueue(
            action_horizon=self.arm_tether_action_horizon,
            tracking_mode=self.arm_tether_tracking_mode,
            lookahead_steps=self.arm_tether_lookahead_steps,
            ema_alpha=self.arm_tether_ema_alpha,
            pursuit_search_window=self.arm_tether_pursuit_window,
            max_speed_mps=self.arm_tether_max_speed_mps,
            chunk_control_hz=self.arm_tether_chunk_hz,
            anti_stall_max_boost_steps=self.arm_tether_anti_stall_max_boost,
            anti_stall_vel_thresh_mps=self.arm_tether_anti_stall_vel_thresh_mps,
            anti_stall_move_thresh_mps=self.arm_tether_anti_stall_move_thresh_mps,
            anti_stall_delay_sec=self.arm_tether_anti_stall_delay_sec,
            anti_stall_ramp_steps_per_sec=self.arm_tether_anti_stall_ramp_steps_per_sec,
            anti_stall_decay_steps_per_sec=self.arm_tether_anti_stall_decay_steps_per_sec,
            anti_stall_intent_min_m=self.arm_tether_anti_stall_intent_min_m,
            anti_stall_vel_window_sec=self.arm_tether_anti_stall_vel_window_sec,
        )
        if self.publish_arm_tether_points:
            self._arm_tether_pub = self.create_publisher(
                Float64MultiArray, self.arm_tether_points_topic, QoSProfile(depth=10)
            )
        if self.publish_arm_tether_vis:
            self._arm_tether_vis_pub = self.create_publisher(
                MarkerArray, self.arm_tether_vis_topic, QoSProfile(depth=10)
            )
        if self.predict_gripper and self.publish_gripper_command:
            self._gripper_cmd_pub = self.create_publisher(
                Float64, self.gripper_command_topic, QoSProfile(depth=10)
            )
        arm_tether_active = (
            self.publish_arm_tether_points
            or self.publish_arm_tether_vis
            or (self.predict_gripper and self.publish_gripper_command)
        )
        if arm_tether_active and self.arm_tether_publish_hz > 0.0:
            self._arm_tether_timer = self.create_timer(
                1.0 / self.arm_tether_publish_hz,
                self._publish_next_arm_tether_step,
            )

        # Robot tether point publisher (same MarkerArray format/TF logic as phantom_ops_retarget_node)
        self._tf_buffer: Buffer | None = None
        self._tf_listener: TransformListener | None = None
        self._urdf_sub = None
        self._robot_tether_pub = None
        self._robot_tether_timer = None
        need_tf = self.publish_robot_tether_points or (
            self.arm_tether_tracking_mode == "pure_pursuit" and arm_tether_active
        )
        if need_tf:
            self._tf_buffer = Buffer()
            self._tf_listener = TransformListener(self._tf_buffer, self)
            urdf_qos = QoSProfile(
                depth=10,
                durability=DurabilityPolicy.TRANSIENT_LOCAL,
                reliability=ReliabilityPolicy.RELIABLE,
            )
            self._urdf_sub = self.create_subscription(
                String, self.robot_description_topic, self._on_urdf, urdf_qos
            )
        if self.publish_robot_tether_points:
            self._robot_tether_pub = self.create_publisher(
                MarkerArray, self.robot_tether_points_topic, QoSProfile(depth=10)
            )
            if self.robot_tether_publish_hz > 0.0:
                self._robot_tether_timer = self.create_timer(
                    1.0 / self.robot_tether_publish_hz,
                    self._publish_robot_tether_points,
                )

        gripper_cmd_desc = (
            self.gripper_command_topic if self.publish_gripper_command else "OFF"
        )
        self.get_logger().info(
            f"Node ready | mode={'latent+VAE' if self.vae_decoder is not None else 'cartesian'}"
            f"{'+gripper' if self.predict_gripper else ''} | "
            f"obs_horizon={self.cfg.obs_horizon} pred_horizon={self.cfg.pred_horizon} "
            f"img_size={self.cfg.img_size} proprio={self.proprio_mode}"
            f"{'+gripper' if self.include_gripper_proprio else ''}({self.cfg.proprio_dim}D) | "
            f"cam0={self.cam0_topic} ({'CompressedImage' if cam0_compressed else 'Image'}) | "
            f"cam1={self.cam1_topic} ({'CompressedImage' if cam1_compressed else 'Image'}) | "
            f"cam_fifo={self.cam_fifo_size} obs_step={self.obs_step_ms:.1f}ms ts_ref={self.timestamp_match_mode} | "
            f"joint={self.joint_state_topic} (fifo={self.joint_fifo_size}) | "
            f"gripper_in={'OFF' if not self.include_gripper_proprio else f'{self.gripper_state_topic} (fifo={self.gripper_fifo_size}, default={self.default_gripper_distance})'} | "
            f"pub={self.output_topic} ({msg_cls.__name__}, {self.cfg.pred_horizon}x{self.num_points}x{self.point_dim}) | "
            f"gripper_out={'OFF' if not self.predict_gripper else f'traj={self.gripper_trajectory_topic} ({msg_cls.__name__}, {self.cfg.pred_horizon}) cmd={gripper_cmd_desc} clip=[{self.cfg.gripper_clip_min:.3f},{self.cfg.gripper_clip_max:.3f}]m'} | "
            f"arm_tether={'OFF' if not self.publish_arm_tether_points else f'{self.arm_tether_points_topic} (Float64MultiArray, hz={self.arm_tether_publish_hz:.1f}, mode={self.arm_tether_tracking_mode}, lead={self.arm_tether_lookahead_steps}, ema={self.arm_tether_ema_alpha:.2f}, pursuit_win={self.arm_tether_pursuit_window}, max_speed={self.arm_tether_max_speed_mps:.2f}m/s, chunk_hz={self.arm_tether_chunk_hz:.1f}, anti_stall=+{self.arm_tether_anti_stall_max_boost}st, horizon={self.arm_tether_action_horizon or self.cfg.pred_horizon}, teleop_gate=closed)'} | "
            f"arm_tether_vis={'OFF' if not self.publish_arm_tether_vis else f'{self.arm_tether_vis_topic} (MarkerArray, frame={self.arm_tether_vis_frame})'} | "
            f"robot_tether={'OFF' if not self.publish_robot_tether_points else f'{self.robot_tether_points_topic} (ns={self.robot_namespace}, side={self.robot_side})'} | "
            f"loop={self.inference_hz:.1f}Hz ddim_steps={self.num_inference_steps} "
            f"amp={'bf16' if self.amp_dtype is not None else 'fp32'} "
            f"compile={'on' if self._compiled_active else 'off'}"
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
        warmup_iters = 2 if getattr(self, "_compiled_active", False) else 1
        with torch.no_grad():
            for _ in range(warmup_iters):
                _ = self._run_model_forward(dummy_imgs, dummy_prop)
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        self.get_logger().info(
            f"Model warmup ({warmup_iters} iters) completed in {dt_ms:.1f} ms"
        )

    # ------------------------------------------------------------------
    # ROS 2 Subscription Callbacks (lightweight; decode runs in loop)
    # ------------------------------------------------------------------
    def _on_cam0_compressed(self, msg: CompressedImage) -> None:
        now_ns = self.get_clock().now().nanoseconds
        ts_ns = _stamp_to_ns(msg.header.stamp, now_ns)
        with self._cam_lock:
            self._cam0_seq += 1
            seq = self._cam0_seq
        self._cam0_fifo.push(
            CameraFrame(
                timestamp_ns=ts_ns,
                is_compressed=True,
                seq=seq,
                compressed_bytes=bytes(msg.data),
            )
        )

    def _on_cam1_compressed(self, msg: CompressedImage) -> None:
        now_ns = self.get_clock().now().nanoseconds
        ts_ns = _stamp_to_ns(msg.header.stamp, now_ns)
        with self._cam_lock:
            self._cam1_seq += 1
            seq = self._cam1_seq
        self._cam1_fifo.push(
            CameraFrame(
                timestamp_ns=ts_ns,
                is_compressed=True,
                seq=seq,
                compressed_bytes=bytes(msg.data),
            )
        )

    def _on_cam0_raw(self, msg: Image) -> None:
        now_ns = self.get_clock().now().nanoseconds
        ts_ns = _stamp_to_ns(msg.header.stamp, now_ns)
        with self._cam_lock:
            self._cam0_seq += 1
            seq = self._cam0_seq
        self._cam0_fifo.push(
            CameraFrame(
                timestamp_ns=ts_ns,
                is_compressed=False,
                seq=seq,
                raw_bytes=bytes(msg.data),
                height=int(msg.height),
                width=int(msg.width),
                encoding=str(msg.encoding),
                step=int(msg.step),
            )
        )

    def _on_cam1_raw(self, msg: Image) -> None:
        now_ns = self.get_clock().now().nanoseconds
        ts_ns = _stamp_to_ns(msg.header.stamp, now_ns)
        with self._cam_lock:
            self._cam1_seq += 1
            seq = self._cam1_seq
        self._cam1_fifo.push(
            CameraFrame(
                timestamp_ns=ts_ns,
                is_compressed=False,
                seq=seq,
                raw_bytes=bytes(msg.data),
                height=int(msg.height),
                width=int(msg.width),
                encoding=str(msg.encoding),
                step=int(msg.step),
            )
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

    def _on_gripper_state(self, msg: Float64) -> None:
        if self._gripper_fifo is None:
            return
        val = float(msg.data)
        if not np.isfinite(val):
            return
        ts_ns = self.get_clock().now().nanoseconds
        self._gripper_fifo.push(ts_ns, val)

    # ------------------------------------------------------------------
    # Robot Tether Point Sampling & Publishing (matching phantom_ops_retarget_node)
    # ------------------------------------------------------------------
    def _on_urdf(self, msg: String) -> None:
        try:
            urdf = URDF.from_xml_string(msg.data)
        except Exception as exc:  # noqa: BLE001
            self.get_logger().warning(
                f"Failed to parse URDF from {self.robot_description_topic}: {exc!r}"
            )
            return

        link_names = [link.name for link in urdf.links]
        with self._robot_cfg_lock:
            if any("fr3" in ln for ln in link_names):
                if not self._link_names:
                    self._link_names = [f"fr3_link{i}" for i in range(9)]
                if not self._end_effector_frame:
                    if any("robotiq" in ln for ln in link_names):
                        self._end_effector_frame = "robotiq_140_robotiq_arg2f_base_link"
                    else:
                        self._end_effector_frame = "fr3_hand_tcp"
            elif any("l_gripperA" in ln for ln in link_names):
                if not self._link_names:
                    if self.robot_side == "left":
                        self._link_names = ["body_link"] + [
                            f"l_link{i}" for i in range(1, 8)
                        ]
                    else:
                        self._link_names = ["body_link"] + [
                            f"r_link{i}" for i in range(1, 8)
                        ]
                if not self._end_effector_frame:
                    self._end_effector_frame = (
                        "l_gripperA_link"
                        if self.robot_side == "left"
                        else "r_gripperA_link"
                    )

            resolved_links = list(self._link_names)
            resolved_eef = self._end_effector_frame

        if resolved_links and resolved_eef:
            self.get_logger().info(
                f"Robot tether config resolved from URDF: "
                f"links={resolved_links[0]}..{resolved_links[-1]} ({len(resolved_links)}), "
                f"eef={resolved_eef}"
            )
        else:
            self.get_logger().warning(
                "URDF did not resolve link_names/end_effector_frame; "
                "pass link_names and end_effector_frame parameters explicitly."
            )

    def _get_robot_link_positions(self, link_names: Sequence[str]) -> list[np.ndarray]:
        if self._tf_buffer is None:
            return []
        positions: list[np.ndarray] = []
        for link_name in link_names:
            try:
                transform = self._tf_buffer.lookup_transform(
                    self.robot_tether_source_frame,
                    _qualify_frame(self.robot_namespace, link_name),
                    rclpy.time.Time(),
                )
                t = transform.transform.translation
                positions.append(np.array([t.x, t.y, t.z], dtype=float))
            except Exception as exc:  # noqa: BLE001
                self.get_logger().warning(
                    f"Failed to lookup TF transform for {link_name}: {exc}",
                    throttle_duration_sec=2.0,
                )
                return []
        return positions

    def _sample_tether_points_along_robot(
        self, link_names: Sequence[str]
    ) -> tuple[list[np.ndarray], list[str]]:
        if self._tf_buffer is None:
            return [], []
        link_positions = self._get_robot_link_positions(link_names)
        if not link_positions:
            return [], []

        tether_points, segment_indices = _sample_tether_points_along_chain(
            link_positions, self.n_robot_tether_points
        )
        target_points: list[np.ndarray] = []
        segment_names: list[str] = []
        for segment_index, tether_point in zip(segment_indices, tether_points):
            link_name = link_names[segment_index]
            try:
                transform = self._tf_buffer.lookup_transform(
                    _qualify_frame(self.robot_namespace, link_name),
                    self.robot_tether_source_frame,
                    rclpy.time.Time(),
                )
                point_stamped = tf2_geometry_msgs.do_transform_point(
                    PointStamped(
                        header=Header(frame_id=self.robot_tether_source_frame),
                        point=Point(
                            x=float(tether_point[0]),
                            y=float(tether_point[1]),
                            z=float(tether_point[2]),
                        ),
                    ),
                    transform,
                ).point
                target_points.append(
                    np.array(
                        [point_stamped.x, point_stamped.y, point_stamped.z],
                        dtype=float,
                    )
                )
                segment_names.append(link_name)
            except Exception as exc:  # noqa: BLE001
                self.get_logger().warning(
                    f"Failed to transform robot tether point into {link_name}: {exc}",
                    throttle_duration_sec=2.0,
                )
                return [], []

        return target_points, segment_names

    def _publish_robot_tether_points(self) -> None:
        if not self.publish_robot_tether_points or self._robot_tether_pub is None:
            return
        with self._robot_cfg_lock:
            link_names = list(self._link_names)
            end_effector_frame = self._end_effector_frame

        if not link_names or not end_effector_frame:
            self.get_logger().warning(
                "Robot link_names/end_effector_frame not yet configured (waiting for "
                f"{self.robot_description_topic} or explicit parameters).",
                throttle_duration_sec=5.0,
            )
            return

        target_points, segment_names = self._sample_tether_points_along_robot(
            link_names
        )
        if not target_points:
            return

        eef_tether_points = _compute_eef_tether_points(
            self.eef_offset_vector,
            self.eef_frame_y_vector,
            self.eef_tether_point_lever_distance,
        )
        target_points.extend(eef_tether_points)
        segment_names.extend([end_effector_frame] * len(eef_tether_points))

        if self.eef_only_mode:
            target_points = target_points[-3:]
            segment_names = segment_names[-3:]

        ma = _build_robot_tether_marker_array(
            self.get_clock().now().to_msg(),
            target_points,
            segment_names,
            robot_namespace=self.robot_namespace,
            side=self.robot_side,
        )
        self._robot_tether_pub.publish(ma)

    def _get_current_eef_position(self) -> np.ndarray | None:
        """Lookup current EEF anchor position (with `eef_offset_vector`) in trajectory frame."""
        tf_buffer = getattr(self, "_tf_buffer", None)
        with self._robot_cfg_lock:
            end_effector_frame = self._end_effector_frame

        if tf_buffer is None or not end_effector_frame:
            self.get_logger().warning(
                "Pure-pursuit EEF TF unavailable (waiting for TF buffer / end_effector_frame); "
                "falling back to time-based lookahead.",
                throttle_duration_sec=5.0,
            )
            return None

        eef_frame = _qualify_frame(self.robot_namespace, end_effector_frame)
        target_frames: list[str] = [self.arm_tether_vis_frame]
        if (
            self.robot_tether_source_frame
            and self.robot_tether_source_frame != self.arm_tether_vis_frame
        ):
            target_frames.append(self.robot_tether_source_frame)

        offset = self.eef_offset_vector
        last_exc: Exception | None = None
        for target_frame in target_frames:
            try:
                transform = tf_buffer.lookup_transform(
                    target_frame,
                    eef_frame,
                    rclpy.time.Time(),
                )
                pt = tf2_geometry_msgs.do_transform_point(
                    PointStamped(
                        header=Header(frame_id=eef_frame),
                        point=Point(
                            x=float(offset[0]),
                            y=float(offset[1]),
                            z=float(offset[2]),
                        ),
                    ),
                    transform,
                ).point
                pos = np.array([pt.x, pt.y, pt.z], dtype=np.float64)
                if np.isfinite(pos).all():
                    return pos
            except Exception as exc:  # noqa: BLE001
                last_exc = exc

        self.get_logger().warning(
            f"Failed to lookup EEF TF {eef_frame} in {target_frames}: {last_exc}; "
            "falling back to time-based lookahead.",
            throttle_duration_sec=5.0,
        )
        return None

    # ------------------------------------------------------------------
    # Self-Contained Inference Loop
    # ------------------------------------------------------------------
    def _select_target_timestamp(self, ts0_ns: int, ts1_ns: int) -> int:
        return _select_reference_timestamp(self.timestamp_match_mode, ts0_ns, ts1_ns)

    @torch.no_grad()
    def _run_model_forward(
        self, images: torch.Tensor, proprio: torch.Tensor
    ) -> tuple[np.ndarray, np.ndarray | None]:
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
        if self.predict_gripper:
            pred_pose_f32 = pred_f32[..., :-1]
            pred_gripper_f32 = pred_f32[..., -1].clamp(
                self.cfg.gripper_clip_min, self.cfg.gripper_clip_max
            )
            gripper_cmd: np.ndarray | None = (
                pred_gripper_f32[0].detach().cpu().numpy()
            )  # (pred_horizon,) meters
        else:
            pred_pose_f32 = pred_f32
            gripper_cmd = None

        b, t_p, d = pred_pose_f32.shape
        if self.vae_decoder is not None:
            cart = self.vae_decoder(pred_pose_f32.reshape(b * t_p, d)).reshape(
                b, t_p, self.num_points, self.point_dim
            )
        else:
            cart = pred_pose_f32.reshape(b, t_p, self.num_points, self.point_dim)
        return cart[0].detach().cpu().numpy(), gripper_cmd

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

    def _publish_gripper_trajectory(self, gripper_traj: np.ndarray) -> None:
        if self._gripper_traj_pub is None or self._gripper_output_layout is None:
            return
        if self.output_msg_type == "float64":
            msg = Float64MultiArray()
            msg.layout = self._gripper_output_layout
            msg.data = gripper_traj.astype(np.float64, copy=False).reshape(-1).tolist()
        else:
            msg = Float32MultiArray()
            msg.layout = self._gripper_output_layout
            msg.data = gripper_traj.astype(np.float32, copy=False).reshape(-1).tolist()
        self._gripper_traj_pub.publish(msg)

    def teleop_gate_callback(
        self, request: Trigger.Request, response: Trigger.Response
    ) -> Trigger.Response:
        del request
        with self._teleop_gate_lock:
            self.teleop_gate = not self.teleop_gate
            is_open = self.teleop_gate
            new_state = "opened" if is_open else "closed"
        if not is_open:
            queue = getattr(self, "_arm_tether_queue", None)
            if queue is not None:
                queue.reset_anti_stall()
        self.get_logger().info(f"Teleop gate {new_state}.")
        response.success = True
        response.message = f"Teleop gate {new_state}"
        return response

    def _publish_next_arm_tether_step(self) -> None:
        publish_gripper = bool(getattr(self, "predict_gripper", False)) and bool(
            getattr(self, "publish_gripper_command", False)
        )
        if not (
            self.publish_arm_tether_points
            or self.publish_arm_tether_vis
            or publish_gripper
        ):
            return
        with self._teleop_gate_lock:
            teleop_open = self.teleop_gate
        tracking_mode = getattr(self, "arm_tether_tracking_mode", "chunk")
        if tracking_mode == "pure_pursuit":
            current_eef = self._get_current_eef_position()
            step = self._arm_tether_queue.pop_next_step_with_gripper(
                current_eef_pos=current_eef,
                now_sec=time.monotonic(),
                anti_stall_active=teleop_open,
            )
        elif tracking_mode == "lookahead":
            step = self._arm_tether_queue.pop_next_step_with_gripper(
                now_sec=time.monotonic(),
                anti_stall_active=teleop_open,
            )
        else:
            step = self._arm_tether_queue.pop_next_step_with_gripper(
                anti_stall_active=teleop_open
            )
        if step is None:
            return
        step_xyz, step_gripper = step
        if (
            teleop_open
            and self.publish_arm_tether_points
            and self._arm_tether_pub is not None
        ):
            msg = _build_arm_tether_points_msg(
                step_xyz, eef_only_mode=self.eef_only_mode
            )
            self._arm_tether_pub.publish(msg)
        gripper_cmd_pub = getattr(self, "_gripper_cmd_pub", None)
        if (
            teleop_open
            and publish_gripper
            and gripper_cmd_pub is not None
            and step_gripper is not None
        ):
            gripper_cmd_pub.publish(_build_gripper_command_msg(step_gripper))
        if self.publish_arm_tether_vis and self._arm_tether_vis_pub is not None:
            vis_msg = _build_arm_tether_vis_marker_array(
                self.get_clock().now().to_msg(),
                step_xyz,
                frame_id=self.arm_tether_vis_frame,
                side=self.robot_side,
                eef_only_mode=self.eef_only_mode,
            )
            self._arm_tether_vis_pub.publish(vis_msg)

    def _inference_loop(self) -> None:
        period_sec = (1.0 / self.inference_hz) if self.inference_hz > 0.0 else 0.0
        last_wait_log = 0.0
        last_stat_log = time.perf_counter()
        last_stale_warn = 0.0
        iters_since_log = 0
        infer_ms_accum = 0.0
        match_ms_accum = 0.0
        cam_skew_ms_accum = 0.0
        hist_span_ms_accum = 0.0

        while not self._stop_event.is_set() and rclpy.ok():
            loop_t0 = time.perf_counter()

            # 1. Sample timestamp-synchronized observation window across all FIFOs
            window = _sample_synchronized_window(
                self._cam0_fifo,
                self._cam1_fifo,
                self._joint_fifo,
                self._gripper_fifo,
                obs_horizon=self.cfg.obs_horizon,
                obs_step_ms=self.obs_step_ms,
                timestamp_match_mode=self.timestamp_match_mode,
                include_gripper_proprio=self.include_gripper_proprio,
                default_gripper_distance=self.default_gripper_distance,
            )
            if window is None:
                now = time.perf_counter()
                if now - last_wait_log >= 2.0:
                    last_wait_log = now
                    grip_status = (
                        f", gripper_fifo={len(self._gripper_fifo)}/{self._gripper_fifo.maxlen}"
                        if self._gripper_fifo is not None
                        else ""
                    )
                    self.get_logger().info(
                        f"Waiting for inputs: "
                        f"cam0_fifo={len(self._cam0_fifo)}/{self._cam0_fifo.maxlen}, "
                        f"cam1_fifo={len(self._cam1_fifo)}/{self._cam1_fifo.maxlen}, "
                        f"joint_fifo={len(self._joint_fifo)}/{self._joint_fifo.maxlen}{grip_status}"
                    )
                self._stop_event.wait(0.02)
                continue

            match_diff_ms = window.max_joint_diff_ms
            cam_skew_ms = window.max_cam_skew_ms
            fifo_len = window.joint_fifo_len

            if (
                self.max_joint_time_diff_ms > 0
                and match_diff_ms > self.max_joint_time_diff_ms
            ):
                now = time.perf_counter()
                if now - last_stale_warn >= 2.0:
                    last_stale_warn = now
                    self.get_logger().warning(
                        f"Timestamp match gap {match_diff_ms:.1f} ms exceeds threshold "
                        f"{self.max_joint_time_diff_ms:.1f} ms (cam skew={cam_skew_ms:.1f} ms, "
                        f"hist_span={window.hist_span_ms:.1f} ms, fifo={fifo_len})"
                    )

            try:
                # 2. Decode (with LRU reuse cache), resize, and serialize synced window (oldest -> newest)
                img_seq = [
                    torch.stack(
                        [
                            self._decoded_cam_cache.get_or_decode(
                                0, c0_frame, self.cfg.img_size
                            ),
                            self._decoded_cam_cache.get_or_decode(
                                1, c1_frame, self.cfg.img_size
                            ),
                        ],
                        dim=0,
                    )
                    for c0_frame, c1_frame in zip(
                        window.cam0_frames, window.cam1_frames
                    )
                ]
                prop_seq = [torch.from_numpy(p) for p in window.proprios]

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

                # 3. Run model inference (+ optional VAE decode -> Cartesian trajectory & gripper)
                infer_t0 = time.perf_counter()
                traj_xyz, gripper_traj = self._run_model_forward(
                    images_in, proprio_in
                )  # (pred_horizon, 12, 3), optional (pred_horizon,)
                if self.device.type == "cuda":
                    torch.cuda.synchronize(self.device)
                infer_ms = (time.perf_counter() - infer_t0) * 1000.0

                # 4. Publish Cartesian + gripper trajectories and queue for step-by-step publishing
                if self._stop_event.is_set() or not rclpy.ok():
                    break
                self._publish_trajectory(traj_xyz)
                if gripper_traj is not None:
                    self._publish_gripper_trajectory(gripper_traj)
                if (
                    self.publish_arm_tether_points
                    or self.publish_arm_tether_vis
                    or (self.predict_gripper and self.publish_gripper_command)
                ):
                    self._arm_tether_queue.update_trajectory(traj_xyz, gripper_traj)
                    if self.arm_tether_publish_hz <= 0.0:
                        self._publish_next_arm_tether_step()
                if (
                    self.publish_robot_tether_points
                    and self.robot_tether_publish_hz <= 0.0
                ):
                    self._publish_robot_tether_points()

                # Track periodic telemetry
                iters_since_log += 1
                infer_ms_accum += infer_ms
                match_ms_accum += match_diff_ms
                cam_skew_ms_accum += cam_skew_ms
                hist_span_ms_accum += window.hist_span_ms

                now = time.perf_counter()
                if (
                    self.log_interval_sec > 0
                    and (now - last_stat_log) >= self.log_interval_sec
                ):
                    elapsed = now - last_stat_log
                    hz = iters_since_log / max(elapsed, 1e-6)
                    k_star, target_idx, used_eef_tf = (
                        self._arm_tether_queue.get_tracking_status()
                    )
                    is_stalled, boost_steps, eef_speed_mps = (
                        self._arm_tether_queue.get_anti_stall_status()
                    )
                    self.get_logger().info(
                        f"Inference: {hz:.1f} Hz | avg_infer={infer_ms_accum / iters_since_log:.1f} ms | "
                        f"avg_joint_dt={match_ms_accum / iters_since_log:.2f} ms | "
                        f"avg_cam_skew={cam_skew_ms_accum / iters_since_log:.2f} ms | "
                        f"avg_hist_span={hist_span_ms_accum / iters_since_log:.1f} ms | "
                        f"cam_fifo={window.cam0_fifo_len}/{window.cam1_fifo_len} | "
                        f"fifo={fifo_len}/{self._joint_fifo.maxlen} | "
                        f"track={self.arm_tether_tracking_mode} k*={k_star} idx={target_idx} "
                        f"eef_tf={'ok' if used_eef_tf else 'fallback'} "
                        f"stall={'YES' if is_stalled else 'no'} boost=+{boost_steps:.1f} "
                        f"v_eef={eef_speed_mps * 100.0:.1f}cm/s"
                    )
                    last_stat_log = now
                    iters_since_log = 0
                    infer_ms_accum = 0.0
                    match_ms_accum = 0.0
                    cam_skew_ms_accum = 0.0
                    hist_span_ms_accum = 0.0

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
    parser.add_argument(
        "--gripper-state-topic",
        type=str,
        default=DEFAULT_GRIPPER_STATE_TOPIC,
        help="Robot gripper distance Float64 topic used when include_gripper_proprio is True.",
    )
    parser.add_argument("--output-topic", type=str, default=DEFAULT_OUTPUT_TOPIC)
    parser.add_argument(
        "--gripper-trajectory-topic",
        type=str,
        default=DEFAULT_GRIPPER_TRAJECTORY_TOPIC,
        help="Published predicted gripper trajectory MultiArray topic when predict_gripper is True.",
    )
    parser.add_argument(
        "--disable-gripper-command",
        action="store_true",
        help="Disable step-by-step Float64 gripper command publishing to gripper_command_topic.",
    )
    parser.add_argument(
        "--gripper-command-topic",
        type=str,
        default=DEFAULT_GRIPPER_COMMAND_TOPIC,
        help="Topic for step-by-step Float64 gripper distance commands (m), gated by teleop_toggle.",
    )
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
    parser.add_argument(
        "--cam-fifo-size",
        type=int,
        default=DEFAULT_CAM_FIFO_SIZE,
        help="Bounded FIFO size per camera stream for timestamp-indexed historical lookup.",
    )
    parser.add_argument(
        "--obs-step-ms",
        type=float,
        default=DEFAULT_OBS_STEP_MS,
        help="Target spacing in milliseconds between observation history frames (50.0 ms = 20 Hz training rate).",
    )
    parser.add_argument("--joint-fifo-size", type=int, default=500)
    parser.add_argument("--gripper-fifo-size", type=int, default=500)
    parser.add_argument(
        "--default-gripper-distance",
        type=float,
        default=-1.0,
        help="Fallback gripper distance (m) if gripper_state_topic has no messages yet (<0 waits for live topic).",
    )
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
        choices=["cam0", "cam1", "midpoint", "latest"],
        default=DEFAULT_TIMESTAMP_MATCH_MODE,
        help="Reference camera/timestamp source for indexing all sensor FIFOs (default: cam0).",
    )
    parser.add_argument("--max-joint-time-diff-ms", type=float, default=100.0)
    parser.add_argument(
        "--qos-reliability", choices=["best_effort", "reliable"], default="best_effort"
    )
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--no-bf16", action="store_true")
    parser.add_argument(
        "--no-compile-model",
        action="store_true",
        help="Disable torch.compile JIT optimization on CUDA (enabled by default).",
    )
    parser.add_argument("--num-points", type=int, default=12)
    parser.add_argument("--log-interval-sec", type=float, default=5.0)
    # Robot tether point publishing options (matching phantom_ops_retarget_node)
    parser.add_argument(
        "--disable-robot-tether-points",
        action="store_true",
        help="Disable publishing robot tether points MarkerArray.",
    )
    parser.add_argument(
        "--robot-namespace",
        type=str,
        default=DEFAULT_ROBOT_NAMESPACE,
        help="TF namespace for robot links (e.g. robot2).",
    )
    parser.add_argument(
        "--robot-side",
        choices=["left", "right"],
        default=DEFAULT_ROBOT_SIDE,
        help="Arm side used for marker namespace/color and Sciurus URDF defaults.",
    )
    parser.add_argument(
        "--robot-tether-points-topic",
        type=str,
        default="",
        help="Topic for robot tether points MarkerArray (default: <robot_namespace>/tether_points).",
    )
    parser.add_argument(
        "--robot-description-topic",
        type=str,
        default="",
        help="URDF String topic used when link_names/end_effector_frame are not set.",
    )
    parser.add_argument(
        "--robot-tether-source-frame",
        type=str,
        default=DEFAULT_ROBOT_TETHER_SOURCE_FRAME,
        help="Reference TF frame for sampling robot link poses (default: world).",
    )
    parser.add_argument(
        "--link-names",
        type=str,
        default="",
        help="Comma- or whitespace-separated robot link names (auto-detected from URDF if omitted).",
    )
    parser.add_argument(
        "--end-effector-frame",
        type=str,
        default="",
        help="Robot end-effector link frame (auto-detected from URDF if omitted).",
    )
    parser.add_argument(
        "--n-robot-tether-points",
        type=int,
        default=DEFAULT_N_ROBOT_TETHER_POINTS,
        help="Number of tether points sampled along the robot arm chain (before adding 2 EEF points).",
    )
    parser.add_argument(
        "--eef-tether-point-lever-distance",
        type=float,
        default=DEFAULT_EEF_LEVER_DISTANCE,
        help="Lever distance for the two end-effector tether points (m).",
    )
    parser.add_argument(
        "--eef-offset-vector",
        type=str,
        default=",".join(str(x) for x in DEFAULT_EEF_OFFSET_VECTOR),
        help="3D offset vector (x,y,z) in end_effector_frame for EEF tether points.",
    )
    parser.add_argument(
        "--eef-frame-y-vector",
        type=str,
        default=",".join(str(x) for x in DEFAULT_EEF_FRAME_Y_VECTOR),
        help="3D lever direction vector (x,y,z) in end_effector_frame for EEF tether points.",
    )
    parser.add_argument(
        "--eef-only-mode",
        action="store_true",
        help="Publish only the last 3 robot tether points (matching phantom_ops_retarget_node).",
    )
    parser.add_argument(
        "--robot-tether-publish-hz",
        type=float,
        default=DEFAULT_ROBOT_TETHER_PUBLISH_HZ,
        help="Timer rate (Hz) for publishing robot tether points (<=0 publishes per inference step).",
    )
    # Step-by-step arm tether target publishing options (matching phantom_ops_retarget_node)
    parser.add_argument(
        "--disable-arm-tether-points",
        action="store_true",
        help="Disable publishing single-step target tether points to arm_tether_points_topic.",
    )
    parser.add_argument(
        "--arm-tether-points-topic",
        type=str,
        default=DEFAULT_ARM_TETHER_POINTS_TOPIC,
        help="Topic for single-step Float64MultiArray target tether points (default: /vmc2/arm/tether_points).",
    )
    parser.add_argument(
        "--arm-tether-publish-hz",
        type=float,
        default=DEFAULT_ARM_TETHER_PUBLISH_HZ,
        help="Timer rate (Hz) for publishing trajectory elements one at a time (<=0 publishes one step per inference).",
    )
    parser.add_argument(
        "--arm-tether-action-horizon",
        type=int,
        default=DEFAULT_ARM_TETHER_ACTION_HORIZON,
        help="Steps to publish from each predicted trajectory in chunk mode before switching to the newest trajectory (0 = full pred_horizon).",
    )
    parser.add_argument(
        "--arm-tether-tracking-mode",
        choices=["pure_pursuit", "lookahead", "chunk"],
        default=DEFAULT_ARM_TETHER_TRACKING_MODE,
        help="Target selection mode: pure_pursuit (EEF progress + lookahead), lookahead (time progress + lookahead), or chunk (legacy sequential stepping).",
    )
    parser.add_argument(
        "--arm-tether-lookahead-steps",
        type=int,
        default=DEFAULT_ARM_TETHER_LOOKAHEAD_STEPS,
        help="Constant lead index added to k* in lookahead/pure_pursuit modes (e.g. 8 = 0.40s at 20 Hz).",
    )
    parser.add_argument(
        "--arm-tether-ema-alpha",
        type=float,
        default=DEFAULT_ARM_TETHER_EMA_ALPHA,
        help="EMA blending factor in (0, 1] for smoothing published targets across replans (1.0 disables smoothing).",
    )
    parser.add_argument(
        "--arm-tether-pursuit-window",
        type=int,
        default=DEFAULT_ARM_TETHER_PURSUIT_WINDOW,
        help="Forward search window (steps) from previous k* in pure_pursuit mode to avoid jumping onto backtracking U-turns (0 = full remaining chunk).",
    )
    parser.add_argument(
        "--arm-tether-max-speed-mps",
        type=float,
        default=DEFAULT_ARM_TETHER_MAX_SPEED_MPS,
        help="Optional per-point target slew-rate cap in m/s (0.0 disables clamping).",
    )
    parser.add_argument(
        "--arm-tether-chunk-hz",
        type=float,
        default=DEFAULT_ARM_TETHER_CHUNK_HZ,
        help="Nominal trajectory step frequency (Hz) used for time-based progress fallback in lookahead/pure_pursuit modes.",
    )
    parser.add_argument(
        "--arm-tether-anti-stall-max-boost",
        type=int,
        default=DEFAULT_ARM_TETHER_ANTI_STALL_MAX_BOOST,
        help="Max extra lookahead steps added by Layer 1 anti-stall in pure_pursuit mode (0 disables anti-stall).",
    )
    parser.add_argument(
        "--arm-tether-anti-stall-vel-thresh-mps",
        type=float,
        default=DEFAULT_ARM_TETHER_ANTI_STALL_VEL_THRESH_MPS,
        help="EEF speed threshold (m/s) below which stall timer accumulates.",
    )
    parser.add_argument(
        "--arm-tether-anti-stall-move-thresh-mps",
        type=float,
        default=DEFAULT_ARM_TETHER_ANTI_STALL_MOVE_THRESH_MPS,
        help="EEF speed threshold (m/s) above which stall state clears (hysteresis).",
    )
    parser.add_argument(
        "--arm-tether-anti-stall-delay-sec",
        type=float,
        default=DEFAULT_ARM_TETHER_ANTI_STALL_DELAY_SEC,
        help="Continuous low-speed duration (s) before anti-stall boost engages.",
    )
    parser.add_argument(
        "--arm-tether-anti-stall-ramp-steps-per-sec",
        type=float,
        default=DEFAULT_ARM_TETHER_ANTI_STALL_RAMP_STEPS_PER_SEC,
        help="Rate (steps/s) at which extra lookahead ramps up while stalled.",
    )
    parser.add_argument(
        "--arm-tether-anti-stall-decay-steps-per-sec",
        type=float,
        default=DEFAULT_ARM_TETHER_ANTI_STALL_DECAY_STEPS_PER_SEC,
        help="Rate (steps/s) at which extra lookahead decays after breakaway.",
    )
    parser.add_argument(
        "--arm-tether-anti-stall-intent-min-m",
        type=float,
        default=DEFAULT_ARM_TETHER_ANTI_STALL_INTENT_MIN_M,
        help="Minimum upcoming horizontal trajectory travel (m) required to trigger anti-stall.",
    )
    parser.add_argument(
        "--arm-tether-anti-stall-vel-window-sec",
        type=float,
        default=DEFAULT_ARM_TETHER_ANTI_STALL_VEL_WINDOW_SEC,
        help="Sliding window (s) for net-displacement EEF speed estimation.",
    )
    parser.add_argument(
        "--disable-arm-tether-vis",
        action="store_true",
        help="Disable publishing MarkerArray visualization of single-step arm tether points.",
    )
    parser.add_argument(
        "--arm-tether-vis-topic",
        type=str,
        default=DEFAULT_ARM_TETHER_VIS_TOPIC,
        help="Topic for MarkerArray visualization of arm tether points (default: retarget_marker).",
    )
    parser.add_argument(
        "--arm-tether-vis-frame",
        type=str,
        default="",
        help="TF frame_id for arm tether visualization markers (default: <robot_namespace>/world).",
    )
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
        "gripper_state_topic": args.gripper_state_topic,
        "output_topic": args.output_topic,
        "gripper_trajectory_topic": args.gripper_trajectory_topic,
        "publish_gripper_command": not args.disable_gripper_command,
        "gripper_command_topic": args.gripper_command_topic,
        "output_msg_type": args.output_msg_type,
        "joint_names": [s.strip() for s in args.joint_names.split(",") if s.strip()],
        "proprio_mode": args.proprio_mode,
        "cam_fifo_size": args.cam_fifo_size,
        "obs_step_ms": args.obs_step_ms,
        "joint_fifo_size": args.joint_fifo_size,
        "gripper_fifo_size": args.gripper_fifo_size,
        "default_gripper_distance": args.default_gripper_distance,
        "inference_hz": args.inference_hz,
        "num_inference_steps": args.num_inference_steps,
        "ddim_eta": args.ddim_eta,
        "fixed_seed": args.fixed_seed,
        "timestamp_match_mode": args.timestamp_match_mode,
        "max_joint_time_diff_ms": args.max_joint_time_diff_ms,
        "qos_reliability": args.qos_reliability,
        "device": args.device,
        "use_bf16": not args.no_bf16,
        "compile_model": not args.no_compile_model,
        "num_points": args.num_points,
        "log_interval_sec": args.log_interval_sec,
        "publish_robot_tether_points": not args.disable_robot_tether_points,
        "robot_namespace": args.robot_namespace,
        "robot_side": args.robot_side,
        "robot_tether_points_topic": args.robot_tether_points_topic,
        "robot_description_topic": args.robot_description_topic,
        "robot_tether_source_frame": args.robot_tether_source_frame,
        "link_names": _parse_string_list(args.link_names),
        "end_effector_frame": args.end_effector_frame,
        "n_robot_tether_points": args.n_robot_tether_points,
        "eef_tether_point_lever_distance": args.eef_tether_point_lever_distance,
        "eef_offset_vector": _parse_float_vec3(args.eef_offset_vector),
        "eef_frame_y_vector": _parse_float_vec3(args.eef_frame_y_vector),
        "eef_only_mode": args.eef_only_mode,
        "robot_tether_publish_hz": args.robot_tether_publish_hz,
        "publish_arm_tether_points": not args.disable_arm_tether_points,
        "arm_tether_points_topic": args.arm_tether_points_topic,
        "arm_tether_publish_hz": args.arm_tether_publish_hz,
        "arm_tether_action_horizon": args.arm_tether_action_horizon,
        "arm_tether_tracking_mode": args.arm_tether_tracking_mode,
        "arm_tether_lookahead_steps": args.arm_tether_lookahead_steps,
        "arm_tether_ema_alpha": args.arm_tether_ema_alpha,
        "arm_tether_pursuit_window": args.arm_tether_pursuit_window,
        "arm_tether_max_speed_mps": args.arm_tether_max_speed_mps,
        "arm_tether_chunk_hz": args.arm_tether_chunk_hz,
        "arm_tether_anti_stall_max_boost": args.arm_tether_anti_stall_max_boost,
        "arm_tether_anti_stall_vel_thresh_mps": args.arm_tether_anti_stall_vel_thresh_mps,
        "arm_tether_anti_stall_move_thresh_mps": args.arm_tether_anti_stall_move_thresh_mps,
        "arm_tether_anti_stall_delay_sec": args.arm_tether_anti_stall_delay_sec,
        "arm_tether_anti_stall_ramp_steps_per_sec": args.arm_tether_anti_stall_ramp_steps_per_sec,
        "arm_tether_anti_stall_decay_steps_per_sec": args.arm_tether_anti_stall_decay_steps_per_sec,
        "arm_tether_anti_stall_intent_min_m": args.arm_tether_anti_stall_intent_min_m,
        "arm_tether_anti_stall_vel_window_sec": args.arm_tether_anti_stall_vel_window_sec,
        "publish_arm_tether_vis": not args.disable_arm_tether_vis,
        "arm_tether_vis_topic": args.arm_tether_vis_topic,
        "arm_tether_vis_frame": args.arm_tether_vis_frame,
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

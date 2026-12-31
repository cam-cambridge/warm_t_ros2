"""Runtime safety layer for the direct-torque Tether Potential Field ROS 2 node.

Owns all deployment safety boundaries (ADR 0002 & ADR 0003):
- Per-point Euclidean force norm clamping (`max_force`, `eef_force_scale`).
- Per-joint torque magnitude clamping, slew-rate limiting, and NaN/Inf sanitization.
- Monotonic staleness-to-zero watchdog for joint states (> 50 ms) and cameras (> 250 ms).
- Thread-safe atomic `SceneContextSlot` handoff between slow vision and fast torque loops.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass

import numpy as np
import torch


def clamp_tether_forces(
    forces: torch.Tensor,
    max_force: float,
    eef_force_scale: float = 1.8,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Clamp per-point Euclidean force norms without distorting direction.

    Points `0..9` are capped at `max_force` (N); EEF lever points `10..11` are capped
    at `max_force * eef_force_scale` (N). Non-finite values are zeroed defensively.
    """
    if max_force < 0.0:
        raise ValueError(f"max_force must be >= 0, got {max_force}")
    if eef_force_scale < 0.0:
        raise ValueError(f"eef_force_scale must be >= 0, got {eef_force_scale}")

    # If any component of a tether point's force vector is non-finite, zero that entire vector.
    finite_mask = torch.isfinite(forces).all(dim=-1, keepdim=True)
    clean = torch.where(finite_mask, forces, torch.zeros_like(forces))
    n_pts = clean.shape[-2]
    caps = torch.full((n_pts,), float(max_force), device=clean.device, dtype=clean.dtype)
    if n_pts > 10:
        caps[10:] = float(max_force) * float(eef_force_scale)
    caps = caps.view((1,) * (clean.ndim - 2) + (n_pts, 1))
    norms = torch.linalg.norm(clean, dim=-1, keepdim=True).clamp_min(eps)
    scale = torch.clamp(caps / norms, max=1.0)
    return clean * scale


@dataclass(frozen=True)
class WatchdogStatus:
    ok: bool
    reason: str
    joint_age_ms: float
    cam_age_ms: float
    cam0_age_ms: float
    cam1_age_ms: float
    context_age_ms: float = float("inf")


def check_watchdog(
    now_monotonic_ns: int,
    *,
    joint_recv_ns: int | None,
    has_context: bool,
    cam0_recv_ns: int | None,
    cam1_recv_ns: int | None,
    context_recv_ns: int | None = None,
    max_joint_age_ms: float = 50.0,
    max_cam_age_ms: float = 250.0,
    max_context_age_ms: float = 500.0,
) -> WatchdogStatus:
    """Evaluate strict staleness-to-zero watchdog against monotonic receive timestamps.

    Live camera receive timestamps (`cam0_recv_ns`, `cam1_recv_ns`) detect dead/stalled
    cameras, while `context_recv_ns` independently detects a slow/hung vision thread.
    """

    def _age_ms(ts_ns: int | None) -> float:
        if ts_ns is None or ts_ns <= 0:
            return float("inf")
        return max(0.0, (now_monotonic_ns - ts_ns) / 1_000_000.0)

    joint_age = _age_ms(joint_recv_ns)
    cam0_age = _age_ms(cam0_recv_ns)
    cam1_age = _age_ms(cam1_recv_ns)
    cam_age = max(cam0_age, cam1_age)
    ctx_age = _age_ms(context_recv_ns) if context_recv_ns is not None else cam_age

    if joint_recv_ns is None:
        return WatchdogStatus(False, "no_joint_state", joint_age, cam_age, cam0_age, cam1_age, ctx_age)
    if joint_age > max_joint_age_ms:
        return WatchdogStatus(
            False,
            f"stale_joint_state({joint_age:.1f}ms>{max_joint_age_ms:.1f}ms)",
            joint_age,
            cam_age,
            cam0_age,
            cam1_age,
            ctx_age,
        )
    if not has_context:
        return WatchdogStatus(False, "no_scene_context", joint_age, cam_age, cam0_age, cam1_age, ctx_age)
    if cam0_recv_ns is None or cam1_recv_ns is None:
        return WatchdogStatus(False, "missing_camera_frame", joint_age, cam_age, cam0_age, cam1_age, ctx_age)
    if cam0_age > max_cam_age_ms:
        return WatchdogStatus(
            False,
            f"stale_cam0({cam0_age:.1f}ms>{max_cam_age_ms:.1f}ms)",
            joint_age,
            cam_age,
            cam0_age,
            cam1_age,
            ctx_age,
        )
    if cam1_age > max_cam_age_ms:
        return WatchdogStatus(
            False,
            f"stale_cam1({cam1_age:.1f}ms>{max_cam_age_ms:.1f}ms)",
            joint_age,
            cam_age,
            cam0_age,
            cam1_age,
            ctx_age,
        )
    if context_recv_ns is not None and ctx_age > max_context_age_ms:
        return WatchdogStatus(
            False,
            f"stale_context({ctx_age:.1f}ms>{max_context_age_ms:.1f}ms)",
            joint_age,
            cam_age,
            cam0_age,
            cam1_age,
            ctx_age,
        )
    return WatchdogStatus(True, "ok", joint_age, cam_age, cam0_age, cam1_age, ctx_age)


class TorqueSafetyFilter:
    """Enforces NaN/Inf sanitization, per-joint magnitude cap, and slew-rate limit."""

    def __init__(
        self,
        num_joints: int = 7,
        max_joint_torque_nm: float = 25.0,
        max_torque_rate_nm_per_s: float = 100.0,
    ) -> None:
        if num_joints < 1:
            raise ValueError(f"num_joints must be >= 1, got {num_joints}")
        if max_joint_torque_nm < 0.0:
            raise ValueError(f"max_joint_torque_nm must be >= 0, got {max_joint_torque_nm}")
        if max_torque_rate_nm_per_s < 0.0:
            raise ValueError(
                f"max_torque_rate_nm_per_s must be >= 0, got {max_torque_rate_nm_per_s}"
            )
        self.num_joints = int(num_joints)
        self.max_joint_torque_nm = float(max_joint_torque_nm)
        self.max_torque_rate_nm_per_s = float(max_torque_rate_nm_per_s)
        self._prev_tau = np.zeros(self.num_joints, dtype=np.float64)
        self._last_time_s: float | None = None

    def reset(self) -> np.ndarray:
        """Immediately zero internal torque history (used on gate close or watchdog trip)."""
        self._prev_tau.fill(0.0)
        self._last_time_s = None
        return np.zeros(self.num_joints, dtype=np.float64)

    def filter(self, raw_tau: np.ndarray, now_s: float) -> np.ndarray:
        """Sanitize, magnitude-clamp, and slew-rate-limit a joint torque command vector."""
        tau = np.asarray(raw_tau, dtype=np.float64).reshape(self.num_joints)
        if not np.all(np.isfinite(tau)):
            return self.reset()

        tau = np.clip(tau, -self.max_joint_torque_nm, self.max_joint_torque_nm)
        if self._last_time_s is not None and self.max_torque_rate_nm_per_s > 0.0:
            dt = max(1e-4, now_s - self._last_time_s)
            max_delta = self.max_torque_rate_nm_per_s * dt
            delta = np.clip(tau - self._prev_tau, -max_delta, max_delta)
            tau = self._prev_tau + delta
        elif self._last_time_s is None and self.max_torque_rate_nm_per_s > 0.0:
            # First active command ramps up from zero at most one nominal 5 ms step
            max_delta = self.max_torque_rate_nm_per_s * 0.005
            tau = np.clip(tau, -max_delta, max_delta)

        self._prev_tau = tau.copy()
        self._last_time_s = float(now_s)
        return tau.copy()


@dataclass(frozen=True)
class SceneContextSnapshot:
    context: torch.Tensor  # shape (1, obs_cond_dim), float32, on target device
    cam0_recv_ns: int
    cam1_recv_ns: int
    cam0_stamp_ns: int
    cam1_stamp_ns: int
    seq: int
    update_ns: int = 0


class SceneContextSlot:
    """Thread-safe atomic slot handing off camera-rate SceneContext to the fast torque loop."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._snapshot: SceneContextSnapshot | None = None

    def set(self, snapshot: SceneContextSnapshot) -> None:
        with self._lock:
            self._snapshot = snapshot

    def get(self) -> SceneContextSnapshot | None:
        with self._lock:
            return self._snapshot

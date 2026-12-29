"""Pure-PyTorch differentiable FR3 + Robotiq 2F-140 kinematics and VMC physics.

Implements exact batched forward kinematics for the 12 FR3 Robot Tether Points
(10 arc-length arm points + 2 EEF lever points), analytic positional Jacobians,
radial TanhSpring forces, soft joint-limit barriers, and VMC joint torques with
zero external physics dependencies (no MuJoCo, Pinocchio, or SciPy).

All positions and offsets match `phantom_ops_ros2/src/example_pubsub/resource/urdfs/fr3_robotiq.urdf`
and `phantom_ops_retarget_node.py` / `policy_inference_node.py`.
"""

from __future__ import annotations

import math
from typing import Sequence

import torch

# Exact FR3 revolute joint origins (xyz in meters, rpy in radians) relative to parent link frame.
# All 7 joints rotate about their local +z axis (0, 0, 1).
FR3_JOINT_ORIGINS_XYZ: tuple[tuple[float, float, float], ...] = (
    (0.0, 0.0, 0.333),      # fr3_joint1: link0 -> link1
    (0.0, 0.0, 0.0),        # fr3_joint2: link1 -> link2
    (0.0, -0.316, 0.0),     # fr3_joint3: link2 -> link3
    (0.0825, 0.0, 0.0),     # fr3_joint4: link3 -> link4
    (-0.0825, 0.384, 0.0),  # fr3_joint5: link4 -> link5
    (0.0, 0.0, 0.0),        # fr3_joint6: link5 -> link6
    (0.088, 0.0, 0.0),      # fr3_joint7: link6 -> link7
)

FR3_JOINT_ORIGINS_RPY: tuple[tuple[float, float, float], ...] = (
    (0.0, 0.0, 0.0),             # fr3_joint1
    (-math.pi / 2.0, 0.0, 0.0),  # fr3_joint2
    (math.pi / 2.0, 0.0, 0.0),   # fr3_joint3
    (math.pi / 2.0, 0.0, 0.0),   # fr3_joint4
    (-math.pi / 2.0, 0.0, 0.0),  # fr3_joint5
    (math.pi / 2.0, 0.0, 0.0),   # fr3_joint6
    (math.pi / 2.0, 0.0, 0.0),   # fr3_joint7
)

# Fixed joints downstream of fr3_link7
FR3_LINK8_XYZ: tuple[float, float, float] = (0.0, 0.0, 0.107)
FR3_LINK8_RPY: tuple[float, float, float] = (0.0, 0.0, 0.0)

FR3_TO_ROBOTIQ_XYZ: tuple[float, float, float] = (0.0, 0.0, 0.017)
FR3_TO_ROBOTIQ_RPY: tuple[float, float, float] = (0.0, 0.0, -math.pi / 2.0)

# Link names corresponding to the 10 frames returned by forward_kinematics_frames:
# indices 0..8 = fr3_link0..fr3_link8, index 9 = robotiq_140_robotiq_arg2f_base_link
FRAME_NAMES: tuple[str, ...] = (
    "fr3_link0",
    "fr3_link1",
    "fr3_link2",
    "fr3_link3",
    "fr3_link4",
    "fr3_link5",
    "fr3_link6",
    "fr3_link7",
    "fr3_link8",
    "robotiq_140_robotiq_arg2f_base_link",
)

# Number of upstream revolute joints affecting each frame index (0..9)
FRAME_NUM_UPSTREAM_JOINTS: tuple[int, ...] = (0, 1, 2, 3, 4, 5, 6, 7, 7, 7)

# Joint limits from fr3_robotiq.urdf and soft barrier parameters from ros2_real_robot_multithread.jl
FR3_JOINT_LOWER: tuple[float, ...] = (-2.7437, -1.7837, -2.9007, -3.0421, -2.8065, 0.5445, -3.0159)
FR3_JOINT_UPPER: tuple[float, ...] = (2.7437, 1.7837, 2.9007, -0.1518, 2.8065, 4.5169, 3.0159)
FR3_SOFT_LIMIT_OFFSET: tuple[float, ...] = (0.4, 0.2, 0.4, 0.2, 0.4, 0.2, 0.4)
FR3_SOFT_LIMIT_STIFFNESS: tuple[float, ...] = (150.0, 150.0, 150.0, 250.0, 30.0, 50.0, 30.0)

# EEF tether lever defaults (Variant 3 / fr3_robotiq.urdf)
EEF_LEVER_DISTANCE: float = 0.3
EEF_OFFSET_VECTOR: tuple[float, float, float] = (0.0, 0.0, 0.1)
EEF_FRAME_Y_VECTOR: tuple[float, float, float] = (-1.0, 0.0, 0.0)

# Verified recorded LeRobot VMC gains (file-000.parquet)
DEFAULT_F_MAX: float = 3.0
DEFAULT_EEF_FORCE_SCALE: float = 1.8
DEFAULT_STIFFNESS: float = 500.0
DEFAULT_DAMPING: float = 5.0

NUM_JOINTS: int = 7
NUM_TETHER_POINTS: int = 12


def _rpy_to_matrix_float(rpy: Sequence[float]) -> tuple[tuple[float, float, float], ...]:
    """Convert URDF fixed-axis XYZ roll-pitch-yaw (Rz @ Ry @ Rx) to a 3x3 rotation tuple."""
    r, p, y = rpy
    cr, sr = math.cos(r), math.sin(r)
    cp, sp = math.cos(p), math.sin(p)
    cy, sy = math.cos(y), math.sin(y)
    return (
        (cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr),
        (sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr),
        (-sp, cp * sr, cp * cr),
    )


def _compute_tether_attachments(
    n_arm_points: int = 10,
    eef_lever_distance: float = EEF_LEVER_DISTANCE,
    eef_offset_vector: tuple[float, float, float] = EEF_OFFSET_VECTOR,
    eef_frame_y_vector: tuple[float, float, float] = EEF_FRAME_Y_VECTOR,
) -> tuple[tuple[int, ...], tuple[tuple[float, float, float], ...]]:
    """Analytically compute the 12 constant link-local Robot Tether Point offsets.

    Matches `_sample_tether_points_along_chain` + `_compute_eef_tether_points` in
    `policy_inference_node.py` and `phantom_ops_retarget_node.py`.
    """
    # Segment i connects origin(fr3_link_i) -> origin(fr3_link_{i+1}) in fr3_link_i's local frame.
    segments: list[tuple[float, float, float]] = list(FR3_JOINT_ORIGINS_XYZ) + [FR3_LINK8_XYZ]
    seg_lengths = [math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]) for v in segments]
    cum_lengths = [0.0]
    for sl in seg_lengths:
        cum_lengths.append(cum_lengths[-1] + sl)
    total_len = cum_lengths[-1]

    frame_indices: list[int] = []
    local_offsets: list[tuple[float, float, float]] = []

    for k in range(n_arm_points):
        target_d = ((k + 1) / n_arm_points) * total_len
        # Find the first segment whose cumulative end >= target_d (with non-zero length)
        seg_idx = len(segments) - 1
        for i, sl in enumerate(seg_lengths):
            if sl <= 0.0:
                continue
            if target_d <= cum_lengths[i + 1] + 1e-12:
                seg_idx = i
                break
        frac = (target_d - cum_lengths[seg_idx]) / seg_lengths[seg_idx]
        vx, vy, vz = segments[seg_idx]
        frame_indices.append(seg_idx)
        local_offsets.append((vx * frac, vy * frac, vz * frac))

    # Points 10 & 11: EEF lever points on robotiq_140_robotiq_arg2f_base_link (frame index 9)
    ox, oy, oz = eef_offset_vector
    yx, yy, yz = eef_frame_y_vector
    y_norm = math.sqrt(yx * yx + yy * yy + yz * yz)
    ux, uy, uz = yx / y_norm, yy / y_norm, yz / y_norm
    for sign in (1.0, -1.0):
        frame_indices.append(9)
        local_offsets.append(
            (
                ox + sign * eef_lever_distance * ux,
                oy + sign * eef_lever_distance * uy,
                oz + sign * eef_lever_distance * uz,
            )
        )

    return tuple(frame_indices), tuple(local_offsets)


TETHER_FRAME_INDICES: tuple[int, ...]
TETHER_LOCAL_OFFSETS: tuple[tuple[float, float, float], ...]
TETHER_FRAME_INDICES, TETHER_LOCAL_OFFSETS = _compute_tether_attachments()

# Precomputed Python tuples for fast tensor materialization on arbitrary device/dtype
_FIXED_ROT_TUPLES = tuple(_rpy_to_matrix_float(rpy) for rpy in FR3_JOINT_ORIGINS_RPY)
_LINK8_ROT_TUPLE = _rpy_to_matrix_float(FR3_LINK8_RPY)
_ROBOTIQ_ROT_TUPLE = _rpy_to_matrix_float(FR3_TO_ROBOTIQ_RPY)

# Upstream mask (12, 7): True if joint j affects tether point i
_UPSTREAM_MASK_TUPLES: tuple[tuple[float, ...], ...] = tuple(
    tuple(1.0 if j < FRAME_NUM_UPSTREAM_JOINTS[fi] else 0.0 for j in range(NUM_JOINTS))
    for fi in TETHER_FRAME_INDICES
)

# Simple per-(device, dtype) cache for small constant kinematic tensors (no grad, tiny memory)
_CONST_CACHE: dict[tuple[torch.device, torch.dtype], dict[str, torch.Tensor]] = {}


def _get_consts(device: torch.device, dtype: torch.dtype) -> dict[str, torch.Tensor]:
    key = (device, dtype)
    cached = _CONST_CACHE.get(key)
    if cached is not None:
        return cached
    consts = {
        "joint_xyz": torch.tensor(FR3_JOINT_ORIGINS_XYZ, device=device, dtype=dtype),
        "joint_rot": torch.tensor(_FIXED_ROT_TUPLES, device=device, dtype=dtype),
        "link8_xyz": torch.tensor(FR3_LINK8_XYZ, device=device, dtype=dtype),
        "link8_rot": torch.tensor(_LINK8_ROT_TUPLE, device=device, dtype=dtype),
        "robotiq_xyz": torch.tensor(FR3_TO_ROBOTIQ_XYZ, device=device, dtype=dtype),
        "robotiq_rot": torch.tensor(_ROBOTIQ_ROT_TUPLE, device=device, dtype=dtype),
        "tether_frame_idx": torch.tensor(TETHER_FRAME_INDICES, device=device, dtype=torch.long),
        "tether_local_pos": torch.tensor(TETHER_LOCAL_OFFSETS, device=device, dtype=dtype),
        "upstream_mask": torch.tensor(_UPSTREAM_MASK_TUPLES, device=device, dtype=dtype),
        "q_lower": torch.tensor(FR3_JOINT_LOWER, device=device, dtype=dtype),
        "q_upper": torch.tensor(FR3_JOINT_UPPER, device=device, dtype=dtype),
        "soft_offset": torch.tensor(FR3_SOFT_LIMIT_OFFSET, device=device, dtype=dtype),
        "soft_stiffness": torch.tensor(FR3_SOFT_LIMIT_STIFFNESS, device=device, dtype=dtype),
    }
    _CONST_CACHE[key] = consts
    return consts


def _rotz(theta: torch.Tensor) -> torch.Tensor:
    """Build batched z-axis rotation matrices of shape (*, 3, 3)."""
    c = torch.cos(theta)
    s = torch.sin(theta)
    zero = torch.zeros_like(theta)
    one = torch.ones_like(theta)
    row0 = torch.stack([c, -s, zero], dim=-1)
    row1 = torch.stack([s, c, zero], dim=-1)
    row2 = torch.stack([zero, zero, one], dim=-1)
    return torch.stack([row0, row1, row2], dim=-2)


def forward_kinematics_frames(
    q: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute FR3 + Robotiq link frames in robot base frame (`fr3_link0`).

    Args:
        q: Joint angles tensor of shape `(*, 7)` (radians).

    Returns:
        link_pos: `(*, 10, 3)` origins of `FRAME_NAMES`.
        link_rot: `(*, 10, 3, 3)` rotation matrices of `FRAME_NAMES`.
        joint_pos: `(*, 7, 3)` origins of `fr3_joint1..7`.
        joint_axis: `(*, 7, 3)` unit rotation axes (+z) of `fr3_joint1..7` in base frame.
    """
    if q.shape[-1] != NUM_JOINTS:
        raise ValueError(f"Expected q last dim to be {NUM_JOINTS}, got {q.shape[-1]}")
    batch_shape = q.shape[:-1]
    q_flat = q.reshape(-1, NUM_JOINTS)
    b = q_flat.shape[0]
    consts = _get_consts(q.device, q.dtype)

    joint_xyz = consts["joint_xyz"]
    joint_rot = consts["joint_rot"]

    # Base frame (fr3_link0)
    pos = torch.zeros(b, 3, device=q.device, dtype=q.dtype)
    rot = torch.eye(3, device=q.device, dtype=q.dtype).unsqueeze(0).expand(b, 3, 3)

    link_pos_list: list[torch.Tensor] = [pos]
    link_rot_list: list[torch.Tensor] = [rot]
    joint_pos_list: list[torch.Tensor] = []
    joint_axis_list: list[torch.Tensor] = []

    for j in range(NUM_JOINTS):
        # Fixed origin transform from parent link to joint frame
        pos = pos + torch.einsum("bij,j->bi", rot, joint_xyz[j])
        rot_origin = torch.matmul(rot, joint_rot[j])
        joint_pos_list.append(pos)
        joint_axis_list.append(rot_origin[:, :, 2])  # local +z axis in base frame
        # Revolute motion around local +z
        rot = torch.matmul(rot_origin, _rotz(q_flat[:, j]))
        link_pos_list.append(pos)
        link_rot_list.append(rot)

    # Fixed fr3_joint8: link7 -> link8
    pos_l8 = pos + torch.einsum("bij,j->bi", rot, consts["link8_xyz"])
    rot_l8 = torch.matmul(rot, consts["link8_rot"])
    link_pos_list.append(pos_l8)
    link_rot_list.append(rot_l8)

    # Fixed fr3_to_gripper_joint: link8 -> robotiq_140_robotiq_arg2f_base_link
    pos_eef = pos_l8 + torch.einsum("bij,j->bi", rot_l8, consts["robotiq_xyz"])
    rot_eef = torch.matmul(rot_l8, consts["robotiq_rot"])
    link_pos_list.append(pos_eef)
    link_rot_list.append(rot_eef)

    link_pos = torch.stack(link_pos_list, dim=1).reshape(*batch_shape, 10, 3)
    link_rot = torch.stack(link_rot_list, dim=1).reshape(*batch_shape, 10, 3, 3)
    joint_pos = torch.stack(joint_pos_list, dim=1).reshape(*batch_shape, NUM_JOINTS, 3)
    joint_axis = torch.stack(joint_axis_list, dim=1).reshape(*batch_shape, NUM_JOINTS, 3)
    return link_pos, link_rot, joint_pos, joint_axis


def forward_tether_points_and_jacobians(q: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute all 12 Robot Tether Points and their analytic positional Jacobians in one FK pass.

    Args:
        q: Joint angles tensor of shape `(*, 7)` (radians).

    Returns:
        p_robot: `(*, 12, 3)` Robot Tether Point positions in FR3 base frame (meters).
        J: `(*, 12, 3, 7)` positional Jacobians such that `v_i = J_i @ dq`.
    """
    batch_shape = q.shape[:-1]
    q_flat = q.reshape(-1, NUM_JOINTS)
    consts = _get_consts(q.device, q.dtype)

    link_pos, link_rot, joint_pos, joint_axis = forward_kinematics_frames(q_flat)
    frame_idx = consts["tether_frame_idx"]
    local_pos = consts["tether_local_pos"]  # (12, 3)

    t_pos = link_pos[:, frame_idx, :]  # (B, 12, 3)
    t_rot = link_rot[:, frame_idx, :, :]  # (B, 12, 3, 3)
    p_robot = t_pos + torch.einsum("bnij,nj->bni", t_rot, local_pos)

    # Analytic Jacobian: J[b, n, :, j] = mask[n, j] * (z_j x (p_n - o_j))
    r_vec = p_robot.unsqueeze(2) - joint_pos.unsqueeze(1)  # (B, 12, 7, 3)
    z_vec = joint_axis.unsqueeze(1).expand_as(r_vec)  # (B, 12, 7, 3)
    cross = torch.cross(z_vec, r_vec, dim=-1)  # (B, 12, 7, 3)
    mask = consts["upstream_mask"].view(1, NUM_TETHER_POINTS, NUM_JOINTS, 1)
    jac = (cross * mask).permute(0, 1, 3, 2).contiguous()  # (B, 12, 3, 7)

    return (
        p_robot.reshape(*batch_shape, NUM_TETHER_POINTS, 3),
        jac.reshape(*batch_shape, NUM_TETHER_POINTS, 3, NUM_JOINTS),
    )


def forward_tether_points(q: torch.Tensor) -> torch.Tensor:
    """Compute all 12 Robot Tether Point positions `(*, 12, 3)` in FR3 base frame (meters)."""
    batch_shape = q.shape[:-1]
    q_flat = q.reshape(-1, NUM_JOINTS)
    consts = _get_consts(q.device, q.dtype)

    link_pos, link_rot, _, _ = forward_kinematics_frames(q_flat)
    frame_idx = consts["tether_frame_idx"]
    local_pos = consts["tether_local_pos"]
    t_pos = link_pos[:, frame_idx, :]
    t_rot = link_rot[:, frame_idx, :, :]
    p_robot = t_pos + torch.einsum("bnij,nj->bni", t_rot, local_pos)
    return p_robot.reshape(*batch_shape, NUM_TETHER_POINTS, 3)


def tether_jacobians(q: torch.Tensor) -> torch.Tensor:
    """Compute analytic positional Jacobians `(*, 12, 3, 7)` for all 12 Robot Tether Points."""
    _, jac = forward_tether_points_and_jacobians(q)
    return jac


def radial_tanh_spring_forces(
    p_robot: torch.Tensor,
    p_human: torch.Tensor,
    *,
    f_max: float = DEFAULT_F_MAX,
    eef_scale: float = DEFAULT_EEF_FORCE_SCALE,
    stiffness: float = DEFAULT_STIFFNESS,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Compute exact VMRobotControl.jl radial `TanhSpring` forces on Robot Tether Points.

    With `e_i = p_human_i - p_robot_i` and `r_i = ||e_i||_2`:
        f_i = f_max_i * tanh(stiffness * r_i / f_max_i) * (e_i / r_i)
    where `f_max_i = f_max` for arm points `0..9` and `f_max * eef_scale` for EEF points `10..11`.
    """
    if p_robot.shape != p_human.shape:
        raise ValueError(f"Shape mismatch: p_robot={tuple(p_robot.shape)} vs p_human={tuple(p_human.shape)}")
    n_pts = p_robot.shape[-2]
    f_max_vec = torch.full((n_pts,), float(f_max), device=p_robot.device, dtype=p_robot.dtype)
    if n_pts > 10:
        f_max_vec[10:] = float(f_max) * float(eef_scale)
    view_shape = (1,) * (p_robot.ndim - 2) + (n_pts, 1)
    f_max_t = f_max_vec.view(view_shape)

    err = p_human - p_robot
    r_sq = (err * err).sum(dim=-1, keepdim=True)
    r = torch.sqrt(r_sq.clamp_min(eps * eps))
    # Smoothly approach linear stiffness as r -> 0 without 0/0 division or NaN gradients
    scale = torch.where(
        r_sq > (eps * eps),
        f_max_t * torch.tanh(float(stiffness) * r / f_max_t) / r,
        torch.full_like(r, float(stiffness)),
    )
    return scale * err


def joint_limit_torques(q: torch.Tensor) -> torch.Tensor:
    """Compute soft linear joint-limit barrier torques `(*, 7)` (Nm)."""
    consts = _get_consts(q.device, q.dtype)
    lower = consts["q_lower"] + consts["soft_offset"]
    upper = consts["q_upper"] - consts["soft_offset"]
    k_lim = consts["soft_stiffness"]
    tau_low = torch.clamp(lower - q, min=0.0) * k_lim
    tau_high = torch.clamp(upper - q, max=0.0) * k_lim
    return tau_low + tau_high


def vmc_torques(
    q: torch.Tensor,
    dq: torch.Tensor,
    tether_forces: torch.Tensor,
    *,
    damping: float = DEFAULT_DAMPING,
    include_joint_limits: bool = True,
    J: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute total VMC joint torques `(*, 7)` (Nm) from tether forces, damping, and joint limits."""
    if J is None:
        J = tether_jacobians(q)
    v_tether = torch.einsum("...nij,...j->...ni", J, dq)
    f_total = tether_forces - float(damping) * v_tether
    tau = torch.einsum("...nij,...ni->...j", J, f_total)
    if include_joint_limits:
        tau = tau + joint_limit_torques(q)
    return tau


def clamp_joint_positions(q: torch.Tensor, margin: float = 0.0) -> torch.Tensor:
    """Clamp joint positions `(*, 7)` to FR3 URDF limits (optionally shrunk by `margin` rad)."""
    consts = _get_consts(q.device, q.dtype)
    lower = consts["q_lower"] + float(margin)
    upper = consts["q_upper"] - float(margin)
    return torch.maximum(torch.minimum(q, upper), lower)

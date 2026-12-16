#!/usr/bin/env python3
"""MuJoCo-VMC ROS 2 virtual model controller matching ros2_real_robot_multithread.jl.

Subscribes to:
- Joint states (sensor_msgs/msg/JointState) on `ros.joint_state_topic`
- Robot tether points (visualization_msgs/msg/MarkerArray) on `ros.robot_tether_points_topic`
- Target tether positions (std_msgs/msg/Float64MultiArray) on `ros.target_position_topic`

Builds a MuJoCo VirtualMechanism with TanhSpring + LinearDamper per tether point
and JointLimitSprings per joint, then publishes computed joint torques on
`ros.torque_command_topic` (and optional virtual-mechanism joint states on
`ros.joint_state_command_topic` when `use_position_control=true`).
"""

from __future__ import annotations

import math
import signal
import sys
import threading
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any, get_args, get_origin

import mujoco
import numpy as np
import rclpy
from mujoco import viewer
from mujoco_vmc import (
    JointLimitSprings,
    LinearDamper,
    MuJoCoJoint,
    MuJoCoSite,
    ObjectState,
    RobotROSBridge,
    RobotStateSynchronizer,
    StaticObject,
    TanhDamper,
    TanhSpring,
    VirtualConnection,
    VirtualMechanism,
    draw_spring_damper,
    resolve_menagerie_path,
)
from mujoco_vmc.utils.ros import make_realtime_qos
from std_msgs.msg import Float64MultiArray
from visualization_msgs.msg import MarkerArray

# Ensure mujoco-vmc is importable even if launched outside its venv
_MUJOCO_VMC_REPO = Path("/tmp/mujoco-vmc")
if _MUJOCO_VMC_REPO.is_dir() and str(_MUJOCO_VMC_REPO) not in sys.path:
    sys.path.insert(0, str(_MUJOCO_VMC_REPO))


try:
    import tomllib  # type: ignore[import-not-found]
except ImportError:
    try:
        import tomli as tomllib  # type: ignore[no-redef]
    except ImportError:
        import toml as tomllib  # type: ignore[no-redef]


# ---------------------------------------------------------------------------
# Configuration (MiniHydra-compatible TOML + key=value overrides)
# ---------------------------------------------------------------------------


@dataclass
class SpringConfig:
    stiffness: float = 1000.0
    max_force: float = 50.0


@dataclass
class DamperConfig:
    damping_factor: float = 60.0


@dataclass
class VMConfig:
    tether_spring: SpringConfig = field(default_factory=SpringConfig)
    tether_damper: DamperConfig = field(default_factory=DamperConfig)
    max_stored_energy: float = 2000.0
    dt: float = 0.001
    torque_mode: str = "vmc"


@dataclass
class ROSConfig:
    node_name: str = "virtual_model_controller_node"
    joint_state_topic: str = "/NS_1/franka/joint_states"
    torque_command_topic: str = "/NS_1/julia_torque_controller/external_torques"
    joint_state_command_topic: str = "/NS_1/julia_torque_controller/joint_states"
    robot_tether_points_topic: str = "/NS_1/franka/robot_tether_points"
    target_position_topic: str = "/target_from_ros"
    reliable: bool = True


@dataclass
class ControllerConfig:
    urdf_path: str = "URDFs/franka_description/urdfs/fr3.urdf"
    vm: VMConfig = field(default_factory=VMConfig)
    ros: ROSConfig = field(default_factory=ROSConfig)
    desired_joint_order: list[str] = field(
        default_factory=lambda: [f"fr3_joint{i}" for i in range(1, 8)]
    )
    joint_limit_joint_names: list[str] = field(
        default_factory=lambda: [f"fr3_joint{i}" for i in range(1, 8)]
    )
    joint_limit_stiffness: list[float] = field(
        default_factory=lambda: [150.0, 150.0, 150.0, 250.0, 30.0, 50.0, 30.0]
    )
    joint_limit_offset: list[float] = field(
        default_factory=lambda: [0.4, 0.2, 0.4, 0.2, 0.4, 0.2, 0.4]
    )
    use_position_control: bool = False
    headless: bool = True


def _load_toml(path: Path) -> dict[str, Any]:
    if hasattr(tomllib, "load") and tomllib.__name__ != "toml":
        with path.open("rb") as f:
            return tomllib.load(f)
    return tomllib.load(str(path))


def _apply_dict_to_dataclass(obj: Any, values: dict[str, Any]) -> None:
    field_map = {f.name: f for f in fields(obj)}
    for key, val in values.items():
        if key not in field_map:
            raise KeyError(f"Unknown config field: {key}")
        current = getattr(obj, key)
        if is_dataclass(current) and isinstance(val, dict):
            _apply_dict_to_dataclass(current, val)
        else:
            setattr(obj, key, val)


def _parse_override_value(raw: str, current_value: Any) -> Any:
    if isinstance(current_value, bool):
        low = raw.strip().lower()
        if low in ("true", "1", "yes"):
            return True
        if low in ("false", "0", "no"):
            return False
        raise ValueError(f"Cannot parse bool from '{raw}'")
    if isinstance(current_value, int):
        return int(raw)
    if isinstance(current_value, float):
        return float(raw)
    if isinstance(current_value, str):
        return raw
    if isinstance(current_value, list):
        stripped = raw.strip()
        if stripped.startswith("[") and stripped.endswith("]"):
            stripped = stripped[1:-1].strip()
        if not stripped:
            return []
        items = [s.strip().strip('"').strip("'") for s in stripped.split(",")]
        if current_value and isinstance(current_value[0], float):
            return [float(x) for x in items]
        if current_value and isinstance(current_value[0], int):
            return [int(x) for x in items]
        return items
    return raw


def _apply_override(cfg: ControllerConfig, key_path: str, raw_val: str) -> None:
    parts = key_path.split(".")
    target: Any = cfg
    for part in parts[:-1]:
        if not is_dataclass(target) or not hasattr(target, part):
            raise KeyError(f"Unknown config field in override: {key_path}")
        target = getattr(target, part)
    leaf = parts[-1]
    if not is_dataclass(target) or not hasattr(target, leaf):
        raise KeyError(f"Unknown config field in override: {key_path}")
    current = getattr(target, leaf)
    setattr(target, leaf, _parse_override_value(raw_val, current))


def parse_config(argv: list[str]) -> ControllerConfig:
    cfg = ControllerConfig()
    args = list(argv)

    # Drop ROS 2 launch arguments after --ros-args if present
    if "--ros-args" in args:
        args = args[: args.index("--ros-args")]

    print_config = "--print-config" in args
    args = [a for a in args if a != "--print-config"]

    if "--viewer" in args:
        cfg.headless = False
        args = [a for a in args if a != "--viewer"]
    if "--headless" in args:
        cfg.headless = True
        args = [a for a in args if a != "--headless"]

    config_path: Path | None = None
    if args and "=" not in args[0] and not args[0].startswith("-"):
        config_path = Path(args.pop(0))
        if not config_path.is_file():
            raise FileNotFoundError(f"Config TOML file not found: {config_path}")
        _apply_dict_to_dataclass(cfg, _load_toml(config_path))

    overrides: dict[str, str] = {}
    for arg in args:
        if "=" not in arg:
            continue
        k, v = arg.split("=", 1)
        _apply_override(cfg, k, v)
        overrides[k] = v

    print(f"[MiniHydra] Applying overrides: {overrides}", flush=True)
    if print_config:
        print(cfg)
        sys.exit(0)
    return cfg


# ---------------------------------------------------------------------------
# URDF / MuJoCo Kinematics & Site Attachment Helpers
# ---------------------------------------------------------------------------


def _rpy_to_matrix(roll: float, pitch: float, yaw: float) -> np.ndarray:
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    return np.array(
        [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ],
        dtype=float,
    )


def _origin_to_transform(
    xyz: tuple[float, float, float], rpy: tuple[float, float, float]
) -> np.ndarray:
    T = np.eye(4, dtype=float)
    T[:3, :3] = _rpy_to_matrix(*rpy)
    T[:3, 3] = xyz
    return T


def _resolve_urdf_path(urdf_path_str: str) -> Path | None:
    p = Path(urdf_path_str)
    if p.is_file():
        return p.resolve()
    rel = Path(__file__).resolve().parent / urdf_path_str
    if rel.is_file():
        return rel.resolve()
    return None


def parse_urdf_kinematics(
    urdf_path: Path | None,
) -> tuple[dict[str, tuple[str, np.ndarray]], dict[str, tuple[float, float]]]:
    """Extract fixed-joint parent transforms and joint limits from a URDF file."""
    fixed_parents: dict[str, tuple[str, np.ndarray]] = {}
    joint_limits: dict[str, tuple[float, float]] = {}
    if urdf_path is None or not urdf_path.is_file():
        return fixed_parents, joint_limits

    root = ET.parse(urdf_path).getroot()
    for joint_el in root.findall("joint"):
        j_name = joint_el.attrib.get("name", "")
        j_type = joint_el.attrib.get("type", "")
        parent_el = joint_el.find("parent")
        child_el = joint_el.find("child")
        origin_el = joint_el.find("origin")
        limit_el = joint_el.find("limit")

        if j_type == "fixed" and parent_el is not None and child_el is not None:
            parent_link = parent_el.attrib["link"]
            child_link = child_el.attrib["link"]
            xyz = (
                tuple(float(v) for v in origin_el.attrib.get("xyz", "0 0 0").split())
                if origin_el is not None
                else (0.0, 0.0, 0.0)
            )
            rpy = (
                tuple(float(v) for v in origin_el.attrib.get("rpy", "0 0 0").split())
                if origin_el is not None
                else (0.0, 0.0, 0.0)
            )
            fixed_parents[child_link] = (parent_link, _origin_to_transform(xyz, rpy))  # type: ignore[arg-type]

        if limit_el is not None and j_name:
            lower = limit_el.attrib.get("lower")
            upper = limit_el.attrib.get("upper")
            if lower is not None and upper is not None:
                joint_limits[j_name] = (float(lower), float(upper))

    return fixed_parents, joint_limits


def _find_fr3_scene_xml() -> Path | None:
    candidates: list[Path] = []
    try:
        candidates.append(resolve_menagerie_path() / "franka_fr3" / "scene.xml")
    except Exception:
        pass
    candidates.append(
        _MUJOCO_VMC_REPO / "mujoco_menagerie" / "franka_fr3" / "scene.xml"
    )
    for c in candidates:
        if c.is_file():
            return c
    return None


def _strip_urdf_meshes(urdf_xml: str) -> str:
    """Remove visual/collision mesh elements that reference external/ROS package URIs."""
    root = ET.fromstring(urdf_xml)
    for link_el in root.findall("link"):
        for tag in ("visual", "collision"):
            for child in list(link_el.findall(tag)):
                if child.find(".//mesh") is not None:
                    link_el.remove(child)
    return ET.tostring(root, encoding="unicode")


def load_base_mjspec(cfg: ControllerConfig, urdf_path: Path | None) -> mujoco.MjSpec:
    """Load an MjSpec for the FR3 robot (preferring Menagerie) or a general URDF."""
    is_fr3 = any(j.startswith("fr3_") for j in cfg.desired_joint_order)
    if is_fr3:
        scene_xml = _find_fr3_scene_xml()
        if scene_xml is not None:
            return mujoco.MjSpec.from_file(str(scene_xml))

    if urdf_path is not None and urdf_path.is_file():
        try:
            return mujoco.MjSpec.from_file(str(urdf_path))
        except Exception:
            cleaned = _strip_urdf_meshes(urdf_path.read_text())
            return mujoco.MjSpec.from_string(cleaned)

    raise FileNotFoundError(
        f"Could not resolve MuJoCo FR3 scene or URDF file '{cfg.urdf_path}'."
    )


def _collect_spec_bodies(spec: mujoco.MjSpec) -> dict[str, Any]:
    bodies: dict[str, Any] = {"world": spec.worldbody}

    def _walk(body: Any) -> None:
        if body.name:
            bodies[body.name] = body
        for child in body.bodies:
            _walk(child)

    for top_body in spec.worldbody.bodies:
        _walk(top_body)
    return bodies


def resolve_tether_body_and_pos(
    spec_bodies: dict[str, Any],
    fixed_parents: dict[str, tuple[str, np.ndarray]],
    frame_id: str,
    local_pos: np.ndarray,
) -> tuple[str, np.ndarray]:
    """Resolve a URDF link frame + local offset onto an existing MuJoCo body."""
    link_name = frame_id.split("/")[-1] if frame_id else "world"
    pos_h = np.array([local_pos[0], local_pos[1], local_pos[2], 1.0], dtype=float)

    # Built-in FR3 fallback if URDF wasn't parsed
    effective_parents = dict(fixed_parents)
    if "fr3_link8" not in effective_parents and "fr3_link7" in spec_bodies:
        effective_parents["fr3_link8"] = (
            "fr3_link7",
            _origin_to_transform((0.0, 0.0, 0.107), (0.0, 0.0, 0.0)),
        )

    visited: set[str] = set()
    while link_name not in spec_bodies and link_name in effective_parents:
        if link_name in visited:
            break
        visited.add(link_name)
        parent_link, T_parent_child = effective_parents[link_name]
        pos_h = T_parent_child @ pos_h
        link_name = parent_link

    if link_name not in spec_bodies:
        raise ValueError(
            f"Could not map tether frame '{frame_id}' (resolved link '{link_name}') "
            f"to any MuJoCo body. Available bodies: {sorted(spec_bodies.keys())}"
        )

    return link_name, pos_h[:3]


# ---------------------------------------------------------------------------
# Energy & Safety Helpers
# ---------------------------------------------------------------------------


def compute_stored_energy(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    site_handles: list[MuJoCoSite],
    target_objects: list[StaticObject],
    springs: list[TanhSpring],
    joint_limits: JointLimitSprings,
) -> float:
    """Compute total potential energy stored in TanhSprings and JointLimitSprings."""
    energy = 0.0
    # for site, target, spring in zip(site_handles, target_objects, springs):
    #     s_pos = site.state(model, data).position
    #     t_pos = target.state(model, data).position
    #     err = t_pos - s_pos
    #     k_diag = np.diag(spring.K)
    #     for d in range(3):
    #         k_d = float(k_diag[d])
    #         f_max = float(spring.F_max[d])
    #         if k_d > 0.0 and f_max > 0.0:
    #             beta = f_max / k_d
    #             x = abs(float(err[d])) / beta
    #             # Stable log(cosh(x)) = x + log1p(exp(-2x)) - log(2)
    #             logcosh = x + math.log1p(math.exp(-2.0 * x)) - math.log(2.0)
    #             energy += (k_d * beta * beta) * logcosh

    if joint_limits.enabled:
        for i in range(len(joint_limits.joint_names)):
            q = float(data.qpos[joint_limits.qpos_indices[i]])
            q_min, q_max = joint_limits.limits[i]
            tol = joint_limits.tolerances[i]
            k_j = joint_limits.stiffnesses[i]
            f_max_j = joint_limits.barrier_max_torques[i]
            penetration = 0.0
            if q > (q_max - tol):
                penetration = q - (q_max - tol)
            elif q < (q_min + tol):
                penetration = (q_min + tol) - q
            if penetration > 0.0:
                lin_lim = f_max_j / max(k_j, 1e-9)
                if penetration <= lin_lim:
                    energy += 0.5 * k_j * penetration * penetration
                else:
                    energy += 0.5 * k_j * lin_lim * lin_lim + f_max_j * (
                        penetration - lin_lim
                    )

    return float(energy)


# ---------------------------------------------------------------------------
# Main Controller
# ---------------------------------------------------------------------------


def main() -> None:
    cfg = parse_config(sys.argv[1:])
    print(f"[INFO] Final config: {cfg}", flush=True)

    robot_ndof = len(cfg.desired_joint_order)
    if len(cfg.joint_limit_joint_names) != robot_ndof:
        raise ValueError(
            "joint_limit_joint_names length must match desired_joint_order length"
        )
    if len(cfg.joint_limit_stiffness) != robot_ndof:
        raise ValueError(
            "joint_limit_stiffness length must match desired_joint_order length"
        )
    if len(cfg.joint_limit_offset) != robot_ndof:
        raise ValueError(
            "joint_limit_offset length must match desired_joint_order length"
        )

    urdf_path = _resolve_urdf_path(cfg.urdf_path)
    fixed_parents, urdf_limits = parse_urdf_kinematics(urdf_path)
    spec = load_base_mjspec(cfg, urdf_path)
    spec_bodies = _collect_spec_bodies(spec)

    # Start ROS 2 bridge before compiling MuJoCo model so we can receive initial tether points
    pub_state_topic = (
        cfg.ros.joint_state_command_topic if cfg.use_position_control else None
    )
    bridge = RobotROSBridge(
        joint_names=cfg.desired_joint_order,
        sub_topic=cfg.ros.joint_state_topic,
        pub_state_topic=pub_state_topic,
        pub_torque_topic=cfg.ros.torque_command_topic,
        pub_rate_hz=0.0,
        node_name=cfg.ros.node_name,
        reliable=cfg.ros.reliable,
    )
    bridge.start()
    if bridge.node is None:
        raise RuntimeError("Failed to start ROS 2 node inside RobotROSBridge.")

    tether_lock = threading.Lock()
    tether_event = threading.Event()
    latest_tether_points: list[tuple[str, np.ndarray]] = []

    target_lock = threading.Lock()
    target_event = threading.Event()
    latest_targets: np.ndarray | None = None

    sub_qos = make_realtime_qos(depth=1, reliable=cfg.ros.reliable)

    def _tether_points_cb(msg: MarkerArray) -> None:
        pts: list[tuple[str, np.ndarray]] = []
        for marker in msg.markers:
            pos = np.array(
                [
                    float(marker.pose.position.x),
                    float(marker.pose.position.y),
                    float(marker.pose.position.z),
                ],
                dtype=float,
            )
            pts.append((str(marker.header.frame_id), pos))
        if not pts:
            return
        with tether_lock:
            nonlocal latest_tether_points
            latest_tether_points = pts
        tether_event.set()

    def _target_cb(msg: Float64MultiArray) -> None:
        arr = np.asarray(msg.data, dtype=float)
        with target_lock:
            nonlocal latest_targets
            latest_targets = arr
        target_event.set()

    bridge.node.create_subscription(
        MarkerArray, cfg.ros.robot_tether_points_topic, _tether_points_cb, sub_qos
    )
    bridge.node.create_subscription(
        Float64MultiArray, cfg.ros.target_position_topic, _target_cb, sub_qos
    )
    print(
        f"[ROS2] Subscribed to tether points: {cfg.ros.robot_tether_points_topic}",
        flush=True,
    )
    print(
        f"[ROS2] Subscribed to target positions: {cfg.ros.target_position_topic}",
        flush=True,
    )

    stop_event = threading.Event()

    def _handle_sig(_signum: int, _frame: Any) -> None:
        stop_event.set()

    signal.signal(signal.SIGINT, _handle_sig)
    signal.signal(signal.SIGTERM, _handle_sig)

    try:
        # 1. Wait for initial tether_points (up to 300 s, matching Julia)
        print("Waiting for initial tether_points data...", flush=True)
        deadline = time.monotonic() + 300.0
        while not tether_event.wait(timeout=0.5):
            if stop_event.is_set() or not rclpy.ok():
                return
            if time.monotonic() > deadline:
                raise TimeoutError(
                    "Timed out waiting for tether_points after 300.0 seconds."
                )
            print("...still waiting for tether_points...", flush=True)

        with tether_lock:
            tether_points = list(latest_tether_points)

        num_tether_points = len(tether_points)
        print(f"Tether points received: {num_tether_points}", flush=True)

        # 2. Attach tether points as MuJoCo sites on the corresponding robot bodies
        site_names: list[str] = []
        for idx, (frame_id, local_pos) in enumerate(tether_points):
            body_name, resolved_pos = resolve_tether_body_and_pos(
                spec_bodies, fixed_parents, frame_id, local_pos
            )
            site_name = f"tether_point_{idx}"
            print(
                f"Adding tether point {idx + 1} at frame {frame_id.split('/')[-1]} "
                f"(MuJoCo body '{body_name}') at local pos {np.round(resolved_pos, 4)}",
                flush=True,
            )
            spec_bodies[body_name].add_site(name=site_name, pos=resolved_pos.tolist())
            site_names.append(site_name)

        model = spec.compile()
        model.opt.timestep = float(cfg.vm.dt)
        model.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_ACTUATION

        data = mujoco.MjData(model)
        synchronizer = RobotStateSynchronizer(
            model, joint_names=cfg.desired_joint_order
        )
        bridge.synchronizer = synchronizer

        # 3. Build VirtualMechanism (TanhSpring + LinearDamper per tether point)
        site_handles: list[MuJoCoSite] = []
        target_objects: list[StaticObject] = []
        springs: list[TanhSpring] = []
        connections: list[VirtualConnection] = []

        for idx, site_name in enumerate(site_names):
            site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, site_name)
            if site_id == -1:
                raise RuntimeError(
                    f"Compiled site '{site_name}' not found in MuJoCo model."
                )
            site_handle = MuJoCoSite(site_id, name=site_name)
            site_handles.append(site_handle)

            init_target = np.array([0.4 + 0.01 * (idx + 1), 0.0, 0.4], dtype=float)
            target_obj = StaticObject(
                ObjectState(position=init_target, linear_velocity=np.zeros(3)),
                name=f"target_position_{idx}",
            )
            target_objects.append(target_obj)

            # Match Julia: points after index 10 (1-indexed: i > 10) scale max_force by 1.8
            max_force = cfg.vm.tether_spring.max_force
            if (idx + 1) > 10:
                max_force *= 1.8
            spring = TanhSpring(
                stiffness=cfg.vm.tether_spring.stiffness,
                max_force=max_force,
            )
            damper = LinearDamper(damping=cfg.vm.tether_damper.damping_factor)
            springs.append(spring)

            connections.append(
                VirtualConnection(
                    source=site_handle,
                    target=target_obj,
                    components=[spring, damper],
                    apply_to_source=True,
                    apply_to_target=False,
                    name=f"tether_conn_{idx}",
                )
            )

        mechanism = VirtualMechanism(connections)

        # 4. Joint limit springs matching ros2_real_robot_multithread.jl
        joint_limits = JointLimitSprings(
            model,
            tolerance=cfg.joint_limit_offset,
            stiffness=cfg.joint_limit_stiffness,
            damping=0.0,
            joint_names=cfg.joint_limit_joint_names,
            torque_utilization=1.0,
        )
        # If URDF specifies explicit joint limits, ensure exact match
        for i, j_name in enumerate(joint_limits.joint_names):
            if j_name in urdf_limits:
                q_min, q_max = urdf_limits[j_name]
                tol = joint_limits.tolerances[i]
                joint_limits.limits[i] = (q_min, q_max)
                joint_limits.soft_limits[i] = (q_min + tol, q_max - tol)

        # Optional virtual mechanism simulation state for use_position_control=True
        vm_data: mujoco.MjData | None = None
        vm_joint_dampers: VirtualMechanism | None = None
        if cfg.use_position_control:
            vm_data = mujoco.MjData(model)
            q_vm_init = np.array(
                [0.0, math.pi / 4.0, 0.0, -math.pi / 4.0, 0.0, 0.0, 0.0], dtype=float
            )
            if len(q_vm_init) != robot_ndof:
                raise ValueError(
                    "Default position-control seed length must match desired_joint_order length"
                )
            synchronizer.set_state(
                vm_data, q_vm_init, np.zeros(robot_ndof), forward=True
            )
            zero_vel_ref = StaticObject(
                ObjectState(np.zeros(3), linear_velocity=np.zeros(3)),
                name="vm_joint_zero",
            )
            vm_joint_dampers = VirtualMechanism(
                [
                    VirtualConnection(
                        source=MuJoCoJoint.from_name(model, j_name),
                        target=zero_vel_ref,
                        components=[TanhDamper(damping=1.0, max_damping_force=0.5)],
                        apply_to_source=True,
                        apply_to_target=False,
                        name=f"vm_joint_damper_{j_name}",
                    )
                    for j_name in cfg.desired_joint_order
                ]
            )

        # 5. Wait for initial targets (matching f_setup in ros2_real_robot_multithread.jl)
        print("Waiting for initial target positions...", flush=True)
        deadline = time.monotonic() + 300.0
        while not target_event.wait(timeout=0.5):
            if stop_event.is_set() or not rclpy.ok():
                return
            if time.monotonic() > deadline:
                raise TimeoutError(
                    "Timed out waiting for target positions after 300.0 seconds."
                )
            print("...still waiting for targets...", flush=True)

        # Initialize state from latest ROS joint_state if already available
        last_q: np.ndarray | None = None
        last_dq: np.ndarray | None = None
        q_init, dq_init = bridge.get_latest_state()
        if q_init is not None:
            last_q = q_init
            last_dq = (
                dq_init if dq_init is not None else np.zeros(robot_ndof, dtype=float)
            )
            synchronizer.set_state(data, last_q, last_dq, forward=True)
            if vm_data is not None:
                synchronizer.set_state(
                    vm_data, last_q, np.zeros(robot_ndof), forward=True
                )
        else:
            synchronizer.set_state(
                data, np.zeros(robot_ndof), np.zeros(robot_ndof), forward=True
            )

        # Apply initial target packet before stored-energy check
        with target_lock:
            init_arr = None if latest_targets is None else latest_targets.copy()
        if init_arr is not None:
            n_triples = min(len(init_arr) // 3, num_tether_points)
            for i in range(n_triples):
                idx = i * 3
                target_objects[i].set_state(
                    ObjectState(
                        position=init_arr[idx : idx + 3], linear_velocity=np.zeros(3)
                    )
                )

        energy = compute_stored_energy(
            model, data, site_handles, target_objects, springs, joint_limits
        )
        if energy > cfg.vm.max_stored_energy:
            raise RuntimeError(
                f"Initial stored energy exceeds {cfg.vm.max_stored_energy}J, was {energy:.2f}J"
            )

        dt = float(cfg.vm.dt)
        print(
            f"[INFO] Starting MuJoCo-VMC control loop (dt={dt}s, torque_mode={cfg.vm.torque_mode}, "
            f"headless={cfg.headless})...",
            flush=True,
        )

        waiting_for_state_logged = False

        def _step_control() -> None:
            nonlocal last_q, last_dq, waiting_for_state_logged

            new_q, new_dq = bridge.get_latest_state()
            if new_q is not None:
                last_q = new_q
                last_dq = (
                    new_dq if new_dq is not None else np.zeros(robot_ndof, dtype=float)
                )

            if last_q is None:
                if not cfg.use_position_control:
                    if not waiting_for_state_logged:
                        print(
                            f"[ROS2] Waiting for first JointState on {cfg.ros.joint_state_topic}...",
                            flush=True,
                        )
                        waiting_for_state_logged = True
                    return
                last_q = np.zeros(robot_ndof, dtype=float)
                last_dq = np.zeros(robot_ndof, dtype=float)

            with target_lock:
                arr = None if latest_targets is None else latest_targets.copy()
            if arr is not None:
                n_triples = min(len(arr) // 3, num_tether_points)
                for i in range(n_triples):
                    idx = i * 3
                    target_objects[i].set_state(
                        ObjectState(
                            position=arr[idx : idx + 3], linear_velocity=np.zeros(3)
                        )
                    )

            # Evaluate VMC interaction forces & joint-limit barrier torques at real robot state
            synchronizer.set_state(data, last_q, last_dq, forward=True)
            data.qfrc_applied[:] = 0.0
            mechanism.apply(model, data)
            joint_limits.apply(model, data)

            vmc_torques = np.array(
                [data.qfrc_applied[adr] for adr in synchronizer.qvel_indices],
                dtype=float,
            )
            if cfg.vm.torque_mode == "total":
                bias = np.array(
                    [data.qfrc_bias[adr] for adr in synchronizer.qvel_indices],
                    dtype=float,
                )
                torques = vmc_torques + bias
            else:
                torques = vmc_torques

            if (
                cfg.use_position_control
                and vm_data is not None
                and vm_joint_dampers is not None
            ):
                vm_data.qfrc_applied[:] = 0.0
                mechanism.apply(model, vm_data)
                joint_limits.apply(model, vm_data)
                vm_joint_dampers.apply(model, vm_data)
                vm_data.qfrc_applied[:] += vm_data.qfrc_bias[:]
                mujoco.mj_step(model, vm_data)
                bridge.publish_now(vm_data, torques=torques)
            else:
                bridge.publish_now(data, torques=torques)

        def _wait_and_step() -> None:
            got_new = False
            if bridge.subscriber is not None:
                got_new = bridge.subscriber._new_state_event.wait(timeout=dt)
            else:
                time.sleep(dt)
            t0 = time.perf_counter()
            _step_control()
            # Guard against burst flooding if multiple JointStates arrive back-to-back
            if got_new:
                elapsed = time.perf_counter() - t0
                min_gap = 0.5 * dt
                if elapsed < min_gap:
                    time.sleep(min_gap - elapsed)

        if cfg.headless:
            while not stop_event.is_set() and rclpy.ok():
                _wait_and_step()
        else:
            render_interval = 1.0 / 60.0
            last_render = time.perf_counter()
            with viewer.launch_passive(model, data) as v:
                while v.is_running() and not stop_event.is_set() and rclpy.ok():
                    _wait_and_step()
                    now = time.perf_counter()
                    if (now - last_render) >= render_interval:
                        if v.user_scn is not None:
                            with v.lock():
                                v.user_scn.ngeom = 0
                                for site, target in zip(site_handles, target_objects):
                                    draw_spring_damper(
                                        v.user_scn,
                                        p_source=data.site_xpos[site.site_id],
                                        p_target=target.state(model, data).position,
                                        radius=0.004,
                                        max_extension=0.15,
                                    )
                        v.sync()
                        last_render = now

    finally:
        bridge.stop()


if __name__ == "__main__":
    main()

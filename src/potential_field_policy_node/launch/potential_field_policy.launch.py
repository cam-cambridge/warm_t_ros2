"""Launch file for the two-rate direct-torque Tether Potential Field policy node."""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def _parse_bool(raw: str) -> bool:
    return raw.strip().lower() in ("1", "true", "yes")


def _launch_setup(context, *args, **kwargs):
    def cfg(name: str) -> str:
        return LaunchConfiguration(name).perform(context)

    ns = cfg("robot_namespace").strip().strip("/")
    torque_topic = cfg("torque_command_topic").strip()
    if not torque_topic:
        torque_topic = (
            f"/{ns}/torque_subscriber_controller/external_torques"
            if ns
            else "/torque_subscriber_controller/external_torques"
        )
    if _parse_bool(cfg("use_diagnostic_torque")) and not torque_topic.endswith("_diag"):
        torque_topic = f"{torque_topic}_diag"

    return [
        Node(
            package="potential_field_policy_node",
            executable="potential_field_policy_node",
            name="potential_field_policy_node",
            output="screen",
            emulate_tty=True,
            parameters=[
                {
                    "policy_ckpt": cfg("policy_ckpt"),
                    "robot_namespace": ns,
                    "cam0_topic": cfg("cam0_topic"),
                    "cam1_topic": cfg("cam1_topic"),
                    "cam0_type": cfg("cam0_type"),
                    "cam1_type": cfg("cam1_type"),
                    "joint_state_topic": cfg("joint_state_topic"),
                    "gripper_state_topic": cfg("gripper_state_topic"),
                    "wrench_topic": cfg("wrench_topic"),
                    "ext_torque_topic": cfg("ext_torque_topic"),
                    "tether_forces_topic": cfg("tether_forces_topic"),
                    "force_vis_topic": cfg("force_vis_topic"),
                    "force_vis_frame": cfg("force_vis_frame"),
                    "torque_command_topic": torque_topic,
                    "gripper_command_topic": cfg("gripper_command_topic"),
                    "default_gripper_distance": float(cfg("default_gripper_distance")),
                    "qos_reliability": cfg("qos_reliability"),
                    "vision_hz": float(cfg("vision_hz")),
                    "max_control_hz": float(cfg("max_control_hz")),
                    "vis_hz": float(cfg("vis_hz")),
                    "gripper_publish_hz": float(cfg("gripper_publish_hz")),
                    "device": cfg("device"),
                    "use_bf16": _parse_bool(cfg("use_bf16")),
                    "compile_model": _parse_bool(cfg("compile_model")),
                    "log_interval_sec": float(cfg("log_interval_sec")),
                    "max_force": float(cfg("max_force")),
                    "eef_force_scale": float(cfg("eef_force_scale")),
                    "damping_factor": float(cfg("damping_factor")),
                    "include_joint_limits": _parse_bool(cfg("include_joint_limits")),
                    "max_joint_torque_nm": float(cfg("max_joint_torque_nm")),
                    "max_torque_rate_nm_per_s": float(cfg("max_torque_rate_nm_per_s")),
                    "max_joint_age_ms": float(cfg("max_joint_age_ms")),
                    "max_cam_age_ms": float(cfg("max_cam_age_ms")),
                    "max_context_age_ms": float(cfg("max_context_age_ms")),
                    "publish_zero_when_gated": _parse_bool(cfg("publish_zero_when_gated")),
                    "publish_force_vis": _parse_bool(cfg("publish_force_vis")),
                    "publish_gripper_command": _parse_bool(cfg("publish_gripper_command")),
                    "contact_lag_sec": float(cfg("contact_lag_sec")),
                    "arrow_scale_m_per_n": float(cfg("arrow_scale_m_per_n")),
                    "use_sim_time": _parse_bool(cfg("use_sim_time")),
                }
            ],
        )
    ]


def generate_launch_description() -> LaunchDescription:
    return LaunchDescription(
        [
            DeclareLaunchArgument(
                "policy_ckpt",
                default_value="",
                description="Path to PotentialFieldPolicy best_ema.pt checkpoint.",
            ),
            DeclareLaunchArgument(
                "robot_namespace",
                default_value="robot2",
                description="Robot namespace prefix for controller torque topic and TF frame.",
            ),
            DeclareLaunchArgument(
                "use_diagnostic_torque",
                default_value="false",
                description="If true, append _diag to torque_command_topic for dry-run verification.",
            ),
            DeclareLaunchArgument(
                "cam0_topic",
                default_value="/in_hand_camera/image_raw/compressed",
                description="In-hand camera (d405) RGB topic.",
            ),
            DeclareLaunchArgument(
                "cam1_topic",
                default_value="/third_person_camera/image_raw/compressed",
                description="Third-person camera (d415) RGB topic.",
            ),
            DeclareLaunchArgument("cam0_type", default_value="auto"),
            DeclareLaunchArgument("cam1_type", default_value="auto"),
            DeclareLaunchArgument(
                "joint_state_topic",
                default_value="/robot2/franka/joint_states",
            ),
            DeclareLaunchArgument(
                "gripper_state_topic",
                default_value="/gripper/current_distance",
            ),
            DeclareLaunchArgument(
                "wrench_topic",
                default_value="/robot2/franka/external_wrench_base",
            ),
            DeclareLaunchArgument(
                "ext_torque_topic",
                default_value="/robot2/franka/external_joint_torques",
            ),
            DeclareLaunchArgument(
                "tether_forces_topic",
                default_value="/vmc2/arm/tether_forces",
            ),
            DeclareLaunchArgument(
                "force_vis_topic",
                default_value="/vmc2/arm/tether_force_markers",
            ),
            DeclareLaunchArgument("force_vis_frame", default_value=""),
            DeclareLaunchArgument("torque_command_topic", default_value=""),
            DeclareLaunchArgument(
                "gripper_command_topic",
                default_value="/hand/finger_distance",
            ),
            DeclareLaunchArgument("default_gripper_distance", default_value="-1.0"),
            DeclareLaunchArgument("qos_reliability", default_value="best_effort"),
            DeclareLaunchArgument("vision_hz", default_value="25.0"),
            DeclareLaunchArgument("max_control_hz", default_value="1000.0"),
            DeclareLaunchArgument("vis_hz", default_value="20.0"),
            DeclareLaunchArgument("gripper_publish_hz", default_value="20.0"),
            DeclareLaunchArgument("device", default_value="auto"),
            DeclareLaunchArgument("use_bf16", default_value="true"),
            DeclareLaunchArgument("compile_model", default_value="true"),
            DeclareLaunchArgument("log_interval_sec", default_value="5.0"),
            DeclareLaunchArgument("max_force", default_value="2.0"),
            DeclareLaunchArgument("eef_force_scale", default_value="1.8"),
            DeclareLaunchArgument("damping_factor", default_value="13.0"),
            DeclareLaunchArgument("include_joint_limits", default_value="true"),
            DeclareLaunchArgument("max_joint_torque_nm", default_value="25.0"),
            DeclareLaunchArgument("max_torque_rate_nm_per_s", default_value="100.0"),
            DeclareLaunchArgument("max_joint_age_ms", default_value="50.0"),
            DeclareLaunchArgument("max_cam_age_ms", default_value="250.0"),
            DeclareLaunchArgument("max_context_age_ms", default_value="500.0"),
            DeclareLaunchArgument("publish_zero_when_gated", default_value="true"),
            DeclareLaunchArgument("publish_force_vis", default_value="true"),
            DeclareLaunchArgument("publish_gripper_command", default_value="true"),
            DeclareLaunchArgument("contact_lag_sec", default_value="-1.0"),
            DeclareLaunchArgument("arrow_scale_m_per_n", default_value="0.05"),
            DeclareLaunchArgument("use_sim_time", default_value="false"),
            OpaqueFunction(function=_launch_setup),
        ]
    )

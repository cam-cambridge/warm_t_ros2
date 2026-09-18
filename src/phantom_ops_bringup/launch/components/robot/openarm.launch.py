"""Launch the bimanual OpenArm hardware/control stack plus VMC retargeting wiring."""

from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

from phantom_ops_bringup.launch_utils import include_launch

# End effector / arm-base frames published by the OpenArm v2.0 default_bimanual preset.
_EEF_FRAME_LEFT = "openarm_left_ee_base_link"
_EEF_FRAME_RIGHT = "openarm_right_ee_base_link"


def _generate_launch_description_for_one_arm(
    arm_prefix: str, vmc_namespace: str, eef_frame_name: str, openarm_urdf_path: Path
):
    vmc_resource_dir = (
        Path(get_package_share_directory("virtual_model_controller")) / "resource"
    )
    vmc_script = vmc_resource_dir / "ros2_real_robot_multithread.jl"
    vmc_config = vmc_resource_dir / f"vmc_config_openarm_{arm_prefix}_irl.toml"

    # OpenArm's bringup exposes joint_trajectory_controller/forward_position_controller,
    # not an effort/torque command interface, so this torque topic currently has no
    # hardware-side consumer; the VMC wiring is scaffolded for future integration.
    torque_command_topic = (
        f"/openarm/julia_torque_controller/{arm_prefix}_external_torques"
    )
    arm_ns = f"{arm_prefix}_arm"
    arm_pose_topic = f"/retarget_points_{arm_prefix}"

    return [
        ExecuteProcess(
            cmd=[
                "julia",
                str(vmc_script),
                str(vmc_config),
                f"ros.node_name=vmc_ros2_node_{vmc_namespace}",
                "ros.joint_state_topic=/joint_states",
                f"ros.torque_command_topic={torque_command_topic}",
                f"ros.robot_tether_points_topic=/{vmc_namespace}/robot/tether_points",
                f"ros.target_position_topic=/{vmc_namespace}/arm/tether_points",
                f"urdf_path={openarm_urdf_path}",
            ],
            output="screen",
            emulate_tty=True,
        ),
        Node(
            package="example_pubsub",
            executable="dynamic_static_transform_publisher",
            name=f"world_to_{arm_prefix}_hand_base_link_transform_node",
            output="screen",
            parameters=[
                {
                    "robot_frame": "world",
                    "arm_frame": f"{arm_ns}/base_link",
                    "arm_pose_topic": arm_pose_topic,
                    "eef_frame_name": eef_frame_name,
                    "x": 0.0,
                    "y": 0.0,
                    "z": 0.0,
                    "roll": 0.0,
                    "pitch": 0.0,
                    "yaw": 0.0,
                }
            ],
        ),
    ]


def generate_launch_description():
    left_urdf_path = (
        Path(get_package_share_directory("example_pubsub"))
        / "resource/urdfs/openarm_left.urdf"
    )
    right_urdf_path = (
        Path(get_package_share_directory("example_pubsub"))
        / "resource/urdfs/openarm_right.urdf"
    )

    return LaunchDescription(
        [
            DeclareLaunchArgument(
                "arm_type",
                default_value="openarm_v2.0",
                description="OpenArm hardware revision (e.g. openarm_v1.0, openarm_v2.0).",
            ),
            DeclareLaunchArgument(
                "use_fake_hardware",
                default_value="true",
                description="Run the OpenArm stack against fake hardware instead of real CAN hardware.",
            ),
            DeclareLaunchArgument(
                "robot_controller",
                default_value="joint_trajectory_controller",
                description="Controller to spawn (forward_position_controller or joint_trajectory_controller).",
            ),
            DeclareLaunchArgument(
                "right_can_interface",
                default_value="can0",
                description="CAN interface for the right arm.",
            ),
            DeclareLaunchArgument(
                "left_can_interface",
                default_value="can1",
                description="CAN interface for the left arm.",
            ),
            # include_launch(
            #     "openarm_bringup",
            #     "launch/openarm.bimanual.launch.py",
            #     {
            #         "arm_type": LaunchConfiguration("arm_type"),
            #         "use_fake_hardware": LaunchConfiguration("use_fake_hardware"),
            #         "robot_controller": LaunchConfiguration("robot_controller"),
            #         "right_can_interface": LaunchConfiguration("right_can_interface"),
            #         "left_can_interface": LaunchConfiguration("left_can_interface"),
            #     },
            # ),
            # OpenArm's default_bimanual preset already roots its own URDF at "world"
            # (a single physical unit, unlike Franka's two independently-placed robots),
            # so no extra world placement transform is needed here.
        ]
        + _generate_launch_description_for_one_arm(
            "left", "vmc1", _EEF_FRAME_LEFT, left_urdf_path
        )
        + _generate_launch_description_for_one_arm(
            "right", "vmc2", _EEF_FRAME_RIGHT, right_urdf_path
        )
    )

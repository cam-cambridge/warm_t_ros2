"""Launch two namespaced Franka FR3 hardware stacks."""

import math
import os
import subprocess
import tempfile
from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess
from launch.substitutions import LaunchConfiguration, PythonExpression
from launch_ros.actions import Node
from sciurus17_description.robot_description_loader import RobotDescriptionLoader

from phantom_ops_bringup.launch_utils import include_launch


def generate_launch_description_for_one_side(
    namespace="robot1", robot_to_world_tf=[0, 0, 0, 0, 0, 0]
):
    vmc_resource_dir = (
        Path(get_package_share_directory("virtual_model_controller")) / "resource"
    )
    vmc_config = vmc_resource_dir / "vmc_config_franka_irl.toml"
    vmc_script = vmc_resource_dir / "ros2_real_robot_multithread.jl"
    urdf_path = os.path.join(
        get_package_share_directory("example_pubsub"),
        "resource/urdfs",
        "fr3_robotiq.urdf",
    )
    with open(urdf_path, "r") as f:
        urdf = f.read()

    torque_command_topic = f"/{namespace}/torque_subscriber_controller/external_torques"
    vmc_ns = f"vmc{namespace[-1]}"
    arm_side = "left" if namespace == "robot1" else "right"
    arm_ns = "left_arm" if namespace == "robot1" else "right_arm"
    arm_pose_topic = f"/retarget_points_{arm_side}"

    return [
        Node(
            package="tf2_ros",
            executable="static_transform_publisher",
            name=f"world_to_{namespace}_transform_node",
            output="screen",
            arguments=[str(x) for x in robot_to_world_tf]
            + ["world", f"{namespace}/world"],
        ),
        ExecuteProcess(
            cmd=[
                "julia",
                str(vmc_script),
                str(vmc_config),
                f"ros.node_name=vmc_ros2_node_{vmc_ns}",
                f"ros.joint_state_topic=/{namespace}/franka/joint_states",
                PythonExpression(
                    [
                        f"'ros.torque_command_topic={torque_command_topic}' if \"",
                        LaunchConfiguration("use_diagnostic_torque"),
                        f"\" != 'true' else f'ros.torque_command_topic={torque_command_topic}_diag'",
                    ]
                ),
                f"ros.robot_tether_points_topic=/{vmc_ns}/robot/tether_points",
                f"ros.target_position_topic=/{vmc_ns}/arm/tether_points",
                f"urdf_path={urdf_path}",
            ],
            output="screen",
            emulate_tty=True,
        ),
        Node(
            package="example_pubsub",
            executable="dynamic_static_transform_publisher",
            name=f"world_to_{arm_side}_hand_base_link_transform_node",
            output="screen",
            parameters=[
                {
                    "robot_frame": f"{namespace}/world",
                    "arm_frame": f"{arm_ns}/base_link",
                    "arm_pose_topic": arm_pose_topic,
                    "eef_frame_name": "fr3_link8",
                    "x": 0.0,
                    "y": 0.0,
                    "z": 0.0,
                    "roll": 0.0,
                    "pitch": 0.0,
                    "yaw": 0.0,
                }
            ],
            namespace=namespace,
        ),
        Node(
            package="tf2_ros",
            executable="static_transform_publisher",
            name="base_to_world_broadcaster",
            output="screen",
            emulate_tty=True,
            arguments=[
                str(0.0),
                str(0.0),
                str(0.0),
                str(0.0),
                str(0.0),
                str(0.0),
                f"{namespace}/world",
                f"{namespace}/base",
            ],
            namespace=namespace,
        ),
    ]


def generate_launch_description():
    robot1_ip = LaunchConfiguration("robot1_ip")
    robot2_ip = LaunchConfiguration("robot2_ip")
    use_fake_hardware = LaunchConfiguration("use_fake_hardware")
    command_cooldown_seconds = LaunchConfiguration("command_cooldown_seconds")

    common_arguments = {
        "arm_id": "fr3",
        "load_gripper": "false",
        "use_fake_hardware": use_fake_hardware,
    }

    rotation = 90.0 / 180.0 * math.pi
    translation = 0.75
    robot_to_world = {
        "robot1": [0.0, -translation, 0.0, rotation, 0.0, 0.0],
        "robot2": [0.0, translation, 0.0, -rotation, 0.0, 0.0],
    }
    urdf_path = os.path.join(
        get_package_share_directory("example_pubsub"),
        "resource/urdfs",
        "fr3_robotiq.urdf",
    )
    with open(urdf_path, "r") as f:
        urdf = f.read()

    return LaunchDescription(
        [
            DeclareLaunchArgument(
                "use_diagnostic_torque",
                default_value="false",
                description="Publish Julia torque output to a diagnostic topic instead of the real controller command topic.",
            ),
            DeclareLaunchArgument(
                "robot1_ip",
                default_value="172.16.0.3",
                description="Hostname or IP address for robot1.",
            ),
            DeclareLaunchArgument(
                "robot2_ip",
                default_value="172.16.0.4",
                description="Hostname or IP address for robot2.",
            ),
            DeclareLaunchArgument(
                "use_fake_hardware",
                default_value="false",
                description="Run Franka hardware stacks against fake hardware.",
            ),
            DeclareLaunchArgument(
                "command_cooldown_seconds",
                default_value="1.0",
                description="Cooldown between gripper Modbus writes.",
            ),
            Node(
                package="gripper_closure",
                executable="gripper_controller",
                name="gripper_controller",
                output="screen",
                parameters=[
                    {
                        "command_cooldown_seconds": command_cooldown_seconds,
                    }
                ],
            ),
            Node(
                package="robot_state_publisher",
                executable="robot_state_publisher",
                name=f"robot_state_publisher",
                output="screen",
                emulate_tty=True,
                parameters=[
                    {
                        "robot_description": urdf,
                        "frame_prefix": f"robot2/",
                    }
                ],
                namespace="robot2",
            ),
        ]
        + generate_launch_description_for_one_side(
            namespace="robot1", robot_to_world_tf=robot_to_world["robot1"]
        )
        + generate_launch_description_for_one_side(
            namespace="robot2", robot_to_world_tf=robot_to_world["robot2"]
        )
    )

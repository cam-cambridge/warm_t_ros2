"""Run OptiTrack-driven retargeting against the real Sciurus robot."""

import subprocess
import tempfile
from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess
from launch.conditions import IfCondition, UnlessCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from sciurus17_description.robot_description_loader import RobotDescriptionLoader

from phantom_ops_bringup.launch_utils import include_launch


def _materialize_sciurus_urdf() -> Path:
    """Generate a Sciurus URDF file in /tmp using RobotDescriptionLoader xacro args."""
    loader = RobotDescriptionLoader()
    cmd = [
        "xacro",
        loader.robot_description_path,
        f"port_name_left:={loader.port_name_left}",
        f"port_name_right:={loader.port_name_right}",
        f"baudrate:={loader.baudrate}",
        f"timeout_seconds:={loader.timeout_seconds}",
        f"config_left_file_path:={loader.config_left_file_path}",
        f"config_right_file_path:={loader.config_right_file_path}",
        f"use_gazebo:={loader.use_gazebo}",
        f"gz_control_config_package:={loader.gz_control_config_package}",
        f"gz_control_config_file_path:={loader.gz_control_config_file_path}",
    ]
    result = subprocess.run(cmd, check=True, capture_output=True, text=True)
    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".urdf", prefix="sciurus17_vmc_", delete=False
    ) as tmp_file:
        tmp_file.write(result.stdout)
        return Path(tmp_file.name)


def generate_launch_description():
    vmc_resource_dir = (
        Path(get_package_share_directory("virtual_model_controller")) / "resource"
    )
    vmc_script = vmc_resource_dir / "ros2_real_robot_multithread.jl"
    sciurus_urdf_path = _materialize_sciurus_urdf()

    example_pubsub_resource_dir = (
        Path(get_package_share_directory("example_pubsub")) / "resource"
    )
    sciurus_urdf_left_path = (
        example_pubsub_resource_dir / "urdfs" / "sciurus17_left.urdf"
    )
    sciurus_urdf_right_path = (
        example_pubsub_resource_dir / "urdfs" / "sciurus17_right.urdf"
    )

    return LaunchDescription(
        [
            DeclareLaunchArgument(
                "human_bag",
                default_value="data/opti_upper_body_test_1",
                description="Path to the OptiTrack human-pose rosbag.",
            ),
            DeclareLaunchArgument("loop", default_value="true"),
            DeclareLaunchArgument("rate", default_value="1.0"),
            DeclareLaunchArgument(
                "use_sim_time",
                default_value="false",
                description="Use the /clock topic for robot state and retargeting.",
            ),
            DeclareLaunchArgument(
                "publish_clock",
                default_value="false",
                description="Publish rosbag playback time on /clock.",
            ),
            DeclareLaunchArgument(
                "human_topics",
                default_value="/rigid_bodies",
                description="Whitespace-separated human-bag topics to replay.",
            ),
            DeclareLaunchArgument(
                "use_diagnostic_torque",
                default_value="false",
                description="Publish Julia torque output to a diagnostic topic instead of the real controller command topic.",
            ),
            include_launch(
                "phantom_ops_bringup",
                "launch/components/robot/rosbag.launch.py",
                {
                    "bag": LaunchConfiguration("human_bag"),
                    "loop": LaunchConfiguration("loop"),
                    "rate": LaunchConfiguration("rate"),
                    "topics": LaunchConfiguration("human_topics"),
                    "publish_clock": LaunchConfiguration("publish_clock"),
                },
            ),
            ExecuteProcess(
                cmd=[
                    "julia",
                    str(vmc_script),
                    str(vmc_resource_dir / "vmc_config_sciurus_left_irl.toml"),
                    "ros.node_name=vmc_ros2_node_vmc1",
                    "ros.joint_state_topic=/joint_states",
                    "ros.torque_command_topic=/left_arm_effort_controller/diagnostic_torque",
                    "ros.robot_tether_points_topic=/vmc1/robot/tether_points",
                    "ros.target_position_topic=/vmc1/arm/tether_points",
                    f"urdf_path={sciurus_urdf_left_path}",
                ],
                output="screen",
                emulate_tty=True,
                condition=IfCondition(LaunchConfiguration("use_diagnostic_torque")),
            ),
            ExecuteProcess(
                cmd=[
                    "julia",
                    str(vmc_script),
                    str(vmc_resource_dir / "vmc_config_sciurus_left_irl.toml"),
                    "ros.node_name=vmc_ros2_node_vmc1",
                    "ros.joint_state_topic=/joint_states",
                    "ros.torque_command_topic=/left_arm_effort_controller/commands",
                    "ros.robot_tether_points_topic=/vmc1/robot/tether_points",
                    "ros.target_position_topic=/vmc1/arm/tether_points",
                    f"urdf_path={sciurus_urdf_left_path}",
                ],
                output="screen",
                emulate_tty=True,
                condition=UnlessCondition(LaunchConfiguration("use_diagnostic_torque")),
            ),
            ExecuteProcess(
                cmd=[
                    "julia",
                    str(vmc_script),
                    str(vmc_resource_dir / "vmc_config_sciurus_right_irl.toml"),
                    "ros.node_name=vmc_ros2_node_vmc2",
                    "ros.joint_state_topic=/joint_states",
                    "ros.torque_command_topic=/right_arm_effort_controller/diagnostic_torque",
                    "ros.robot_tether_points_topic=/vmc2/robot/tether_points",
                    "ros.target_position_topic=/vmc2/arm/tether_points",
                    f"urdf_path={sciurus_urdf_right_path}",
                ],
                output="screen",
                emulate_tty=True,
                condition=IfCondition(LaunchConfiguration("use_diagnostic_torque")),
            ),
            ExecuteProcess(
                cmd=[
                    "julia",
                    str(vmc_script),
                    str(vmc_resource_dir / "vmc_config_sciurus_right_irl.toml"),
                    "ros.node_name=vmc_ros2_node_vmc2",
                    "ros.joint_state_topic=/joint_states",
                    "ros.torque_command_topic=/right_arm_effort_controller/commands",
                    "ros.robot_tether_points_topic=/vmc2/robot/tether_points",
                    "ros.target_position_topic=/vmc2/arm/tether_points",
                    f"urdf_path={sciurus_urdf_right_path}",
                ],
                output="screen",
                emulate_tty=True,
                condition=UnlessCondition(LaunchConfiguration("use_diagnostic_torque")),
            ),
            Node(
                package="example_pubsub",
                executable="dynamic_static_transform_publisher",
                name="world_to_left_hand_base_link_transform_node",
                output="screen",
                parameters=[
                    {
                        "robot_frame": "robot1/world",
                        "arm_frame": "left_arm/base_link",
                        "arm_pose_topic": "/retarget_points_left",
                        "eef_frame_name": "l_gripperA_link",
                        "x": 0.0,
                        "y": 0.0,
                        "z": 0.0,
                        "roll": 0.0,
                        "pitch": 0.0,
                        "yaw": 0.0,
                    }
                ],
                namespace="robot1",
            ),
            Node(
                package="example_pubsub",
                executable="dynamic_static_transform_publisher",
                name="world_to_right_hand_base_link_transform_node",
                output="screen",
                parameters=[
                    {
                        "robot_frame": "robot1/world",
                        "arm_frame": "right_arm/base_link",
                        "arm_pose_topic": "/retarget_points_right",
                        "eef_frame_name": "r_gripperB_link",
                        "x": 0.0,
                        "y": 0.0,
                        "z": 0.0,
                        "roll": 0.0,
                        "pitch": 0.0,
                        "yaw": 0.0,
                    }
                ],
                namespace="robot2",
            ),
            Node(
                package="tf2_ros",
                executable="static_transform_publisher",
                name="world_to_robot1_transform_node",
                output="screen",
                arguments=["0", "0", "0", "0", "0", "0", "world", "robot1/world"],
            ),
            Node(
                package="tf2_ros",
                executable="static_transform_publisher",
                name="world_to_robot2_transform_node",
                output="screen",
                arguments=["0", "0", "0", "0", "0", "0", "world", "robot2/world"],
            ),
            include_launch(
                "phantom_ops_bringup",
                "launch/components/human_pose/optitrack.launch.py",
            ),
            Node(
                package="example_pubsub",
                executable="rosbag_recorder",
                name="rosbag_recorder",
                output="screen",
            ),
            include_launch(
                "phantom_ops_bringup",
                "launch/components/robot/sciurus.launch.py",
                {"use_sim_time": LaunchConfiguration("use_sim_time")},
            ),
            include_launch(
                "phantom_ops_bringup",
                "launch/components/retargeting/core.launch.py",
                {
                    "robot_description_topic": "/robot_description",
                    "hip_to_shoulder_interpolation_ratio": "0.0",
                    "namespace_left": "robot1",
                    "namespace_right": "robot2",
                    "link_names_left": "body_link l_link1 l_link2 l_link3 l_link4 l_link5 l_link6 l_link7",
                    "link_names_right": "body_link r_link1 r_link2 r_link3 r_link4 r_link5 r_link6 r_link7",
                    "end_effector_frame_left": "l_link7",
                    "end_effector_frame_right": "r_link7",
                    "eef_tether_point_lever_distance": "0.1",
                    "use_sim_time": LaunchConfiguration("use_sim_time"),
                },
            ),
            Node(
                package="example_pubsub",
                executable="sciurus17_gripper_mapper",
                name="left_gripper_mapper",
                output="screen",
                parameters=[
                    {
                        "hand_side": "left",
                        "finger_distance_topic": "/hand/left/finger_distance",
                        "gripper_command_topic": "left_gripper_position_controller/commands",
                        "threshold": 0.1,
                        "open_position": -0.96,
                        "closed_position": 0.12,
                    }
                ],
            ),
            Node(
                package="example_pubsub",
                executable="sciurus17_gripper_mapper",
                name="right_gripper_mapper",
                output="screen",
                parameters=[
                    {
                        "hand_side": "right",
                        "finger_distance_topic": "/hand/finger_distance",
                        "gripper_command_topic": "right_gripper_position_controller/commands",
                        "threshold": 0.1,
                        "open_position": 0.96,
                        "closed_position": -0.08,
                    }
                ],
            ),
        ]
    )

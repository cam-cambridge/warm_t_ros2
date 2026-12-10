import math
import os
from pathlib import Path

from ament_index_python import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration, PythonExpression
from launch_ros.actions import Node

from phantom_ops_bringup.launch_utils import include_launch


def generate_launch_description():
    bag_path = LaunchConfiguration("bag")
    lerobot_dataset_path = LaunchConfiguration("lerobot_dataset_path")
    action_mode = LaunchConfiguration("action_mode")
    controller_type = LaunchConfiguration("controller_type")

    declare_bag = DeclareLaunchArgument(
        "bag",
        default_value=("/does/not/exist/path/to/your/bag.mcap"),
        description="Path to the rosbag (.mcap) file to play.",
    )

    declare_lerobot_dataset_path = DeclareLaunchArgument(
        "lerobot_dataset_path",
        default_value="",
        description=(
            "Path to a LeRobot dataset directory containing "
            "first_episode_frames.json"
        ),
    )

    declare_action_mode = DeclareLaunchArgument(
        "action_mode",
        default_value="delta_chain",
        description=(
            "Action processing mode for lerobot_rollout_node: "
            "delta_chain, relative, or absolute"
        ),
    )

    declare_controller_type = DeclareLaunchArgument(
        "controller_type",
        default_value="ee_motion",
        description=("Controller to run: ee_motion or moveit"),
    )

    web_server_node = Node(
        package="example_pubsub",
        executable="broadcaster",
        name="web_server_node",
        output="screen",
    )

    rollout_node = Node(
        package="phantom_ops_retarget",
        executable="lerobot_rollout_node",
        name="lerobot_rollout_node",
        output="screen",
        parameters=[
            {
                "lerobot_dataset_path": lerobot_dataset_path,
                "action_mode": action_mode,
            }
        ],
    )

    ee_motion_controller_node = Node(
        package="phantom_ops_retarget",
        executable="ee_motion_controller",
        name="ee_motion_controller",
        output="screen",
        condition=IfCondition(
            PythonExpression(["'", controller_type, "' == 'ee_motion'"])
        ),
        remappings=[
            ("right_arm/tether_points", "/vmc2/arm/tether_points"),
            ("robot2/tether_points", "/vmc2/robot/tether_points"),
            ("/lerobot/gripper_command", "/hand/finger_distance"),
        ],
    )

    moveit_ee_controller_node = Node(
        package="phantom_ops_retarget",
        executable="moveit_ee_controller",
        name="moveit_ee_controller",
        output="screen",
        condition=IfCondition(
            PythonExpression(["'", controller_type, "' == 'moveit'"])
        ),
        remappings=[
            ("/lerobot/gripper_command", "/hand/finger_distance"),
        ],
    )

    bag_play = ExecuteProcess(
        cmd=[
            "ros2",
            "bag",
            "play",
            bag_path,
            "--storage",
            "mcap",
            "--loop",
            "--clock",
            "--rate=0.1",
            "--topics",
            "/in_hand_camera/image_raw/compressed",
            "/third_person_camera/image_raw/compressed",
            "/robot2/franka_robot_state_broadcaster/current_pose",
            "/robot2/franka/joint_states",
            "/robot2/joint_states",
            "/gripper/current_distance",
        ],
        output="screen",
    )

    return LaunchDescription(
        [
            web_server_node,
            declare_bag,
            declare_lerobot_dataset_path,
            declare_action_mode,
            declare_controller_type,
            rollout_node,
            ee_motion_controller_node,
            moveit_ee_controller_node,
            bag_play,
            DeclareLaunchArgument("robot1_ip", default_value="172.16.0.3"),
            DeclareLaunchArgument("robot2_ip", default_value="172.16.0.4"),
            DeclareLaunchArgument("use_fake_hardware", default_value="false"),
            include_launch(
                "phantom_ops_bringup",
                "launch/components/robot/franka.launch.py",
                {
                    "robot1_ip": LaunchConfiguration("robot1_ip"),
                    "robot2_ip": LaunchConfiguration("robot2_ip"),
                    "use_fake_hardware": LaunchConfiguration("use_fake_hardware"),
                    "use_diagnostic_torque": "false",
                    "command_cooldown_seconds": "2.0",
                },
            ),
        ]
    )

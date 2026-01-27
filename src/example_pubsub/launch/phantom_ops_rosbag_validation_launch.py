import os

from ament_index_python import get_package_share_directory
from launch import LaunchDescription
from launch.actions import ExecuteProcess, GroupAction, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import Command
from launch_ros.actions import Node


def generate_launch_description():
    robot_rosbag_path = "data/robot_states_1"
    human_rosbag_path = "data/full_body_hand_test_5"

    # human rosbag play
    human_rosbag_play = ExecuteProcess(
        cmd=[
            "ros2",
            "bag",
            "play",
            human_rosbag_path,
            "--loop",
        ],
        output="screen",
    )

    # robot rosbag play
    robot_rosbag_play = ExecuteProcess(
        cmd=[
            "ros2",
            "bag",
            "play",
            robot_rosbag_path,
            "--loop",
            "--topics",
            "/robot1/franka/joint_states",
            "/robot2/franka/joint_states",
        ],
        output="screen",
    )

    # include opti_track_franka_launch.py
    opti_track_franka_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(
                get_package_share_directory("example_pubsub"),
                "launch",
                "opti_track_franka_launch.py",
            )
        )
    )

    return LaunchDescription(
        [
            human_rosbag_play,
            robot_rosbag_play,
            opti_track_franka_launch,
        ]
    )

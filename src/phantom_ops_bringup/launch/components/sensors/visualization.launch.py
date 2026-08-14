"""Launch rosbag recording, Foxglove, and gripper control utilities."""

from launch import LaunchDescription
from launch_ros.actions import Node


def generate_launch_description():
    return LaunchDescription(
        [
            Node(
                package="example_pubsub",
                executable="rosbag_recorder",
                name="rosbag_recorder",
                output="screen",
            ),
            Node(
                package="foxglove_bridge",
                executable="foxglove_bridge",
                output="screen",
                arguments=["--ros-args", "--log-level", "fatal"],
                parameters=[{"port": 8765, "send_buffer_limit": 10000000}],
            ),
            Node(
                package="gripper_closure",
                executable="gripper_controller",
                name="gripper_controller",
                output="screen",
            ),
        ]
    )
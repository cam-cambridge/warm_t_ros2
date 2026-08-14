"""Adapt OptiTrack landmarks to the Phantom OPS landmark contract."""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    landmark_topic = LaunchConfiguration("landmark_topic")

    return LaunchDescription(
        [
            DeclareLaunchArgument(
                "landmark_topic",
                default_value="/landmark_array",
                description="Output topic for normalized human-pose landmarks.",
            ),
            Node(
                package="example_pubsub",
                executable="opti_track_adaptor",
                name="opti_track_adaptor",
                output="screen",
                remappings=[("optitrack/landmarks", landmark_topic)],
            ),
        ]
    )
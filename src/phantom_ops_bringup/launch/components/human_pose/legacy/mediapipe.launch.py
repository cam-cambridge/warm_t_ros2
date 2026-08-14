"""Legacy MediaPipe pose source retained for future experiments."""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    landmark_topic = LaunchConfiguration("landmark_topic")
    kalman_dt = LaunchConfiguration("kalman_dt")

    return LaunchDescription(
        [
            DeclareLaunchArgument(
                "landmark_topic",
                default_value="/landmark_array",
                description="Output topic for normalized human-pose landmarks.",
            ),
            DeclareLaunchArgument(
                "kalman_dt",
                default_value="0.033",
                description="Legacy MediaPipe filter timestep in seconds.",
            ),
            Node(
                package="example_pubsub",
                executable="mediapipe_pose_landmarker",
                name="mediapipe_pose_landmarker",
                output="screen",
                parameters=[{"kalman_dt": kalman_dt}],
                remappings=[("mediapipe/landmarks", landmark_topic)],
            ),
        ]
    )
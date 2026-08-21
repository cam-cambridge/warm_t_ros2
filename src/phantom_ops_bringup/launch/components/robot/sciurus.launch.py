"""Publish the Sciurus17 robot description and transforms."""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from sciurus17_description.robot_description_loader import RobotDescriptionLoader


def generate_launch_description():
    use_sim_time = LaunchConfiguration("use_sim_time")
    description_loader = RobotDescriptionLoader()

    return LaunchDescription(
        [
            DeclareLaunchArgument(
                "use_sim_time",
                default_value="true",
                description="Use the rosbag playback clock.",
            ),
            Node(
                package="robot_state_publisher",
                executable="robot_state_publisher",
                name="robot_state_publisher",
                output="screen",
                parameters=[
                    {"robot_description": description_loader.load()},
                    {"use_sim_time": use_sim_time},
                    {"frame_prefix": f"robot1/"},
                ],
            ),
            Node(
                package="robot_state_publisher",
                executable="robot_state_publisher",
                name="robot_state_publisher",
                output="screen",
                parameters=[
                    {"robot_description": description_loader.load()},
                    {"use_sim_time": use_sim_time},
                    {"frame_prefix": f"robot2/"},
                ],
            ),
        ]
    )

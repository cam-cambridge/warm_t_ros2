"""Replay OptiTrack and Sciurus bags through the retargeting pipeline."""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration

from phantom_ops_bringup.launch_utils import include_launch


def generate_launch_description():
    return LaunchDescription(
        [
            DeclareLaunchArgument(
                "human_bag",
                default_value="data/opti_upper_body_test_1",
                description="Path to the OptiTrack human-pose rosbag.",
            ),
            DeclareLaunchArgument(
                "robot_bag",
                default_value="data/sciurus_test_0",
                description="Path to the Sciurus joint-state rosbag.",
            ),
            DeclareLaunchArgument("loop", default_value="true"),
            DeclareLaunchArgument("rate", default_value="1.0"),
            DeclareLaunchArgument(
                "use_sim_time",
                default_value="true",
                description="Use rosbag playback time for robot state and retargeting.",
            ),
            DeclareLaunchArgument(
                "publish_clock",
                default_value="false",
                description="Publish a shared rosbag playback clock.",
            ),
            DeclareLaunchArgument(
                "human_topics",
                default_value="/rigid_bodies",
                description="Whitespace-separated human-bag topics to replay.",
            ),
            DeclareLaunchArgument(
                "robot_topics",
                default_value="/joint_states",
                description="Whitespace-separated Sciurus-bag topics to replay.",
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
            include_launch(
                "phantom_ops_bringup",
                "launch/components/robot/rosbag.launch.py",
                {
                    "bag": LaunchConfiguration("robot_bag"),
                    "loop": LaunchConfiguration("loop"),
                    "rate": LaunchConfiguration("rate"),
                    "topics": LaunchConfiguration("robot_topics"),
                    "publish_clock": LaunchConfiguration("publish_clock"),
                },
            ),
            include_launch(
                "phantom_ops_bringup",
                "launch/components/human_pose/optitrack.launch.py",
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
                    "use_sim_time": LaunchConfiguration("use_sim_time"),
                },
            ),
        ]
    )

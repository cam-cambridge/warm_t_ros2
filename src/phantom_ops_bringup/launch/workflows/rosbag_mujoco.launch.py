"""Run rosbag landmark playback through retargeting in MuJoCo."""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration

from phantom_ops_bringup.launch_utils import include_launch


def generate_launch_description():
    return LaunchDescription(
        [
            DeclareLaunchArgument("bag", description="Path to the landmark rosbag."),
            DeclareLaunchArgument("loop", default_value="true"),
            DeclareLaunchArgument("rate", default_value="1.0"),
            include_launch(
                "phantom_ops_bringup",
                "launch/components/robot/rosbag.launch.py",
                {
                    "bag": LaunchConfiguration("bag"),
                    "loop": LaunchConfiguration("loop"),
                    "rate": LaunchConfiguration("rate"),
                },
            ),
            include_launch("phantom_ops_bringup", "launch/components/robot/simulation/mujoco.launch.py"),
            include_launch("phantom_ops_bringup", "launch/components/retargeting/core.launch.py"),
            include_launch("phantom_ops_bringup", "launch/components/retargeting/vmc_sim.launch.py"),
        ]
    )
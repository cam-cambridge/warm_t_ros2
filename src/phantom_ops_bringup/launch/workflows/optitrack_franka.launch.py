"""Run OptiTrack-driven retargeting against two Franka robots."""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration

from phantom_ops_bringup.launch_utils import include_launch


def generate_launch_description():
    return LaunchDescription(
        [
            DeclareLaunchArgument("robot1_ip", default_value="172.16.0.3"),
            DeclareLaunchArgument("robot2_ip", default_value="172.16.0.4"),
            DeclareLaunchArgument("use_fake_hardware", default_value="false"),
            include_launch("phantom_ops_bringup", "launch/components/human_pose/optitrack.launch.py"),
            include_launch(
                "phantom_ops_bringup",
                "launch/components/robot/franka.launch.py",
                {
                    "robot1_ip": LaunchConfiguration("robot1_ip"),
                    "robot2_ip": LaunchConfiguration("robot2_ip"),
                    "use_fake_hardware": LaunchConfiguration("use_fake_hardware"),
                },
            ),
            include_launch("phantom_ops_bringup", "launch/components/retargeting/core.launch.py"),
            include_launch("phantom_ops_bringup", "launch/components/retargeting/vmc_franka.launch.py"),
        ]
    )
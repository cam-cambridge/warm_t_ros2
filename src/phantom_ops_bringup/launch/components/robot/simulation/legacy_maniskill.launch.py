"""Launch the retained legacy ManiSkill simulation robot source."""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration

from phantom_ops_bringup.launch_utils import include_launch


def generate_launch_description():
    return LaunchDescription(
        [
            DeclareLaunchArgument("sim_control_mode", default_value="pd_joint_pos"),
            DeclareLaunchArgument("env_name", default_value="PickCube-v1"),
            include_launch(
                "example_pubsub",
                "launch/maniskill_sim_launch.py",
                {
                    "sim_control_mode": LaunchConfiguration("sim_control_mode"),
                    "env_name": LaunchConfiguration("env_name"),
                },
            ),
        ]
    )
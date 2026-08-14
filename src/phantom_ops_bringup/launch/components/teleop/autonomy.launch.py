"""Launch the existing LeRobot autonomy teleoperation workflow."""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration

from phantom_ops_bringup.launch_utils import include_launch


def generate_launch_description():
    arguments = {
        "bag": LaunchConfiguration("bag"),
        "lerobot_dataset_path": LaunchConfiguration("lerobot_dataset_path"),
        "action_mode": LaunchConfiguration("action_mode"),
        "controller_type": LaunchConfiguration("controller_type"),
    }

    return LaunchDescription(
        [
            DeclareLaunchArgument("bag", default_value="/does/not/exist/path/to/your/bag.mcap"),
            DeclareLaunchArgument("lerobot_dataset_path", default_value=""),
            DeclareLaunchArgument("action_mode", default_value="delta_chain"),
            DeclareLaunchArgument("controller_type", default_value="ee_motion"),
            include_launch(
                "phantom_ops_retarget", "launch/lerobot_rollout.launch.py", arguments
            ),
        ]
    )
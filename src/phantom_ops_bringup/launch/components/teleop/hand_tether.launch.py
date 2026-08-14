"""Launch the existing hand-tether teleoperation workflow."""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration

from phantom_ops_bringup.launch_utils import include_launch


def generate_launch_description():
    argument_names = (
        "bag",
        "loop",
        "rate",
        "robot_ns",
        "arm_topic_ns",
        "hand_side",
        "target_frame",
        "landmark_topic",
        "min_ee_height",
        "max_ee_height",
    )
    defaults = {
        "bag": "/does/not/exist/path/to/your/rosbag",
        "loop": "true",
        "rate": "1.0",
        "robot_ns": "robot2",
        "arm_topic_ns": "right_arm",
        "hand_side": "right",
        "target_frame": "right_arm/base_link",
        "landmark_topic": "/landmark_array",
        "min_ee_height": "0.10",
        "max_ee_height": "1.20",
    }
    arguments = {name: LaunchConfiguration(name) for name in argument_names}

    return LaunchDescription(
        [
            *(DeclareLaunchArgument(name, default_value=defaults[name]) for name in argument_names),
            include_launch(
                "phantom_ops_retarget",
                "launch/hand_tether_motion_controller_bag.launch.py",
                arguments,
            ),
        ]
    )
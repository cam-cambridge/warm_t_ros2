"""Launch a RealSense camera with the gripper hand-tracking utilities."""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

from phantom_ops_bringup.launch_utils import include_launch


def generate_launch_description():
    serial_no = LaunchConfiguration("serial_no")

    return LaunchDescription(
        [
            DeclareLaunchArgument(
                "serial_no",
                default_value="_151622060391",
                description="RealSense serial number.",
            ),
            include_launch(
                "realsense2_camera",
                "launch/rs_launch.py",
                {"serial_no": serial_no, "align_depth.enable": "true"},
            ),
            Node(
                package="gripper_closure",
                executable="gripper_controller",
                name="gripper_controller",
                output="screen",
            ),
            Node(
                package="gripper_closure",
                executable="hand_tracker",
                name="hand_tracker",
                output="screen",
            ),
        ]
    )
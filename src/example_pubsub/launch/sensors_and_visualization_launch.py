import math
import os

from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    realsense_launch = os.path.join(
        FindPackageShare("realsense2_camera").find("realsense2_camera"),
        "launch",
        "rs_launch.py",
    )

    d405_to_robotiq_transform_node = Node(
        package="tf2_ros",
        executable="static_transform_publisher",
        name="d405_to_robotiq_broadcaster",
        output="screen",
        emulate_tty=True,
        arguments=[
            str(-0.05),
            str(0.0),
            str(0.05),
            str(0 / 180.0 * math.pi),
            str(-90.0 / 180.0 * math.pi),
            str(180.0 / 180.0 * math.pi),
            "robot2/robotiq_140_robotiq_arg2f_base_link",
            "camera_d405_link",
        ],
    )

    return LaunchDescription(
        [
            # D415 camera
            IncludeLaunchDescription(
                PythonLaunchDescriptionSource(realsense_launch),
                launch_arguments=[
                    ("serial_no", "_151622060391"),
                    ("camera_name", "camera_d415"),
                    ("camera_namespace", "D415"),
                    ("align_depth.enable", "false"),
                    ("enable_depth", "false"),
                ],
            ),
            # D405 camera
            IncludeLaunchDescription(
                PythonLaunchDescriptionSource(realsense_launch),
                launch_arguments=[
                    ("serial_no", "_218622271107"),
                    ("camera_name", "camera_d405"),
                    ("camera_namespace", "D405"),
                    ("align_depth.enable", "false"),
                    ("enable_depth", "false"),
                ],
            ),
            # Rosbag recorder node
            Node(
                package="example_pubsub",
                executable="rosbag_recorder",
                name="rosbag_recorder",
                output="screen",
            ),
            # Foxglove bridge for visualization
            Node(
                package="foxglove_bridge",
                executable="foxglove_bridge",
                output="screen",
                arguments=["--ros-args", "--log-level", "fatal"],
                parameters=[
                    {
                        "port": 8765,
                        "send_buffer_limit": 10000000,
                    }
                ],
            ),
            # Gripper Controller
            Node(
                package="gripper_closure",
                executable="gripper_controller",
                name="gripper_controller",
                output="screen",
            ),
            d405_to_robotiq_transform_node,
        ]
    )

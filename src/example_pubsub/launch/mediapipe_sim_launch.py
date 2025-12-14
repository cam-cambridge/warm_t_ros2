import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import ExecuteProcess, GroupAction, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch_ros.actions import Node


def generate_launch_description():
    world_to_camera_transform_publisher_node = Node(
        package="example_pubsub",
        executable="dynamic_static_transform_publisher",
        name="dynamic_static_tf_camera_frame",
        parameters=[
            {
                "parent_frame": "world",
                "child_frame": "camera_frame",
                "x": 0.0,
                "y": 0.0,
                "z": 0.0,
                "roll": -90.0,
                "pitch": 0.0,
                "yaw": 0.0,
            }
        ],
    )

    return LaunchDescription(
        [
            world_to_camera_transform_publisher_node,
            IncludeLaunchDescription(
                PythonLaunchDescriptionSource(
                    os.path.join(
                        get_package_share_directory("example_pubsub"),
                        "launch",
                        "maniskill_sim_launch.py",
                    )
                )
            ),
            IncludeLaunchDescription(
                PythonLaunchDescriptionSource(
                    os.path.join(
                        get_package_share_directory("example_pubsub"),
                        "launch",
                        "phantom_ops_core_launch.py",
                    )
                )
            ),
        ]
    )

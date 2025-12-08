from launch import LaunchDescription
from launch_ros.actions import Node
from launch.actions import IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from ament_index_python.packages import get_package_share_directory
import os
from launch.actions import ExecuteProcess, GroupAction


def generate_launch_description():
    rosbag_path = "/workspaces/vscode_ros2_workspace/data/my_landmark_bag"
    rosbag_play = ExecuteProcess(
        cmd=['ros2', 'bag', 'play', rosbag_path, '--loop'],
        output='screen',
        emulate_tty=True,
    )

    return LaunchDescription([
        rosbag_play,
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(os.path.join(
                get_package_share_directory('example_pubsub'),
                'launch',
                'phantom_ops_core_launch.py',
            ))
        ),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(os.path.join(
                get_package_share_directory('example_pubsub'),
                'launch',
                'maniskill_sim_launch.py',
            ))
        ),
    ])

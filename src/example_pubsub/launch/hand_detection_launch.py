from launch import LaunchDescription
from launch_ros.actions import Node
from launch.actions import IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch_ros.substitutions import FindPackageShare
import os


def generate_launch_description():
    return LaunchDescription([
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(
                os.path.join(FindPackageShare('realsense2_camera').find('realsense2_camera'), 'launch', 'rs_launch.py')
            ),
            launch_arguments=[
                ('serial_no', '_151622060391'),
                ('align_depth.enable', 'true'),
            ],
        ),
        Node(
            package='gripper_closure',
            executable='gripper_controller',
            name='gripper_controller',
            output='screen',
        ),
        Node(
            package='gripper_closure',
            executable='hand_tracker',
            name='hand_tracker',
            output='screen',
        ),
    ])

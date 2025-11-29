from launch import LaunchDescription
from launch_ros.actions import Node
from launch.actions import IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from ament_index_python.packages import get_package_share_directory
import os
from launch.actions import ExecuteProcess, GroupAction


def generate_launch_description():
    sim_node = Node(
        package='maniskill_sim',
        executable='maniskill_node',
        name='simulator',
        output='screen',
        emulate_tty=True,
        remappings=[
            ('/position_command', '/NS_1/julia_torque_controller/joint_states'),
            # ('/joint_torque_command', '/NS_1/julia_torque_controller/external_torques'),
        ]
    )

    rosbag_path = "/workspaces/vscode_ros2_workspace/data/my_landmark_bag"
    rosbag_play = ExecuteProcess(
        cmd=['ros2', 'bag', 'play', rosbag_path, '--loop'],
        output='screen',
        emulate_tty=True,
    )

    return LaunchDescription([
        sim_node,
        rosbag_play,
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(os.path.join(
                get_package_share_directory('example_pubsub'),
                'launch',
                'phantom_ops_core_launch.py',
            ))
        ),
    ])

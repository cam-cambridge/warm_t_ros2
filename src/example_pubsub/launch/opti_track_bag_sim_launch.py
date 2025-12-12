from launch import LaunchDescription
from launch_ros.actions import Node
from launch.actions import IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from ament_index_python.packages import get_package_share_directory
import os
from launch.actions import ExecuteProcess, GroupAction


def generate_launch_description():
    ros_distro = os.environ.get('ROS_DISTRO', 'humble')
    rosbag_path = f"/workspaces/vscode_ros2_workspace/data/opti_upper_body_test_1"
    rosbag_play = ExecuteProcess(
        cmd=['ros2', 'bag', 'play', rosbag_path, '--loop'],
        output='screen',
        emulate_tty=True,
    )

    opti_track_adaptor_node = Node(
        package='example_pubsub',
        executable='opti_track_adaptor',
        name='opti_track_adaptor',
        output='screen',
        remappings=[
            ("optitrack/landmarks", "landmark_array"),
        ]
    )

    world_to_opti_track_transform_publisher_node = Node(
        package='tf2_ros',
        executable='static_transform_publisher',
        name='static_tf_world_opti_track',
        arguments=['0', '0', '0', '0', '0', '0', 'world', 'opti_track_frame'],
    )

    return LaunchDescription([
        rosbag_play,
        opti_track_adaptor_node,
        world_to_opti_track_transform_publisher_node,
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

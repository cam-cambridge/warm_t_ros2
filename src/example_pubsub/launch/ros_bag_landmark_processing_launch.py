from launch import LaunchDescription
from launch_ros.actions import Node
from launch.actions import IncludeLaunchDescription
from launch.launch_description_sources import FrontendLaunchDescriptionSource
from ament_index_python.packages import get_package_share_directory
import os
from launch.actions import ExecuteProcess, GroupAction

# include an XML launch file from another package (adjust package/name as needed)
_xml_launch_path = os.path.join(
    get_package_share_directory('foxglove_bridge'),
    'launch',
    'foxglove_bridge_launch.xml',
)


def generate_launch_description():
    """Launch broadcaster and receiver nodes from example_pubsub."""
    broadcaster_node = Node(
        package='example_pubsub',
        executable='broadcaster',
        name='broadcaster',
        output='screen',
        emulate_tty=True,
    )

    receiver_node = Node(
        package='example_pubsub',
        executable='receiver',
        name='receiver',
        output='screen',
        emulate_tty=True,
    )

    sim_node = Node(
        package='maniskill_sim',
        executable='maniskill_node',
        name='simulator',
        output='screen',
        emulate_tty=True,
        remappings=[
            # ('/position_command', '/NS_1/julia_torque_controller/joint_states'),
            ('/joint_torque_command', '/NS_1/julia_torque_controller/external_torques'),
        ]
    )

    urdf = "/workspaces/vscode_ros2_workspace/src/panda_description/description/models/panda/panda.urdf"
    with open(urdf, 'r') as infp:
        robot_desc = infp.read()
    robot_state_publisher_node = Node(
        package='robot_state_publisher',
        executable='robot_state_publisher',
        name='robot_state_publisher',
        output='screen',
        emulate_tty=True,
        parameters=[{'robot_description': robot_desc}],
    )

    filter_node = Node(
        package='phantom_ops_retarget',
        executable='landmark_filtering_node',
        name='landmark_filter_node',
        output='screen',
        emulate_tty=True,
    )

    julia_process = ExecuteProcess(
        cmd=['julia', 'src/virtual_model_controller/resource/ros2_working_example.jl'],
        output='screen',
        emulate_tty=True,
    )

    rosbag_path = "/workspaces/vscode_ros2_workspace/data/my_landmark_bag"
    rosbag_play = ExecuteProcess(
        cmd=['ros2', 'bag', 'play', rosbag_path, '--loop'],
        output='screen',
        emulate_tty=True,
    )

    joint_state_spoofer_node = Node(
        package='phantom_ops_retarget',
        executable='joint_state_spoofer',
        name='joint_state_spoofer',
        output='screen',
        emulate_tty=True,
    )

    static_transform_publisher_node = Node(
        package='tf2_ros',
        executable='static_transform_publisher',
        name='static_tf_world_camera_frame',
        arguments=['0', '0', '0', '0', '0', '-90', 'world', 'camera_frame'],
    )

    return LaunchDescription([
        robot_state_publisher_node,
        broadcaster_node,
        receiver_node,
        sim_node,
        julia_process,
        rosbag_play,
        filter_node,
        joint_state_spoofer_node,
        static_transform_publisher_node,
        IncludeLaunchDescription(
            FrontendLaunchDescriptionSource(_xml_launch_path))
    ])

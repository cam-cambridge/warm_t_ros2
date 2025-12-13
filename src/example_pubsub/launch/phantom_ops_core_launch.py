import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import ExecuteProcess, IncludeLaunchDescription
from launch.launch_description_sources import FrontendLaunchDescriptionSource
from launch.substitutions import Command
from launch_ros.actions import Node

# include an XML launch file from another package (adjust package/name as needed)
_xml_launch_path = os.path.join(
    get_package_share_directory("foxglove_bridge"),
    "launch",
    "foxglove_bridge_launch.xml",
)


def generate_launch_description():
    broadcaster_node = Node(
        package="example_pubsub",
        executable="broadcaster",
        name="broadcaster",
        output="screen",
        emulate_tty=True,
    )

    receiver_node = Node(
        package="example_pubsub",
        executable="receiver",
        name="receiver",
        output="screen",
        emulate_tty=True,
    )

    joint_state_spoofer_node = Node(
        package="phantom_ops_retarget",
        executable="joint_state_spoofer",
        name="joint_state_spoofer",
        output="screen",
        emulate_tty=True,
    )

    static_transform_publisher_node = Node(
        package="tf2_ros",
        executable="static_transform_publisher",
        name="static_tf_world_camera_frame",
        arguments=["0", "0", "0", "0", "0", "-90", "world", "camera_frame"],
    )

    urdf = "/workspaces/vscode_ros2_workspace/src/panda_description/description/models/panda/panda.urdf"
    robot_state_publisher_node = Node(
        package="robot_state_publisher",
        executable="robot_state_publisher",
        name="robot_state_publisher",
        output="screen",
        emulate_tty=True,
        parameters=[{"robot_description": Command(["xacro ", urdf])}],
    )

    filter_node = Node(
        package="phantom_ops_retarget",
        executable="landmark_filtering_node",
        name="landmark_filter_node",
        output="screen",
        emulate_tty=True,
    )

    retarget_node = Node(
        package="phantom_ops_retarget",
        executable="phantom_ops_retarget_node",
        name="phantom_ops_retarget_node",
        output="screen",
        emulate_tty=True,
    )

    # fn = 'src/virtual_model_controller/resource/ros2_working_example.jl'
    fn = "src/virtual_model_controller/resource/ros2_example_with_virtual_robot.jl"
    julia_process = ExecuteProcess(
        cmd=["julia", fn],
        output="screen",
        emulate_tty=True,
    )

    return LaunchDescription(
        [
            robot_state_publisher_node,
            broadcaster_node,
            receiver_node,
            julia_process,
            filter_node,
            retarget_node,
            joint_state_spoofer_node,
            static_transform_publisher_node,
            IncludeLaunchDescription(FrontendLaunchDescriptionSource(_xml_launch_path)),
        ]
    )

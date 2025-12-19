import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import ExecuteProcess, IncludeLaunchDescription
from launch.launch_description_sources import FrontendLaunchDescriptionSource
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
            broadcaster_node,
            receiver_node,
            julia_process,
            filter_node,
            retarget_node,
            IncludeLaunchDescription(FrontendLaunchDescriptionSource(_xml_launch_path)),
        ]
    )

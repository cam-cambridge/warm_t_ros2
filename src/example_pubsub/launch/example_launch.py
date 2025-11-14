from launch import LaunchDescription
from launch_ros.actions import Node
from launch.actions import IncludeLaunchDescription
from launch.launch_description_sources import FrontendLaunchDescriptionSource
from ament_index_python.packages import get_package_share_directory
import os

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

    return LaunchDescription([
        broadcaster_node,
        receiver_node,
        IncludeLaunchDescription(
            FrontendLaunchDescriptionSource(_xml_launch_path))
    ])

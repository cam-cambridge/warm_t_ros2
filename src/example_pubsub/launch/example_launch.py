from launch import LaunchDescription
from launch_ros.actions import Node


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
    ])

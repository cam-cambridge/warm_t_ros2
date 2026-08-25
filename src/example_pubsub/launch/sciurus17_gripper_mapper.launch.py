from launch import LaunchDescription
from launch_ros.actions import Node


def generate_launch_description():
    return LaunchDescription(
        [
            Node(
                package="example_pubsub",
                executable="sciurus17_gripper_mapper",
                name="left_gripper_mapper",
                parameters=[
                    {
                        "hand_side": "left",
                        "finger_distance_topic": "/hand/left/finger_distance",
                        "gripper_command_topic": "left_gripper_position_controller/commands",
                        "threshold": 0.05,
                        "open_position": 0.08,
                        "closed_position": 0.0,
                    }
                ],
                output="screen",
            ),
            Node(
                package="example_pubsub",
                executable="sciurus17_gripper_mapper",
                name="right_gripper_mapper",
                parameters=[
                    {
                        "hand_side": "right",
                        "finger_distance_topic": "/hand/finger_distance",
                        "gripper_command_topic": "right_gripper_position_controller/commands",
                        "threshold": 0.05,
                        "open_position": 0.08,
                        "closed_position": 0.0,
                    }
                ],
                output="screen",
            ),
        ]
    )

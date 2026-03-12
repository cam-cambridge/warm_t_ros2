import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import ExecuteProcess, GroupAction, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch_ros.actions import Node


def generate_launch_description():
    rosbag_path = f"/workspaces/vscode_ros2_workspace/data/opti_upper_body_test_1"
    rosbag_play = ExecuteProcess(
        cmd=["ros2", "bag", "play", rosbag_path, "--loop"],
        output="screen",
        emulate_tty=True,
    )

    opti_track_adaptor_node = Node(
        package="example_pubsub",
        executable="opti_track_adaptor",
        name="opti_track_adaptor",
        output="screen",
        remappings=[
            ("optitrack/landmarks", "landmark_array"),
        ],
    )

    robot1_to_left_arm_transform_node = Node(
        package="example_pubsub",
        executable="dynamic_static_transform_publisher",
        name="robot1_to_left_arm_transform_node",
        parameters=[
            {
                "robot_frame": "robot1/world",
                "arm_frame": "left_arm/base_link",
                "arm_pose_topic": "/retarget_points_left",
                "x": 0.0,
                "y": 0.0,
                "z": 0.0,
                "roll": 0.0,
                "pitch": 0.0,
                "yaw": 0.0,
            }
        ],
        namespace="robot1",
    )

    robot2_to_right_arm_transform_node = Node(
        package="example_pubsub",
        executable="dynamic_static_transform_publisher",
        name="robot2_to_right_arm_transform_node",
        parameters=[
            {
                "robot_frame": "robot2/world",
                "arm_frame": "right_arm/base_link",
                "arm_pose_topic": "/retarget_points_right",
                "x": 0.0,
                "y": 0.0,
                "z": 0.0,
                "roll": 0.0,
                "pitch": 0.0,
                "yaw": 0.0,
            }
        ],
        namespace="robot2",
    )

    return LaunchDescription(
        [
            rosbag_play,
            opti_track_adaptor_node,
            robot1_to_left_arm_transform_node,
            robot2_to_right_arm_transform_node,
            IncludeLaunchDescription(
                PythonLaunchDescriptionSource(
                    os.path.join(
                        get_package_share_directory("example_pubsub"),
                        "launch",
                        "phantom_ops_core_launch.py",
                    )
                )
            ),
            IncludeLaunchDescription(
                PythonLaunchDescriptionSource(
                    os.path.join(
                        get_package_share_directory("mujoco_sim"),
                        "launch",
                        "mujoco_sim_franka_launch.py",
                    )
                )
            ),
        ]
    )

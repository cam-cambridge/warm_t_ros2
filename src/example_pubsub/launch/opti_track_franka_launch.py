import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import ExecuteProcess, GroupAction, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch_ros.actions import Node


def generate_launch_description():
    ros_distro = os.environ.get("ROS_DISTRO", "humble")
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

    world_to_opti_track_transform_publisher_node = Node(
        package="example_pubsub",
        executable="dynamic_static_transform_publisher",
        name="dynamic_static_tf_opti_track_frame",
        parameters=[
            {
                "parent_frame": "world",
                "child_frame": "opti_track_frame",
                "x": 0.0,
                "y": 0.0,
                "z": 0.0,
                "roll": 0.0,
                "pitch": 0.0,
                "yaw": 0.0,
            }
        ],
    )

    joint_state_reverse_spoofer_node = Node(
        package="phantom_ops_retarget",
        executable="joint_state_reverse_spoofer",
        name="joint_state_reverse_spoofer",
        output="screen",
        emulate_tty=True,
    )

    return LaunchDescription(
        [
            # rosbag_play,
            opti_track_adaptor_node,
            world_to_opti_track_transform_publisher_node,
            joint_state_reverse_spoofer_node,
            IncludeLaunchDescription(
                PythonLaunchDescriptionSource(
                    os.path.join(
                        get_package_share_directory("example_pubsub"),
                        "launch",
                        "phantom_ops_core_launch.py",
                    )
                )
            ),
            # IncludeLaunchDescription(
            #     PythonLaunchDescriptionSource(
            #         os.path.join(
            #             get_package_share_directory("example_pubsub"),
            #             "launch",
            #             "maniskill_sim_launch.py",
            #         )
            #     )
            # ),
        ]
    )

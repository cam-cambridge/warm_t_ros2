import math
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import ExecuteProcess, GroupAction, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import Command
from launch_ros.actions import Node


def generate_launch_description():
    # plays test data from the real robot
    robot_rosbag_path = f"/workspaces/vscode_ros2_workspace/data/robot_states_1"
    robot_rosbag_play = ExecuteProcess(
        cmd=["ros2", "bag", "play", robot_rosbag_path],
        output="screen",
        emulate_tty=True,
    )

    # play test data from human motion capture
    human_rosbag_path = f"/workspaces/vscode_ros2_workspace/data/full_body_hand_test_5"
    human_rosbag_play = ExecuteProcess(
        cmd=["ros2", "bag", "play", human_rosbag_path, "--loop"],
        output="screen",
        emulate_tty=True,
    )

    # adapt opti track data format into landmark array in mediapipe format
    opti_track_adaptor_node = Node(
        package="example_pubsub",
        executable="opti_track_adaptor",
        name="opti_track_adaptor",
        output="screen",
        remappings=[
            ("optitrack/landmarks", "landmark_array"),
        ],
    )

    # Enable setting the transform between robot base and arm base dynamically via action call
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

    # Enable setting the transform between robot base and arm base dynamically via action call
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

    urdf = os.path.join(
        get_package_share_directory("panda_ros2_gazebo"),
        "description/models/panda/",
        "panda.urdf",
    )
    rotation = 90.0 / 180.0 * math.pi
    translation = 0.75
    robot_to_world = {
        "robot1": [0.0, -translation, 0.0, rotation, 0.0, 0.0],
        "robot2": [0.0, translation, 0.0, -rotation, 0.0, 0.0],
    }
    robot_state_publisher_nodes = []
    for ns in ["robot1", "robot2"]:
        # pretend the real robot is a panda instead of a fr3 by changing the names of the joints
        robot_state_reverse_spoofer_node = Node(
            package="phantom_ops_retarget",
            executable="joint_state_reverse_spoofer",
            name="joint_state_reverse_spoofer",
            output="screen",
            emulate_tty=True,
            remappings=[
                ("/joint_states", f"spoofer/joint_states"),
            ],
            namespace=ns,
        )

        # Publish transforms for the linked joints of the Franka robot calculated from
        # the spoofer joint states. This node also publishes the robot description.
        # we use a panda model here for convenience.
        robot_state_publisher_node = Node(
            package="robot_state_publisher",
            executable="robot_state_publisher",
            name=f"robot_state_publisher",
            output="screen",
            emulate_tty=True,
            parameters=[
                {
                    "robot_description": Command(["xacro ", urdf]),
                    "frame_prefix": f"{ns}/",
                }
            ],
            namespace=ns,
            remappings=[
                (f"joint_states", f"spoofer/joint_states"),
            ],
        )

        # publish the transform of each robot to the world frame, this is to establish the relative
        # transform between the 2 robots
        robot_to_world_node = Node(
            package="tf2_ros",
            executable="static_transform_publisher",
            name="robot_to_world_broadcaster",
            output="screen",
            emulate_tty=True,
            arguments=[
                str(robot_to_world[ns][0]),
                str(robot_to_world[ns][1]),
                str(robot_to_world[ns][2]),
                str(robot_to_world[ns][3]),
                str(robot_to_world[ns][4]),
                str(robot_to_world[ns][5]),
                "world",
                f"{ns}/world",
            ],
            namespace=ns,
        )
        robot_state_publisher_nodes.append(robot_state_publisher_node)
        robot_state_publisher_nodes.append(robot_state_reverse_spoofer_node)
        robot_state_publisher_nodes.append(robot_to_world_node)

    return LaunchDescription(
        [
            # human_rosbag_play,
            # robot_rosbag_play,
            opti_track_adaptor_node,
            robot1_to_left_arm_transform_node,
            robot2_to_right_arm_transform_node,
            *robot_state_publisher_nodes,
            IncludeLaunchDescription(
                PythonLaunchDescriptionSource(
                    os.path.join(
                        get_package_share_directory("example_pubsub"),
                        "launch",
                        "phantom_ops_core_franka_launch.py",
                    )
                )
            ),
        ]
    )

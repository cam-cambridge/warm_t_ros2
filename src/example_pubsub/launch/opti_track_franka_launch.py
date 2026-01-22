import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import ExecuteProcess, GroupAction, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch_ros.actions import Node


def generate_launch_description():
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

    robot1_state_reverse_spoofer_node = Node(
        package="phantom_ops_retarget",
        executable="joint_state_reverse_spoofer",
        name="joint_state_reverse_spoofer1",
        output="screen",
        emulate_tty=True,
        remappings=[
            ("/NS_1/franka/joint_states", "/robot1/franka/joint_states"),
            ("/joint_states", "/robot1/spoofer/joint_states"),
        ],
    )

    robot2_state_reverse_spoofer_node = Node(
        package="phantom_ops_retarget",
        executable="joint_state_reverse_spoofer",
        name="joint_state_reverse_spoofer2",
        output="screen",
        emulate_tty=True,
        remappings=[
            ("/NS_1/franka/joint_states", "/robot2/franka/joint_states"),
            ("/joint_states", "/robot2/spoofer/joint_states"),
        ],
    )

    urdf = os.path.join(
        get_package_share_directory("panda_ros2_gazebo"),
        "description/models/panda/",
        "panda.urdf",
    )

    robot_state_publisher_nodes = []
    for ns in ["robot1", "robot2"]:
        robot_state_publisher_node = Node(
            package="robot_state_publisher",
            executable="robot_state_publisher",
            name=f"robot_state_publisher_{ns}",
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
                ("/{ns}/joint_states", f"/{ns}/spoofer/joint_states"),
            ],
        )
        robot_state_publisher_nodes.append(robot_state_publisher_node)

    return LaunchDescription(
        [
            # rosbag_play,
            opti_track_adaptor_node,
            world_to_opti_track_transform_publisher_node,
            robot1_to_left_arm_transform_node,
            robot2_to_right_arm_transform_node,
            robot1_state_reverse_spoofer_node,
            robot2_state_reverse_spoofer_node,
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

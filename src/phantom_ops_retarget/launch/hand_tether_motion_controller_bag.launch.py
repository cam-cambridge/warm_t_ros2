import math
import os
from pathlib import Path

from ament_index_python import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess
from launch.conditions import IfCondition, UnlessCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    bag_path = LaunchConfiguration("bag")
    loop_bag = LaunchConfiguration("loop")
    rate = LaunchConfiguration("rate")

    robot_ns = LaunchConfiguration("robot_ns")
    arm_topic_ns = LaunchConfiguration("arm_topic_ns")
    hand_side = LaunchConfiguration("hand_side")
    target_frame = LaunchConfiguration("target_frame")
    landmark_topic = LaunchConfiguration("landmark_topic")
    min_ee_height = LaunchConfiguration("min_ee_height")
    max_ee_height = LaunchConfiguration("max_ee_height")

    declare_bag = DeclareLaunchArgument(
        "bag",
        default_value="/does/not/exist/path/to/your/rosbag",
        description="Path to rosbag directory or mcap/sqlite file.",
    )
    declare_loop = DeclareLaunchArgument(
        "loop",
        default_value="true",
        description="Loop bag playback for repeated testing.",
    )
    declare_rate = DeclareLaunchArgument(
        "rate",
        default_value="1.0",
        description="rosbag playback rate.",
    )

    declare_robot_ns = DeclareLaunchArgument(
        "robot_ns",
        default_value="robot2",
        description="Robot namespace used by pose topic and robot tether topic.",
    )
    declare_arm_topic_ns = DeclareLaunchArgument(
        "arm_topic_ns",
        default_value="right_arm",
        description="Arm namespace used by tether target outputs.",
    )
    declare_hand_side = DeclareLaunchArgument(
        "hand_side",
        default_value="right",
        description="Hand side to track: left or right.",
    )
    declare_target_frame = DeclareLaunchArgument(
        "target_frame",
        default_value="right_arm/base_link",
        description="Frame where target tether points are published.",
    )
    declare_landmark_topic = DeclareLaunchArgument(
        "landmark_topic",
        default_value="/landmark_array",
        description="Input PoseArray landmarks topic.",
    )
    declare_min_ee_height = DeclareLaunchArgument(
        "min_ee_height",
        default_value="0.10",
        description="Minimum end-effector target height in target_frame.",
    )
    declare_max_ee_height = DeclareLaunchArgument(
        "max_ee_height",
        default_value="1.20",
        description="Maximum end-effector target height in target_frame.",
    )

    controller_node = Node(
        package="phantom_ops_retarget",
        executable="hand_tether_motion_controller",
        name="hand_tether_motion_controller",
        output="screen",
        parameters=[
            {
                "use_sim_time": False,
                "robot_ns": robot_ns,
                "arm_topic_ns": arm_topic_ns,
                "hand_side": hand_side,
                "target_frame": target_frame,
                "landmark_topic": landmark_topic,
                "min_ee_height": min_ee_height,
                "max_ee_height": max_ee_height,
            }
        ],
    )

    bag_play_with_loop = ExecuteProcess(
        cmd=[
            "ros2",
            "bag",
            "play",
            bag_path,
            "--clock",
            "--rate",
            rate,
            "--loop",
        ],
        condition=IfCondition(loop_bag),
        output="screen",
    )

    bag_play_no_loop = ExecuteProcess(
        cmd=[
            "ros2",
            "bag",
            "play",
            bag_path,
            "--clock",
            "--rate",
            rate,
        ],
        condition=UnlessCondition(loop_bag),
        output="screen",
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

    robot2_to_right_arm_transform_node = Node(
        package="example_pubsub",
        executable="dynamic_static_transform_publisher",
        name="robot2_to_right_arm_transform_node",
        parameters=[
            {
                "robot_frame": "robot2/world",
                "arm_frame": "right_arm/base_link",
                "arm_pose_topic": "/retarget_points_right",
                "eef_frame_name": "robotiq_140_robotiq_arg2f_base_link",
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

    ns = "robot2"
    robot_to_world = {
        "robot2": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    }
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

    urdf_path = os.path.join(
        get_package_share_directory("example_pubsub"),
        "resource/urdfs",
        "fr3_robotiq.urdf",
    )
    print(f"URDF path: {urdf_path}")
    with open(urdf_path, "r") as f:
        urdf = f.read()

    rotation = 90.0 / 180.0 * math.pi
    translation = 0.75
    robot_to_world = {
        "robot1": [0.0, -translation, 0.0, rotation, 0.0, 0.0],
        "robot2": [0.0, translation, 0.0, -rotation, 0.0, 0.0],
    }
    robot_state_publisher_nodes = []
    for ns in ["robot2"]:
        # Publish transforms for the linked joints of the Franka robot calculated from
        # the spoofer joint states. This node also publishes the robot description.
        # we use a panda model here for convenience.
        robot_state_publisher_node = Node(
            package="robot_state_publisher",
            executable="robot_state_publisher",
            name=f"{ns}_robot_state_publisher",
            output="screen",
            emulate_tty=True,
            parameters=[
                {
                    "robot_description": urdf,
                    "frame_prefix": f"{ns}/",
                }
            ],
            namespace=ns,
        )

        base_to_world_node = Node(
            package="tf2_ros",
            executable="static_transform_publisher",
            name="base_to_world_broadcaster",
            output="screen",
            emulate_tty=True,
            arguments=[
                str(0.0),
                str(0.0),
                str(0.0),
                str(0.0),
                str(0.0),
                str(0.0),
                f"{ns}/world",
                f"{ns}/base",
            ],
            namespace=ns,
        )

        robot_state_publisher_nodes.append(robot_state_publisher_node)
        robot_state_publisher_nodes.append(base_to_world_node)

    resource_dir = (
        Path(get_package_share_directory("virtual_model_controller")) / "resource"
    )
    fn = resource_dir / "ros2_real_robot_multithread.jl"
    config_file = resource_dir / "vmc_config_franka_irl.toml"
    urdf_path = os.path.join(
        get_package_share_directory("example_pubsub"),
        "resource/urdfs",
        "fr3_robotiq.urdf",
    )
    julia_nodes = []

    for namespace, robot_namespace in zip(["vmc2"], ["robot2"]):
        julia_process = ExecuteProcess(
            cmd=[
                "julia",
                str(fn),
                str(config_file),
                f"ros.node_name=vmc_ros2_node_{namespace}",
                f"ros.torque_command_topic=/{robot_namespace}/julia_torque_controller/external_torques",
                f"ros.joint_state_command_topic=/{namespace}/controller/target_joint_states",
                f"ros.joint_state_topic=/{robot_namespace}/franka/joint_states",
                f"ros.robot_tether_points_topic=/{robot_namespace}/tether_points",
                f"ros.target_position_topic=/right_arm/tether_points",
                f"urdf_path={urdf_path}",
            ],
            output="screen",
            emulate_tty=True,
        )
        julia_nodes.append(julia_process)

    d405_to_robotiq_transform_node = Node(
        package="tf2_ros",
        executable="static_transform_publisher",
        name="d405_to_robotiq_broadcaster",
        output="screen",
        emulate_tty=True,
        arguments=[
            str(0.05),
            str(0.0),
            str(0.05),
            str(90 / 180.0 * math.pi),
            str(0.0),
            str(0.0),
            "robot2/robotiq_140_robotiq_arg2f_base_link",
            "camera_d405_color_optical_frame",
        ],
    )

    return LaunchDescription(
        [
            declare_bag,
            declare_loop,
            declare_rate,
            declare_robot_ns,
            declare_arm_topic_ns,
            declare_hand_side,
            declare_target_frame,
            declare_landmark_topic,
            declare_min_ee_height,
            declare_max_ee_height,
            controller_node,
            bag_play_with_loop,
            bag_play_no_loop,
            opti_track_adaptor_node,
            robot2_to_right_arm_transform_node,
            robot_to_world_node,
            d405_to_robotiq_transform_node,
            *robot_state_publisher_nodes,
            *julia_nodes,
        ]
    )

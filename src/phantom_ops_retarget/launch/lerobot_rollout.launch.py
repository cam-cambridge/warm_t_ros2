from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    bag_path = LaunchConfiguration("bag")

    declare_bag = DeclareLaunchArgument(
        "bag",
        default_value=(
            "./recording_2026_05_21-13_09_44/" "recording_2026_05_21-13_09_44_0.mcap"
        ),
        description="Path to the rosbag (.mcap) file to play.",
    )

    rollout_node = Node(
        package="phantom_ops_retarget",
        executable="lerobot_rollout_node",
        name="lerobot_rollout_node",
        output="screen",
        parameters=[{"use_sim_time": True}],
    )

    ns = "robot2"
    base_to_robot_world_node = Node(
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
            f"base",
            f"{ns}/world",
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
            f"base",
            f"world",
        ],
        namespace=ns,
    )

    robot_base_to_world_node = Node(
        package="tf2_ros",
        executable="static_transform_publisher",
        name="robot_base_to_world_broadcaster",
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

    bag_play = ExecuteProcess(
        cmd=[
            "ros2",
            "bag",
            "play",
            bag_path,
            "--storage",
            "mcap",
            "--loop",
            "--clock",
        ],
        output="screen",
    )

    return LaunchDescription(
        [
            declare_bag,
            rollout_node,
            base_to_world_node,
            robot_base_to_world_node,
            base_to_robot_world_node,
            bag_play,
        ]
    )

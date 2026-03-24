import os
from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import ExecuteProcess, IncludeLaunchDescription
from launch.launch_description_sources import FrontendLaunchDescriptionSource
from launch_ros.actions import Node


def generate_launch_description():
    broadcaster_node = Node(
        package="example_pubsub",
        executable="broadcaster",
        name="broadcaster",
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
        remappings=[
            ("robot1/tether_points", "vmc1/robot/tether_points"),
            ("robot2/tether_points", "vmc2/robot/tether_points"),
            ("left_arm/tether_points", "vmc1/arm/tether_points"),
            ("right_arm/tether_points", "vmc2/arm/tether_points"),
        ],
    )

    # fn = 'src/virtual_model_controller/resource/ros2_working_example.jl'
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

    for namespace, robot_namespace in zip(["vmc1", "vmc2"], ["robot1", "robot2"]):
        julia_process = ExecuteProcess(
            cmd=[
                "julia",
                str(fn),
                str(config_file),
                f"ros.node_name=vmc_ros2_node_{namespace}",
                f"ros.torque_command_topic=/{robot_namespace}/julia_torque_controller/external_torques",
                f"ros.joint_state_command_topic=/{namespace}/controller/target_joint_states",
                f"ros.joint_state_topic=/robot{namespace[-1]}/franka/joint_states",
                f"ros.robot_tether_points_topic=/{namespace}/robot/tether_points",
                f"ros.target_position_topic=/{namespace}/arm/tether_points",
                f"urdf_path={urdf_path}",
            ],
            output="screen",
            emulate_tty=True,
        )

        julia_nodes.append(julia_process)

    return LaunchDescription(
        [
            broadcaster_node,
            *julia_nodes,
            filter_node,
            retarget_node,
            Node(
                package="foxglove_bridge",
                executable="foxglove_bridge",
                output="screen",
                arguments=["--ros-args", "--log-level", "fatal"],
                parameters=[
                    {
                        "port": 8765,
                        "send_buffer_limit": 10000000,
                    }
                ],
            ),
        ]
    )

import math
import os
from pathlib import Path

from ament_index_python import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration, PythonExpression
from launch_ros.actions import Node


def generate_launch_description():
    bag_path = LaunchConfiguration("bag")
    lerobot_dataset_path = LaunchConfiguration("lerobot_dataset_path")
    action_mode = LaunchConfiguration("action_mode")
    controller_type = LaunchConfiguration("controller_type")

    declare_bag = DeclareLaunchArgument(
        "bag",
        default_value=("/does/not/exist/path/to/your/bag.mcap"),
        description="Path to the rosbag (.mcap) file to play.",
    )

    declare_lerobot_dataset_path = DeclareLaunchArgument(
        "lerobot_dataset_path",
        default_value="",
        description=(
            "Path to a LeRobot dataset directory containing "
            "first_episode_frames.json"
        ),
    )

    declare_action_mode = DeclareLaunchArgument(
        "action_mode",
        default_value="delta_chain",
        description=(
            "Action processing mode for lerobot_rollout_node: "
            "delta_chain, relative, or absolute"
        ),
    )

    declare_controller_type = DeclareLaunchArgument(
        "controller_type",
        default_value="ee_motion",
        description=("Controller to run: ee_motion or moveit"),
    )

    web_server_node = Node(
        package="example_pubsub",
        executable="broadcaster",
        name="web_server_node",
        output="screen",
    )

    rollout_node = Node(
        package="phantom_ops_retarget",
        executable="lerobot_rollout_node",
        name="lerobot_rollout_node",
        output="screen",
        parameters=[
            {
                "lerobot_dataset_path": lerobot_dataset_path,
                "action_mode": action_mode,
            }
        ],
    )

    ee_motion_controller_node = Node(
        package="phantom_ops_retarget",
        executable="ee_motion_controller",
        name="ee_motion_controller",
        output="screen",
        condition=IfCondition(
            PythonExpression(["'", controller_type, "' == 'ee_motion'"])
        ),
        remappings=[
            ("right_arm/tether_points", "/vmc2/arm/tether_points"),
            ("robot2/tether_points", "/vmc2/robot/tether_points"),
            ("/lerobot/gripper_command", "/hand/finger_distance"),
        ],
    )

    moveit_ee_controller_node = Node(
        package="phantom_ops_retarget",
        executable="moveit_ee_controller",
        name="moveit_ee_controller",
        output="screen",
        condition=IfCondition(
            PythonExpression(["'", controller_type, "' == 'moveit'"])
        ),
        remappings=[
            ("/lerobot/gripper_command", "/hand/finger_distance"),
        ],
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
        robot_state_publisher_nodes.append(robot_to_world_node)
        robot_state_publisher_nodes.append(base_to_world_node)

    base_to_robot2_base_node = Node(
        package="tf2_ros",
        executable="static_transform_publisher",
        name="base_to_robot2_base_broadcaster",
        output="screen",
        emulate_tty=True,
        arguments=[
            str(0.0),
            str(0.0),
            str(0.0),
            str(0.0),
            str(0.0),
            str(0.0),
            f"robot2/base",
            f"base",
        ],
        namespace="robot2",
    )
    robot_state_publisher_nodes.append(base_to_robot2_base_node)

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
            "--rate=0.1",
            "--topics",
            "/in_hand_camera/image_raw/compressed",
            "/third_person_camera/image_raw/compressed",
            "/robot2/franka_robot_state_broadcaster/current_pose",
            "/robot2/franka/joint_states",
            "/robot2/joint_states",
            "/gripper/current_distance",
        ],
        output="screen",
    )

    resource_dir = (
        Path(get_package_share_directory("virtual_model_controller")) / "resource"
    )
    fn = resource_dir / "ros2_real_robot_with_integral.jl"
    # fn = resource_dir / "ros2_real_robot_multithread.jl"
    config_file = resource_dir / "vmc_config_franka_irl_autonomy.toml"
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
            web_server_node,
            declare_bag,
            declare_lerobot_dataset_path,
            declare_action_mode,
            declare_controller_type,
            rollout_node,
            ee_motion_controller_node,
            moveit_ee_controller_node,
            *robot_state_publisher_nodes,
            *julia_nodes,
            bag_play,
        ]
    )

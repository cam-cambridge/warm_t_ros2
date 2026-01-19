import math
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.conditions import IfCondition
from launch.substitutions import Command, LaunchConfiguration, PythonExpression
from launch_ros.actions import Node


def make_sim_node(context):
    sim_control_mode = LaunchConfiguration("sim_control_mode").perform(context)
    env_name = LaunchConfiguration("env_name").perform(context)

    remapping = []
    if sim_control_mode == "pd_joint_pos":
        remapping = [
            ("/robot1/position_command", "/vmc1/controller/target_joint_states"),
            ("/robot2/position_command", "/vmc2/controller/target_joint_states"),
        ]
    elif sim_control_mode == "pd_joint_vel":
        remapping = [
            (
                "/robot1/joint_torque_command",
                "/vmc1/controller/target_torques",
            ),
            (
                "/robot2/joint_torque_command",
                "/vmc2/controller/target_torques",
            ),
        ]

    node_list = []
    sim_node = Node(
        package="maniskill_sim",
        executable="maniskill_node",
        name="simulator",
        output="screen",
        emulate_tty=True,
        remappings=remapping,
        parameters=[{"control_mode": sim_control_mode}, {"env_name": env_name}],
    )
    node_list.append(sim_node)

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
    spoofer_topics = {
        "robot1": ("joint_states", "/vmc1/robot/joint_states"),
        "robot2": ("joint_states", "/vmc2/robot/joint_states"),
    }
    for ns in ["robot1", "robot2"]:
        joint_state_spoofer_node = Node(
            package="phantom_ops_retarget",
            executable="joint_state_spoofer",
            name="joint_state_spoofer",
            output="screen",
            emulate_tty=True,
            namespace=ns,
            parameters=[
                {
                    "source_topic": spoofer_topics[ns][0],
                    "target_topic": spoofer_topics[ns][1],
                }
            ],
        )

        state_publisher_node = Node(
            package="robot_state_publisher",
            executable="robot_state_publisher",
            name="robot_state_publisher",
            output="screen",
            emulate_tty=True,
            parameters=[
                {
                    "robot_description": Command(["xacro ", urdf]),
                    "frame_prefix": f"{ns}/",
                }
            ],
            namespace=ns,
        )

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

        node_list.append(joint_state_spoofer_node)
        node_list.append(state_publisher_node)
        node_list.append(robot_to_world_node)

    return node_list


def generate_launch_description():
    declare_sim_control_mode = DeclareLaunchArgument(
        "sim_control_mode",
        default_value="pd_joint_pos",
        description="Control mode for the ManiSkill simulator",
    )
    declare_env_name = DeclareLaunchArgument(
        "env_name",
        default_value="PickCube-v1",
        description="Name of the ManiSkill task to load",
    )

    return LaunchDescription(
        [
            declare_sim_control_mode,
            declare_env_name,
            OpaqueFunction(function=make_sim_node),
        ]
    )

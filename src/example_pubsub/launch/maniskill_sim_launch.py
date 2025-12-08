from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration, PythonExpression
from launch_ros.actions import Node


def make_sim_node(context):
    sim_control_mode = LaunchConfiguration("sim_control_mode").perform(context)

    remapping = []
    if sim_control_mode == "pd_joint_pos":
        remapping = [
            ('/position_command', '/NS_1/julia_position_controller/joint_states'),
        ]
    elif sim_control_mode == "pd_joint_vel":
        remapping = [
            ('/joint_torque_command', '/NS_1/julia_torque_controller/external_torques'),
        ]

    sim_node = Node(
        package='maniskill_sim',
        executable='maniskill_node',
        name='simulator',
        output='screen',
        emulate_tty=True,
        remappings=remapping,
        parameters=[{
            'control_mode': sim_control_mode
        }]
    )
    return [sim_node]

def generate_launch_description():
    declare_sim_control_mode = DeclareLaunchArgument(
        "sim_control_mode",
        default_value="pd_joint_pos",
        description="Control mode for the ManiSkill simulator"
    )

    return LaunchDescription([
        declare_sim_control_mode,
        OpaqueFunction(function=make_sim_node),
    ])

"""Launch the dual-arm virtual model controllers for simulation."""

from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import ExecuteProcess


def generate_launch_description():
    resource_dir = Path(get_package_share_directory("virtual_model_controller")) / "resource"
    script = resource_dir / "ros2_real_robot_multithread.jl"
    config = resource_dir / "vmc_config_sim.toml"
    urdf = resource_dir / "franka_description" / "urdfs" / "fr3_franka_hand_2.urdf"

    controllers = []
    for vmc_namespace, robot_namespace in (("vmc1", "robot1"), ("vmc2", "robot2")):
        controllers.append(
            ExecuteProcess(
                cmd=[
                    "julia",
                    str(script),
                    str(config),
                    f"ros.node_name=vmc_ros2_node_{vmc_namespace}",
                    f"ros.torque_command_topic=/{robot_namespace}/julia_torque_controller/external_torques",
                    f"ros.joint_state_command_topic=/{vmc_namespace}/controller/target_joint_states",
                    f"ros.joint_state_topic=/{robot_namespace}/franka/joint_states",
                    f"ros.robot_tether_points_topic=/{vmc_namespace}/robot/tether_points",
                    f"ros.target_position_topic=/{vmc_namespace}/arm/tether_points",
                    f"urdf_path={urdf}",
                    "use_position_control=true",
                ],
                output="screen",
                emulate_tty=True,
            )
        )

    return LaunchDescription(controllers)
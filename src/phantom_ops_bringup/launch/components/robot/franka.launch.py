"""Launch two namespaced Franka FR3 hardware stacks."""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration

from phantom_ops_bringup.launch_utils import include_launch


def generate_launch_description():
    robot1_ip = LaunchConfiguration("robot1_ip")
    robot2_ip = LaunchConfiguration("robot2_ip")
    use_fake_hardware = LaunchConfiguration("use_fake_hardware")

    common_arguments = {
        "arm_id": "fr3",
        "load_gripper": "false",
        "use_fake_hardware": use_fake_hardware,
    }

    return LaunchDescription(
        [
            DeclareLaunchArgument(
                "robot1_ip",
                default_value="172.16.0.3",
                description="Hostname or IP address for robot1.",
            ),
            DeclareLaunchArgument(
                "robot2_ip",
                default_value="172.16.0.4",
                description="Hostname or IP address for robot2.",
            ),
            DeclareLaunchArgument(
                "use_fake_hardware",
                default_value="false",
                description="Run Franka hardware stacks against fake hardware.",
            ),
            include_launch(
                "franka_bringup",
                "launch/franka.launch.py",
                common_arguments | {"namespace": "robot1", "robot_ip": robot1_ip},
            ),
            include_launch(
                "franka_bringup",
                "launch/franka.launch.py",
                common_arguments | {"namespace": "robot2", "robot_ip": robot2_ip},
            ),
        ]
    )
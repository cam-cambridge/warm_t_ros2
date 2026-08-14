"""Launch the supported MuJoCo Franka simulation robot source."""

from launch import LaunchDescription

from phantom_ops_bringup.launch_utils import include_launch


def generate_launch_description():
    return LaunchDescription(
        [include_launch("mujoco_sim", "launch/mujoco_sim_franka_launch.py")]
    )
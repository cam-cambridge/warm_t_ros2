"""Run OptiTrack-driven retargeting in MuJoCo."""

from launch import LaunchDescription

from phantom_ops_bringup.launch_utils import include_launch


def generate_launch_description():
    return LaunchDescription(
        [
            include_launch("phantom_ops_bringup", "launch/components/human_pose/optitrack.launch.py"),
            include_launch("phantom_ops_bringup", "launch/components/robot/simulation/mujoco.launch.py"),
            include_launch("phantom_ops_bringup", "launch/components/retargeting/core.launch.py"),
            include_launch("phantom_ops_bringup", "launch/components/retargeting/vmc_sim.launch.py"),
        ]
    )
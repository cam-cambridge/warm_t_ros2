"""Run the retained MediaPipe and ManiSkill experiment stack."""

from launch import LaunchDescription

from phantom_ops_bringup.launch_utils import include_launch


def generate_launch_description():
    return LaunchDescription(
        [
            include_launch("phantom_ops_bringup", "launch/components/human_pose/legacy/mediapipe.launch.py"),
            include_launch("phantom_ops_bringup", "launch/components/robot/simulation/legacy_maniskill.launch.py"),
            include_launch("phantom_ops_bringup", "launch/components/retargeting/core.launch.py"),
            include_launch("phantom_ops_bringup", "launch/components/retargeting/vmc_sim.launch.py"),
        ]
    )
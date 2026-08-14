"""Replay a rosbag as a robot-data source."""

import shlex

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, OpaqueFunction
from launch.conditions import IfCondition, UnlessCondition
from launch.substitutions import LaunchConfiguration


def create_playback_actions(context):
    bag = LaunchConfiguration("bag")
    loop = LaunchConfiguration("loop")
    rate = LaunchConfiguration("rate")
    topics = shlex.split(LaunchConfiguration("topics").perform(context))
    publish_clock = LaunchConfiguration("publish_clock").perform(context).lower()

    playback_command = ["ros2", "bag", "play", bag, "--rate", rate]
    if publish_clock in ("1", "true"):
        playback_command.append("--clock")
    if topics:
        playback_command.extend(["--topics", *topics])

    return [
        ExecuteProcess(
            cmd=playback_command + ["--loop"],
            condition=IfCondition(loop),
            output="screen",
        ),
        ExecuteProcess(
            cmd=playback_command,
            condition=UnlessCondition(loop),
            output="screen",
        ),
    ]


def generate_launch_description():
    return LaunchDescription(
        [
            DeclareLaunchArgument(
                "bag",
                description="Path to the rosbag containing robot data.",
            ),
            DeclareLaunchArgument(
                "loop",
                default_value="true",
                description="Loop rosbag playback.",
            ),
            DeclareLaunchArgument(
                "rate",
                default_value="1.0",
                description="Rosbag playback rate.",
            ),
            DeclareLaunchArgument(
                "topics",
                default_value="",
                description="Whitespace-separated topic names to replay; empty replays all topics.",
            ),
            DeclareLaunchArgument(
                "publish_clock",
                default_value="true",
                description="Publish rosbag playback time on /clock.",
            ),
            OpaqueFunction(function=create_playback_actions),
        ]
    )

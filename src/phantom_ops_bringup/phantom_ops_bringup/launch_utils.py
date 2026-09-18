"""Helpers shared by Phantom OPS bringup launch files."""

from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch.actions import IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource


def include_launch(package_name, relative_path, launch_arguments=None, condition=None):
    """Include a Python launch file installed by a ROS package."""
    launch_path = Path(get_package_share_directory(package_name)) / relative_path
    return IncludeLaunchDescription(
        PythonLaunchDescriptionSource(str(launch_path)),
        launch_arguments=(launch_arguments or {}).items(),
        condition=condition,
    )

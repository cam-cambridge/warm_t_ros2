# Copyright 2024 mujoco_sim contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Launch the MuJoCo simulation node."""

import os

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description() -> LaunchDescription:
    """Generate the launch description."""
    model_path_arg = DeclareLaunchArgument(
        "model_path",
        description="Absolute path to the MuJoCo XML model file (MJCF or URDF).",
    )

    # Fall back to EGL for offscreen rendering when no display/GPU is available.
    mujoco_gl = os.environ.get("MUJOCO_GL", "egl")

    sim_node = Node(
        package="mujoco_sim",
        executable="mujoco_sim_node",
        name="mujoco_sim",
        parameters=[{"model_path": LaunchConfiguration("model_path")}],
        additional_env={"MUJOCO_GL": mujoco_gl},
        output="screen",
    )

    return LaunchDescription([model_path_arg, sim_node])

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

import math
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import Command, LaunchConfiguration, PythonExpression
from launch_ros.actions import Node


def generate_launch_description() -> LaunchDescription:
    """Generate the launch description."""
    model_path = (
        "/workspaces/vscode_ros2_workspace/src/mujoco_menagerie/franka_fr3/scene.xml"
    )

    # Fall back to EGL for offscreen rendering when no display/GPU is available.
    mujoco_gl = os.environ.get("MUJOCO_GL", "egl")

    sim_node = Node(
        package="mujoco_sim",
        executable="mujoco_sim_node",
        name="mujoco_sim",
        parameters=[{"model_path": model_path}],
        additional_env={"MUJOCO_GL": mujoco_gl},
        output="screen",
        remappings=[
            ("/joint_states", "/robot1/joint_states"),
            ("/mujoco/render", "/camera/image_raw"),
            ("/joint_commands", "/vmc1/controller/target_joint_states"),
        ],
    )

    node_list = []

    urdf_path = os.path.join(
        get_package_share_directory("example_pubsub"),
        "resource/urdfs",
        "fr3_franka_hand.urdf",
    )
    print(f"URDF path: {urdf_path}")
    with open(urdf_path, "r") as f:
        urdf = f.read()

    rotation = 90.0 / 180.0 * math.pi
    translation = 0.75
    robot_to_world = {
        "robot1": [0.0, -translation, 0.0, rotation, 0.0, 0.0],
        "robot2": [0.0, translation, 0.0, -rotation, 0.0, 0.0],
    }
    for ns in ["robot1", "robot2"]:
        state_publisher_node = Node(
            package="robot_state_publisher",
            executable="robot_state_publisher",
            name="robot_state_publisher",
            output="screen",
            emulate_tty=True,
            parameters=[
                {
                    "robot_description": urdf,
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
                f"{ns}/base",
            ],
            namespace=ns,
        )

        base_to_world_node = Node(
            package="tf2_ros",
            executable="static_transform_publisher",
            name="base_to_world_broadcaster",
            output="screen",
            emulate_tty=True,
            arguments=[
                str(0.0),
                str(0.0),
                str(0.0),
                str(0.0),
                str(0.0),
                str(0.0),
                f"{ns}/base",
                f"{ns}/world",
            ],
            namespace=ns,
        )

        node_list.append(state_publisher_node)
        node_list.append(robot_to_world_node)
        node_list.append(base_to_world_node)

    return LaunchDescription([sim_node] + node_list)

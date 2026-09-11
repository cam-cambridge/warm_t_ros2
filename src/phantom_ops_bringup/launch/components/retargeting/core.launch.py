"""Launch source-independent landmark filtering and retargeting."""

import shlex

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def _split_list_argument(context, name):
    value = LaunchConfiguration(name).perform(context).strip()
    return shlex.split(value) if value else []


def _launch_setup(context, *args, **kwargs):
    start_receiver = LaunchConfiguration("start_receiver").perform(context).lower()
    robot_description_topic = LaunchConfiguration("robot_description_topic").perform(
        context
    )
    hip_to_shoulder_interpolation_ratio = float(
        LaunchConfiguration("hip_to_shoulder_interpolation_ratio").perform(context)
    )
    eef_tether_point_lever_distance = float(
        LaunchConfiguration("eef_tether_point_lever_distance").perform(context)
    )
    eef_offset_vector_left = [
        float(value)
        for value in shlex.split(
            LaunchConfiguration("eef_offset_vector_left").perform(context)
        )
    ]
    eef_offset_vector_right = [
        float(value)
        for value in shlex.split(
            LaunchConfiguration("eef_offset_vector_right").perform(context)
        )
    ]
    eef_frame_y_vector_left = [
        float(value)
        for value in shlex.split(
            LaunchConfiguration("eef_frame_y_vector_left").perform(context)
        )
    ]
    eef_frame_y_vector_right = [
        float(value)
        for value in shlex.split(
            LaunchConfiguration("eef_frame_y_vector_right").perform(context)
        )
    ]
    use_sim_time = LaunchConfiguration("use_sim_time").perform(context).lower()
    namespace_left = LaunchConfiguration("namespace_left").perform(context)
    namespace_right = LaunchConfiguration("namespace_right").perform(context)
    link_names_left = _split_list_argument(context, "link_names_left")
    link_names_right = _split_list_argument(context, "link_names_right")
    end_effector_frame_left = LaunchConfiguration("end_effector_frame_left").perform(
        context
    )
    end_effector_frame_right = LaunchConfiguration("end_effector_frame_right").perform(
        context
    )

    node_list = [
        Node(
            package="example_pubsub",
            executable="broadcaster",
            name="broadcaster",
            output="screen",
            emulate_tty=True,
        ),
        Node(
            package="phantom_ops_retarget",
            executable="landmark_filtering_node",
            name="landmark_filter_node",
            output="screen",
            emulate_tty=True,
        ),
        Node(
            package="phantom_ops_retarget",
            executable="phantom_ops_retarget_node",
            name="phantom_ops_retarget_node",
            output="screen",
            emulate_tty=True,
            parameters=[
                {"robot_description_topic": robot_description_topic},
                {
                    "hip_to_shoulder_interpolation_ratio": hip_to_shoulder_interpolation_ratio,
                    "eef_tether_point_lever_distance": eef_tether_point_lever_distance,
                    "eef_offset_vector_left": eef_offset_vector_left,
                    "eef_offset_vector_right": eef_offset_vector_right,
                    "eef_frame_y_vector_left": eef_frame_y_vector_left,
                    "eef_frame_y_vector_right": eef_frame_y_vector_right,
                    "namespace_left": namespace_left,
                    "namespace_right": namespace_right,
                    "link_names_left": link_names_left,
                    "link_names_right": link_names_right,
                    "end_effector_frame_left": end_effector_frame_left,
                    "end_effector_frame_right": end_effector_frame_right,
                    "use_sim_time": use_sim_time in ("1", "true", "yes"),
                },
            ],
            remappings=[
                ("robot1/tether_points", "vmc1/robot/tether_points"),
                ("robot2/tether_points", "vmc2/robot/tether_points"),
                ("left_arm/tether_points", "vmc1/arm/tether_points"),
                ("right_arm/tether_points", "vmc2/arm/tether_points"),
            ],
        ),
    ]

    if start_receiver in ("1", "true", "yes"):
        node_list.insert(
            1,
            Node(
                package="example_pubsub",
                executable="receiver",
                name="receiver",
                output="screen",
                emulate_tty=True,
            ),
        )

    return node_list


def generate_launch_description():
    return LaunchDescription(
        [
            DeclareLaunchArgument(
                "start_receiver",
                default_value="false",
                description="Start the legacy landmark receiver node.",
            ),
            DeclareLaunchArgument(
                "robot_description_topic",
                default_value="robot1/robot_description",
                description="Topic supplying the target robot URDF.",
            ),
            DeclareLaunchArgument(
                "hip_to_shoulder_interpolation_ratio",
                default_value="0.5",
                description="Ratio for shifting the hip landmark toward the shoulder.",
            ),
            DeclareLaunchArgument(
                "eef_tether_point_lever_distance",
                default_value="0.1",
                description="Distance used to offset tether points from the end effector.",
            ),
            DeclareLaunchArgument(
                "eef_offset_vector_left",
                default_value="0.0 0.0 0.1",
                description="Per-side offset vector for the left end-effector tether points.",
            ),
            DeclareLaunchArgument(
                "eef_offset_vector_right",
                default_value="0.0 0.0 0.1",
                description="Per-side offset vector for the right end-effector tether points.",
            ),
            DeclareLaunchArgument(
                "eef_frame_y_vector_left",
                default_value="-1.0 0.0 0.0",
                description="Per-side y-axis direction for the left end-effector tether points.",
            ),
            DeclareLaunchArgument(
                "eef_frame_y_vector_right",
                default_value="1.0 0.0 0.0",
                description="Per-side y-axis direction for the right end-effector tether points.",
            ),
            DeclareLaunchArgument(
                "use_sim_time",
                default_value="false",
                description="Use the /clock topic for TF lookups.",
            ),
            DeclareLaunchArgument(
                "namespace_left",
                default_value="robot1",
                description="TF namespace used by the left arm.",
            ),
            DeclareLaunchArgument(
                "namespace_right",
                default_value="robot2",
                description="TF namespace used by the right arm.",
            ),
            DeclareLaunchArgument(
                "link_names_left",
                default_value="",
                description="Whitespace-separated link names for the left arm.",
            ),
            DeclareLaunchArgument(
                "link_names_right",
                default_value="",
                description="Whitespace-separated link names for the right arm.",
            ),
            DeclareLaunchArgument(
                "end_effector_frame_left",
                default_value="",
                description="End-effector frame for the left arm.",
            ),
            DeclareLaunchArgument(
                "end_effector_frame_right",
                default_value="",
                description="End-effector frame for the right arm.",
            ),
            OpaqueFunction(function=_launch_setup),
        ]
    )

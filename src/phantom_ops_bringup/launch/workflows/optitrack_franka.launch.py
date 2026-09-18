"""Run OptiTrack-driven retargeting against two Franka robots."""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

from phantom_ops_bringup.launch_utils import include_launch


def generate_launch_description():
    return LaunchDescription(
        [
            DeclareLaunchArgument(
                "human_bag",
                default_value="data/opti_upper_body_test_1",
                description="Path to the OptiTrack human-pose rosbag.",
            ),
            DeclareLaunchArgument("loop", default_value="true"),
            DeclareLaunchArgument("rate", default_value="1.0"),
            DeclareLaunchArgument(
                "use_sim_time",
                default_value="false",
                description="Use the /clock topic for robot state and retargeting.",
            ),
            DeclareLaunchArgument(
                "publish_clock",
                default_value="false",
                description="Publish rosbag playback time on /clock.",
            ),
            DeclareLaunchArgument(
                "human_topics",
                default_value="/rigid_bodies",
                description="Whitespace-separated human-bag topics to replay.",
            ),
            include_launch(
                "phantom_ops_bringup",
                "launch/components/robot/rosbag.launch.py",
                {
                    "bag": LaunchConfiguration("human_bag"),
                    "loop": LaunchConfiguration("loop"),
                    "rate": LaunchConfiguration("rate"),
                    "topics": LaunchConfiguration("human_topics"),
                    "publish_clock": LaunchConfiguration("publish_clock"),
                },
            ),
            DeclareLaunchArgument("robot1_ip", default_value="172.16.0.3"),
            DeclareLaunchArgument("robot2_ip", default_value="172.16.0.4"),
            DeclareLaunchArgument("use_fake_hardware", default_value="false"),
            include_launch(
                "phantom_ops_bringup",
                "launch/components/human_pose/optitrack.launch.py",
            ),
            include_launch(
                "phantom_ops_bringup",
                "launch/components/robot/franka.launch.py",
                {
                    "robot1_ip": LaunchConfiguration("robot1_ip"),
                    "robot2_ip": LaunchConfiguration("robot2_ip"),
                    "use_fake_hardware": LaunchConfiguration("use_fake_hardware"),
                },
            ),
            include_launch(
                "phantom_ops_bringup",
                "launch/components/retargeting/core.launch.py",
                {
                    "robot_description_topic": "/robot2/robot_description",
                    "hip_to_shoulder_interpolation_ratio": "0.5",
                    "namespace_left": "robot1",
                    "namespace_right": "robot2",
                    "link_names_left": "fr3_link0 fr3_link1 fr3_link2 fr3_link3 fr3_link4 fr3_link5 fr3_link6 fr3_link7 fr3_link8",
                    "link_names_right": "fr3_link0 fr3_link1 fr3_link2 fr3_link3 fr3_link4 fr3_link5 fr3_link6 fr3_link7 fr3_link8",
                    "end_effector_frame_left": "robotiq_140_robotiq_arg2f_base_link",
                    "end_effector_frame_right": "robotiq_140_robotiq_arg2f_base_link",
                    "eef_tether_point_lever_distance": "0.3",
                    "eef_offset_vector_left": "0.0 0.0 0.1",
                    "eef_offset_vector_right": "0.0 0.0 0.1",
                    "eef_frame_y_vector_left": "-1.0 0.0 0.0",
                    "eef_frame_y_vector_right": "-1.0 0.0 0.0",
                },
            ),
            Node(
                package="example_pubsub",
                executable="rosbag_recorder",
                name="rosbag_recorder",
                output="screen",
            ),
        ]
    )

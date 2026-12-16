"""Run OptiTrack- or FreeMoCap-driven retargeting against two Franka robots using MuJoCo-VMC."""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration, PythonExpression
from launch_ros.actions import Node

from phantom_ops_bringup.launch_utils import include_launch


def generate_launch_description():
    mocap_source = LaunchConfiguration("mocap_source")
    human_bag = LaunchConfiguration("human_bag")
    # human_bag doubles as a rosbag path; if it exists on disk, replay it instead of a live adapter.
    human_bag_exists = PythonExpression(
        ["__import__('os').path.exists('", human_bag, "')"]
    )
    is_optitrack = PythonExpression(
        ["'", mocap_source, "' == 'optitrack' and not (", human_bag_exists, ")"]
    )
    is_freemocap = PythonExpression(
        ["'", mocap_source, "' == 'freemocap' and not (", human_bag_exists, ")"]
    )

    return LaunchDescription(
        [
            DeclareLaunchArgument(
                "mocap_source",
                default_value="optitrack",
                description="Live human motion-capture source: 'optitrack' or 'freemocap'. Ignored if human_bag exists on disk.",
            ),
            DeclareLaunchArgument(
                "human_bag",
                default_value="path/not/exist",
                description="Path to a human-pose rosbag. If this path exists on disk, it is replayed instead of a live mocap_source adapter.",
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
                description="Whitespace-separated human-bag topics to replay (only used when human_bag exists on disk).",
            ),
            DeclareLaunchArgument(
                "mujoco_vmc_python",
                default_value="python3",
                description="Python interpreter with mujoco-vmc and rclpy installed.",
            ),
            DeclareLaunchArgument(
                "use_diagnostic_torque",
                default_value="false",
                description="Publish MuJoCo-VMC torque output to a diagnostic topic instead of the real controller command topic.",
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
                condition=IfCondition(human_bag_exists),
            ),
            DeclareLaunchArgument("robot1_ip", default_value="172.16.0.3"),
            DeclareLaunchArgument("robot2_ip", default_value="172.16.0.4"),
            DeclareLaunchArgument("use_fake_hardware", default_value="false"),
            include_launch(
                "phantom_ops_bringup",
                "launch/components/human_pose/optitrack.launch.py",
                condition=IfCondition(is_optitrack),
            ),
            include_launch(
                "phantom_ops_bringup",
                "launch/components/human_pose/freemocap.launch.py",
                condition=IfCondition(is_freemocap),
            ),
            include_launch(
                "phantom_ops_bringup",
                "launch/components/robot/franka_mujoco_vmc.launch.py",
                {
                    "robot1_ip": LaunchConfiguration("robot1_ip"),
                    "robot2_ip": LaunchConfiguration("robot2_ip"),
                    "use_fake_hardware": LaunchConfiguration("use_fake_hardware"),
                    "use_diagnostic_torque": LaunchConfiguration(
                        "use_diagnostic_torque"
                    ),
                    "mujoco_vmc_python": LaunchConfiguration("mujoco_vmc_python"),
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

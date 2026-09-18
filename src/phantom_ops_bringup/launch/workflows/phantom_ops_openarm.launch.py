"""Run OptiTrack- or FreeMoCap-driven retargeting against a bimanual OpenArm robot."""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration, PythonExpression

from phantom_ops_bringup.launch_utils import include_launch

# OpenArm v2.0 bimanual link chain (base -> tip) for each arm, used for arm-length/FK sampling.
_OPENARM_V20_LEFT_LINKS = (
    "openarm_body_link0 openarm_left_base_link openarm_left_link1 openarm_left_link2 openarm_left_link3 "
    "openarm_left_link4 openarm_left_link5 openarm_left_link6 openarm_left_ee_base_link"
)
_OPENARM_V20_RIGHT_LINKS = (
    "openarm_body_link0 openarm_right_base_link openarm_right_link1 openarm_right_link2 openarm_right_link3 "
    "openarm_right_link4 openarm_right_link5 openarm_right_link6 openarm_right_ee_base_link"
)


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
            DeclareLaunchArgument("arm_type", default_value="openarm_v2.0"),
            DeclareLaunchArgument("use_fake_hardware", default_value="true"),
            DeclareLaunchArgument(
                "robot_controller", default_value="joint_trajectory_controller"
            ),
            DeclareLaunchArgument("right_can_interface", default_value="can0"),
            DeclareLaunchArgument("left_can_interface", default_value="can1"),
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
                "launch/components/robot/openarm.launch.py",
                {
                    "arm_type": LaunchConfiguration("arm_type"),
                    "use_fake_hardware": LaunchConfiguration("use_fake_hardware"),
                    "robot_controller": LaunchConfiguration("robot_controller"),
                    "right_can_interface": LaunchConfiguration("right_can_interface"),
                    "left_can_interface": LaunchConfiguration("left_can_interface"),
                },
            ),
            include_launch(
                "phantom_ops_bringup",
                "launch/components/retargeting/core.launch.py",
                {
                    "robot_description_topic": "/robot_description",
                    "hip_to_shoulder_interpolation_ratio": "0.5",
                    # OpenArm is a single bimanual robot: both arms share one TF tree, no namespace.
                    "namespace_left": "",
                    "namespace_right": "",
                    "link_names_left": _OPENARM_V20_LEFT_LINKS,
                    "link_names_right": _OPENARM_V20_RIGHT_LINKS,
                    "end_effector_frame_left": "openarm_left_ee_base_link",
                    "end_effector_frame_right": "openarm_right_ee_base_link",
                    "eef_tether_point_lever_distance": "0.3",
                    "eef_offset_vector_left": "0.0 0.0 0.1",
                    "eef_offset_vector_right": "0.0 0.0 0.1",
                    "eef_frame_y_vector_left": "-1.0 0.0 0.0",
                    "eef_frame_y_vector_right": "-1.0 0.0 0.0",
                },
            ),
        ]
    )

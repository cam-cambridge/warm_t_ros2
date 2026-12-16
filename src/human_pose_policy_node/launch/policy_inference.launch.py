"""Launch file for the Human Pose Diffusion Policy inference node."""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    return LaunchDescription(
        [
            DeclareLaunchArgument(
                "policy_ckpt",
                default_value="",
                description="Path to HumanPoseDiffusionPolicy checkpoint (.pt).",
            ),
            DeclareLaunchArgument(
                "vae_decoder_ckpt",
                default_value="",
                description="Optional path to VAE decoder.pt or its directory.",
            ),
            DeclareLaunchArgument(
                "use_vae_decoder",
                default_value="auto",
                description="auto|true|false.",
            ),
            DeclareLaunchArgument(
                "cam0_topic",
                default_value="/in_hand_camera/image_raw/compressed",
                description="Camera 0 image topic.",
            ),
            DeclareLaunchArgument(
                "cam1_topic",
                default_value="/third_person_camera/image_raw/compressed",
                description="Camera 1 image topic.",
            ),
            DeclareLaunchArgument(
                "cam0_type",
                default_value="auto",
                description="Camera 0 transport type: auto|compressed|raw.",
            ),
            DeclareLaunchArgument(
                "cam1_type",
                default_value="auto",
                description="Camera 1 transport type: auto|compressed|raw.",
            ),
            DeclareLaunchArgument(
                "joint_state_topic",
                default_value="/robot2/franka/joint_states",
                description="Robot JointState topic.",
            ),
            DeclareLaunchArgument(
                "output_topic",
                default_value="/human_pose_trajectory",
                description="Published 3D human pose trajectory topic.",
            ),
            DeclareLaunchArgument(
                "output_msg_type",
                default_value="float64",
                description="Output MultiArray type: float64|float32.",
            ),
            DeclareLaunchArgument(
                "proprio_mode",
                default_value="auto",
                description="Proprioception mode: auto|pos|pos_vel|pos_vel_eff.",
            ),
            DeclareLaunchArgument(
                "joint_fifo_size",
                default_value="500",
                description="Bounded FIFO size for timestamp-matching joint states.",
            ),
            DeclareLaunchArgument(
                "inference_hz",
                default_value="20.0",
                description="Target inference loop frequency (Hz).",
            ),
            DeclareLaunchArgument(
                "num_inference_steps",
                default_value="0",
                description="DDIM sampling steps (0 uses checkpoint config default).",
            ),
            DeclareLaunchArgument(
                "ddim_eta",
                default_value="0.0",
                description="DDIM stochasticity parameter eta.",
            ),
            DeclareLaunchArgument(
                "fixed_seed",
                default_value="42",
                description="Fixed DDIM noise seed (-1 for random each step).",
            ),
            DeclareLaunchArgument(
                "timestamp_match_mode",
                default_value="midpoint",
                description="Camera timestamp reference: midpoint|cam0|cam1|latest.",
            ),
            DeclareLaunchArgument(
                "max_joint_time_diff_ms",
                default_value="100.0",
                description="Warn if joint timestamp match gap exceeds this threshold (ms).",
            ),
            DeclareLaunchArgument(
                "qos_reliability",
                default_value="best_effort",
                description="Subscriber QoS reliability: best_effort|reliable.",
            ),
            DeclareLaunchArgument(
                "device",
                default_value="auto",
                description="PyTorch device: auto|cuda|cpu.",
            ),
            DeclareLaunchArgument(
                "use_bf16",
                default_value="true",
                description="Enable bfloat16 autocast on supported CUDA devices.",
            ),
            DeclareLaunchArgument(
                "num_points",
                default_value="12",
                description="Number of 3D human tether points (used in direct Cartesian mode).",
            ),
            DeclareLaunchArgument(
                "log_interval_sec",
                default_value="5.0",
                description="Telemetry logging interval in seconds.",
            ),
            Node(
                package="human_pose_policy_node",
                executable="human_pose_policy_node",
                name="human_pose_policy_node",
                output="screen",
                emulate_tty=True,
                parameters=[
                    {
                        "policy_ckpt": LaunchConfiguration("policy_ckpt"),
                        "vae_decoder_ckpt": LaunchConfiguration("vae_decoder_ckpt"),
                        "use_vae_decoder": LaunchConfiguration("use_vae_decoder"),
                        "cam0_topic": LaunchConfiguration("cam0_topic"),
                        "cam1_topic": LaunchConfiguration("cam1_topic"),
                        "cam0_type": LaunchConfiguration("cam0_type"),
                        "cam1_type": LaunchConfiguration("cam1_type"),
                        "joint_state_topic": LaunchConfiguration("joint_state_topic"),
                        "output_topic": LaunchConfiguration("output_topic"),
                        "output_msg_type": LaunchConfiguration("output_msg_type"),
                        "proprio_mode": LaunchConfiguration("proprio_mode"),
                        "joint_fifo_size": ParameterValue(
                            LaunchConfiguration("joint_fifo_size"), value_type=int
                        ),
                        "inference_hz": ParameterValue(
                            LaunchConfiguration("inference_hz"), value_type=float
                        ),
                        "num_inference_steps": ParameterValue(
                            LaunchConfiguration("num_inference_steps"), value_type=int
                        ),
                        "ddim_eta": ParameterValue(
                            LaunchConfiguration("ddim_eta"), value_type=float
                        ),
                        "fixed_seed": ParameterValue(
                            LaunchConfiguration("fixed_seed"), value_type=int
                        ),
                        "timestamp_match_mode": LaunchConfiguration(
                            "timestamp_match_mode"
                        ),
                        "max_joint_time_diff_ms": ParameterValue(
                            LaunchConfiguration("max_joint_time_diff_ms"),
                            value_type=float,
                        ),
                        "qos_reliability": LaunchConfiguration("qos_reliability"),
                        "device": LaunchConfiguration("device"),
                        "use_bf16": ParameterValue(
                            LaunchConfiguration("use_bf16"), value_type=bool
                        ),
                        "num_points": ParameterValue(
                            LaunchConfiguration("num_points"), value_type=int
                        ),
                        "log_interval_sec": ParameterValue(
                            LaunchConfiguration("log_interval_sec"), value_type=float
                        ),
                    }
                ],
            ),
        ]
    )

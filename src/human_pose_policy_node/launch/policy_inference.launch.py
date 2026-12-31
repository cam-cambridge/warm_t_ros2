"""Launch file for the Human Pose Diffusion Policy inference node."""

import os
import shlex

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
    ExecuteProcess,
    IncludeLaunchDescription,
    OpaqueFunction,
)
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def _parse_bool(raw: str) -> bool:
    return raw.strip().lower() in ("1", "true", "yes")


def _parse_float_list(raw: str) -> list[float]:
    return [float(v) for v in shlex.split(raw.replace(",", " "))]


def _parse_string_list(raw: str) -> list[str]:
    items = shlex.split(raw.replace(",", " "))
    return items if items else [""]


def _launch_setup(context, *args, **kwargs):
    def cfg(name: str) -> str:
        return LaunchConfiguration(name).perform(context)

    actions = [
        Node(
            package="human_pose_policy_node",
            executable="human_pose_policy_node",
            name="human_pose_policy_node",
            output="screen",
            emulate_tty=True,
            remappings=[
                ("robot1/tether_points", "/vmc1/robot/tether_points"),
                ("robot2/tether_points", "/vmc2/robot/tether_points"),
            ],
            parameters=[
                {
                    "policy_ckpt": cfg("policy_ckpt"),
                    "vae_decoder_ckpt": cfg("vae_decoder_ckpt"),
                    "use_vae_decoder": cfg("use_vae_decoder"),
                    "cam0_topic": cfg("cam0_topic"),
                    "cam1_topic": cfg("cam1_topic"),
                    "cam0_type": cfg("cam0_type"),
                    "cam1_type": cfg("cam1_type"),
                    "joint_state_topic": cfg("joint_state_topic"),
                    "gripper_state_topic": cfg("gripper_state_topic"),
                    "output_topic": cfg("output_topic"),
                    "gripper_trajectory_topic": cfg("gripper_trajectory_topic"),
                    "publish_gripper_command": _parse_bool(
                        cfg("publish_gripper_command")
                    ),
                    "gripper_command_topic": cfg("gripper_command_topic"),
                    "output_msg_type": cfg("output_msg_type"),
                    "proprio_mode": cfg("proprio_mode"),
                    "cam_fifo_size": int(cfg("cam_fifo_size")),
                    "obs_step_ms": float(cfg("obs_step_ms")),
                    "joint_fifo_size": int(cfg("joint_fifo_size")),
                    "gripper_fifo_size": int(cfg("gripper_fifo_size")),
                    "default_gripper_distance": float(cfg("default_gripper_distance")),
                    "inference_hz": float(cfg("inference_hz")),
                    "num_inference_steps": int(cfg("num_inference_steps")),
                    "ddim_eta": float(cfg("ddim_eta")),
                    "fixed_seed": int(cfg("fixed_seed")),
                    "timestamp_match_mode": cfg("timestamp_match_mode"),
                    "max_joint_time_diff_ms": float(cfg("max_joint_time_diff_ms")),
                    "qos_reliability": cfg("qos_reliability"),
                    "device": cfg("device"),
                    "use_bf16": _parse_bool(cfg("use_bf16")),
                    "compile_model": _parse_bool(cfg("compile_model")),
                    "num_points": int(cfg("num_points")),
                    "log_interval_sec": float(cfg("log_interval_sec")),
                    "publish_robot_tether_points": _parse_bool(
                        cfg("publish_robot_tether_points")
                    ),
                    "robot_namespace": cfg("robot_namespace"),
                    "robot_side": cfg("robot_side"),
                    "robot_tether_points_topic": cfg("robot_tether_points_topic"),
                    "robot_description_topic": cfg("robot_description_topic"),
                    "robot_tether_source_frame": cfg("robot_tether_source_frame"),
                    "link_names": _parse_string_list(cfg("link_names")),
                    "end_effector_frame": cfg("end_effector_frame"),
                    "n_robot_tether_points": int(cfg("n_robot_tether_points")),
                    "eef_tether_point_lever_distance": float(
                        cfg("eef_tether_point_lever_distance")
                    ),
                    "eef_offset_vector": _parse_float_list(cfg("eef_offset_vector")),
                    "eef_frame_y_vector": _parse_float_list(cfg("eef_frame_y_vector")),
                    "eef_only_mode": _parse_bool(cfg("eef_only_mode")),
                    "robot_tether_publish_hz": float(cfg("robot_tether_publish_hz")),
                    "publish_arm_tether_points": _parse_bool(
                        cfg("publish_arm_tether_points")
                    ),
                    "arm_tether_points_topic": cfg("arm_tether_points_topic"),
                    "arm_tether_publish_hz": float(cfg("arm_tether_publish_hz")),
                    "arm_tether_action_horizon": int(cfg("arm_tether_action_horizon")),
                    "arm_tether_tracking_mode": cfg("arm_tether_tracking_mode"),
                    "arm_tether_lookahead_steps": int(
                        cfg("arm_tether_lookahead_steps")
                    ),
                    "arm_tether_ema_alpha": float(cfg("arm_tether_ema_alpha")),
                    "arm_tether_pursuit_window": int(cfg("arm_tether_pursuit_window")),
                    "arm_tether_max_speed_mps": float(cfg("arm_tether_max_speed_mps")),
                    "arm_tether_chunk_hz": float(cfg("arm_tether_chunk_hz")),
                    "arm_tether_anti_stall_max_boost": int(
                        cfg("arm_tether_anti_stall_max_boost")
                    ),
                    "arm_tether_anti_stall_vel_thresh_mps": float(
                        cfg("arm_tether_anti_stall_vel_thresh_mps")
                    ),
                    "arm_tether_anti_stall_move_thresh_mps": float(
                        cfg("arm_tether_anti_stall_move_thresh_mps")
                    ),
                    "arm_tether_anti_stall_delay_sec": float(
                        cfg("arm_tether_anti_stall_delay_sec")
                    ),
                    "arm_tether_anti_stall_ramp_steps_per_sec": float(
                        cfg("arm_tether_anti_stall_ramp_steps_per_sec")
                    ),
                    "arm_tether_anti_stall_decay_steps_per_sec": float(
                        cfg("arm_tether_anti_stall_decay_steps_per_sec")
                    ),
                    "arm_tether_anti_stall_intent_min_m": float(
                        cfg("arm_tether_anti_stall_intent_min_m")
                    ),
                    "arm_tether_anti_stall_vel_window_sec": float(
                        cfg("arm_tether_anti_stall_vel_window_sec")
                    ),
                    "publish_arm_tether_vis": _parse_bool(
                        cfg("publish_arm_tether_vis")
                    ),
                    "arm_tether_vis_topic": cfg("arm_tether_vis_topic"),
                    "arm_tether_vis_frame": cfg("arm_tether_vis_frame"),
                    "use_sim_time": _parse_bool(cfg("use_sim_time")),
                }
            ],
        )
    ]

    bag_path = cfg("bag").strip()
    if bag_path:
        bag_storage = cfg("bag_storage").strip()
        if not bag_storage and bag_path.endswith(".mcap"):
            bag_storage = "mcap"

        explicit_bag_topics = shlex.split(cfg("bag_topics").replace(",", " "))
        if explicit_bag_topics:
            replay_topics = explicit_bag_topics
        else:
            robot_ns = cfg("robot_namespace").strip().strip("/")
            candidate_topics = [
                cfg("cam0_topic").strip(),
                cfg("cam1_topic").strip(),
                cfg("joint_state_topic").strip(),
                cfg("gripper_state_topic").strip(),
            ]
            if robot_ns:
                candidate_topics.append(f"/{robot_ns}/joint_states")
            replay_topics = list(dict.fromkeys(t for t in candidate_topics if t))

        bag_cmd = ["ros2", "bag", "play", bag_path]
        if bag_storage:
            bag_cmd.extend(["--storage", bag_storage])
        bag_cmd.extend(["--rate", cfg("bag_rate").strip()])
        if _parse_bool(cfg("bag_loop")):
            bag_cmd.append("--loop")
        if _parse_bool(cfg("bag_publish_clock")):
            bag_cmd.append("--clock")
        if replay_topics:
            bag_cmd.extend(["--topics", *replay_topics])

        actions.append(
            ExecuteProcess(
                cmd=bag_cmd,
                output="screen",
            )
        )

    if _parse_bool(cfg("launch_mujoco_vmc")):
        vmc_launch_path = os.path.join(
            get_package_share_directory("phantom_ops_bringup"),
            "launch",
            "components",
            "retargeting",
            "vmc_franka_mujoco_vmc.launch.py",
        )
        actions.append(
            IncludeLaunchDescription(
                PythonLaunchDescriptionSource(vmc_launch_path),
                launch_arguments={
                    "mujoco_vmc_python": cfg("mujoco_vmc_python"),
                }.items(),
            )
        )

    return actions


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
                "gripper_state_topic",
                default_value="/gripper/current_distance",
                description="Robot gripper distance Float64 topic (used when include_gripper_proprio is True).",
            ),
            DeclareLaunchArgument(
                "output_topic",
                default_value="/human_pose_trajectory",
                description="Published 3D human pose trajectory topic.",
            ),
            DeclareLaunchArgument(
                "gripper_trajectory_topic",
                default_value="/human_gripper_trajectory",
                description="Published predicted gripper distance trajectory topic (when predict_gripper is True).",
            ),
            DeclareLaunchArgument(
                "publish_gripper_command",
                default_value="true",
                description="Publish step-by-step Float64 gripper distance commands (gated by teleop_toggle).",
            ),
            DeclareLaunchArgument(
                "gripper_command_topic",
                default_value="/hand/finger_distance",
                description="Step-by-step Float64 gripper distance command topic (m).",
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
                "cam_fifo_size",
                default_value="60",
                description="Bounded FIFO size per camera stream for timestamp-indexed historical lookup.",
            ),
            DeclareLaunchArgument(
                "obs_step_ms",
                default_value="50.0",
                description="Target spacing in ms between observation history frames (50.0 ms = 20 Hz training rate).",
            ),
            DeclareLaunchArgument(
                "joint_fifo_size",
                default_value="500",
                description="Bounded FIFO size for timestamp-matching joint states.",
            ),
            DeclareLaunchArgument(
                "gripper_fifo_size",
                default_value="500",
                description="Bounded FIFO size for timestamp-matching gripper distance.",
            ),
            DeclareLaunchArgument(
                "default_gripper_distance",
                default_value="-1.0",
                description="Fallback gripper distance in meters if gripper_state_topic has no messages yet (<0 waits for topic).",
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
                default_value="cam0",
                description="Reference camera/timestamp source for indexing all FIFOs: cam0|cam1|midpoint|latest.",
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
                "compile_model",
                default_value="true",
                description="Enable torch.compile JIT optimization on CUDA (reduce-overhead UNet + default vision encoder).",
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
            DeclareLaunchArgument(
                "publish_robot_tether_points",
                default_value="true",
                description="Publish robot tether points MarkerArray (matching phantom_ops_retarget_node).",
            ),
            DeclareLaunchArgument(
                "robot_namespace",
                default_value="robot2",
                description="TF namespace for robot links.",
            ),
            DeclareLaunchArgument(
                "robot_side",
                default_value="right",
                description="Arm side (left|right) for marker color/namespace and Sciurus defaults.",
            ),
            DeclareLaunchArgument(
                "robot_tether_points_topic",
                default_value="",
                description="Robot tether points MarkerArray topic (default: <robot_namespace>/tether_points).",
            ),
            DeclareLaunchArgument(
                "robot_description_topic",
                default_value="",
                description="URDF String topic (default: <robot_namespace>/robot_description).",
            ),
            DeclareLaunchArgument(
                "robot_tether_source_frame",
                default_value="world",
                description="Reference TF frame for sampling robot link poses.",
            ),
            DeclareLaunchArgument(
                "link_names",
                default_value="",
                description="Whitespace-separated link names (auto-detected from URDF if empty).",
            ),
            DeclareLaunchArgument(
                "end_effector_frame",
                default_value="",
                description="End-effector frame name (auto-detected from URDF if empty).",
            ),
            DeclareLaunchArgument(
                "n_robot_tether_points",
                default_value="10",
                description="Number of tether points sampled along the robot links (before adding 2 EEF points).",
            ),
            DeclareLaunchArgument(
                "eef_tether_point_lever_distance",
                default_value="0.3",
                description="Lever distance for the two end-effector tether points (m).",
            ),
            DeclareLaunchArgument(
                "eef_offset_vector",
                default_value="0.0 0.0 0.1",
                description="Offset vector in end_effector_frame for EEF tether points.",
            ),
            DeclareLaunchArgument(
                "eef_frame_y_vector",
                default_value="-1.0 0.0 0.0",
                description="Lever direction vector in end_effector_frame for EEF tether points.",
            ),
            DeclareLaunchArgument(
                "eef_only_mode",
                default_value="false",
                description="Publish only the last 3 robot tether points.",
            ),
            DeclareLaunchArgument(
                "robot_tether_publish_hz",
                default_value="20.0",
                description="Robot tether point publishing frequency (Hz; <=0 publishes per inference step).",
            ),
            DeclareLaunchArgument(
                "publish_arm_tether_points",
                default_value="true",
                description="Publish predicted trajectory one element at a time as Float64MultiArray.",
            ),
            DeclareLaunchArgument(
                "arm_tether_points_topic",
                default_value="/vmc2/arm/tether_points",
                description="Target arm tether points Float64MultiArray topic.",
            ),
            DeclareLaunchArgument(
                "arm_tether_publish_hz",
                default_value="20.0",
                description="Publishing frequency (Hz) for stepping through trajectory elements one at a time.",
            ),
            DeclareLaunchArgument(
                "arm_tether_action_horizon",
                default_value="0",
                description="Number of elements to publish per predicted trajectory in chunk mode before switching to the newest trajectory (0 = full pred_horizon).",
            ),
            DeclareLaunchArgument(
                "arm_tether_tracking_mode",
                default_value="pure_pursuit",
                description="Target selection mode: pure_pursuit|lookahead|chunk.",
            ),
            DeclareLaunchArgument(
                "arm_tether_lookahead_steps",
                default_value="8",
                description="Constant lead index added to k* in lookahead/pure_pursuit modes (8 = 0.40s at 20 Hz).",
            ),
            DeclareLaunchArgument(
                "arm_tether_ema_alpha",
                default_value="0.35",
                description="EMA blending factor in (0, 1] for smoothing published targets across replans.",
            ),
            DeclareLaunchArgument(
                "arm_tether_pursuit_window",
                default_value="16",
                description="Forward search window (steps) from previous k* in pure_pursuit mode (0 = full remaining chunk).",
            ),
            DeclareLaunchArgument(
                "arm_tether_max_speed_mps",
                default_value="0.0",
                description="Optional per-point target slew-rate cap in m/s (0.0 disables clamping).",
            ),
            DeclareLaunchArgument(
                "arm_tether_chunk_hz",
                default_value="20.0",
                description="Nominal trajectory step frequency (Hz) used for time-based fallback in lookahead/pure_pursuit modes.",
            ),
            DeclareLaunchArgument(
                "arm_tether_anti_stall_max_boost",
                default_value="16",
                description="Max extra lookahead steps added by Layer 1 anti-stall in pure_pursuit mode (0 disables).",
            ),
            DeclareLaunchArgument(
                "arm_tether_anti_stall_vel_thresh_mps",
                default_value="0.015",
                description="EEF speed threshold (m/s) below which stall timer accumulates.",
            ),
            DeclareLaunchArgument(
                "arm_tether_anti_stall_move_thresh_mps",
                default_value="0.030",
                description="EEF speed threshold (m/s) above which stall state clears (hysteresis).",
            ),
            DeclareLaunchArgument(
                "arm_tether_anti_stall_delay_sec",
                default_value="0.25",
                description="Continuous low-speed duration (s) before anti-stall boost engages.",
            ),
            DeclareLaunchArgument(
                "arm_tether_anti_stall_ramp_steps_per_sec",
                default_value="12.0",
                description="Rate (steps/s) at which extra lookahead ramps up while stalled.",
            ),
            DeclareLaunchArgument(
                "arm_tether_anti_stall_decay_steps_per_sec",
                default_value="20.0",
                description="Rate (steps/s) at which extra lookahead decays after breakaway.",
            ),
            DeclareLaunchArgument(
                "arm_tether_anti_stall_intent_min_m",
                default_value="0.015",
                description="Minimum upcoming horizontal trajectory travel (m) required to trigger anti-stall.",
            ),
            DeclareLaunchArgument(
                "arm_tether_anti_stall_vel_window_sec",
                default_value="0.15",
                description="Sliding window (s) for net-displacement EEF speed estimation.",
            ),
            DeclareLaunchArgument(
                "publish_arm_tether_vis",
                default_value="true",
                description="Publish single-step arm tether points MarkerArray visualization (matching phantom_ops_retarget_node).",
            ),
            DeclareLaunchArgument(
                "arm_tether_vis_topic",
                default_value="retarget_marker",
                description="Visualization MarkerArray topic for predicted arm tether points.",
            ),
            DeclareLaunchArgument(
                "arm_tether_vis_frame",
                default_value="",
                description="TF frame_id for arm tether visualization markers (default: <robot_namespace>/world).",
            ),
            DeclareLaunchArgument(
                "use_sim_time",
                default_value="false",
                description="Use the /clock topic for TF lookups.",
            ),
            DeclareLaunchArgument(
                "bag",
                default_value="",
                description="Optional path to a rosbag directory or .mcap file to replay.",
            ),
            DeclareLaunchArgument(
                "bag_storage",
                default_value="",
                description="Optional rosbag storage id (auto-set to 'mcap' for .mcap files).",
            ),
            DeclareLaunchArgument(
                "bag_loop",
                default_value="true",
                description="Loop rosbag playback.",
            ),
            DeclareLaunchArgument(
                "bag_rate",
                default_value="1.0",
                description="Rosbag playback rate.",
            ),
            DeclareLaunchArgument(
                "bag_publish_clock",
                default_value="true",
                description="Publish rosbag playback time on /clock.",
            ),
            DeclareLaunchArgument(
                "bag_topics",
                default_value="",
                description=(
                    "Optional whitespace-separated topic list override; when empty, replays only "
                    "cam0_topic, cam1_topic, joint_state_topic, gripper_state_topic, and /<robot_namespace>/joint_states."
                ),
            ),
            DeclareLaunchArgument(
                "launch_mujoco_vmc",
                default_value="true",
                description="Include phantom_ops_bringup MuJoCo-VMC controller launch file.",
            ),
            DeclareLaunchArgument(
                "mujoco_vmc_python",
                default_value="python3",
                description="Python interpreter with mujoco-vmc and rclpy installed.",
            ),
            OpaqueFunction(function=_launch_setup),
        ]
    )

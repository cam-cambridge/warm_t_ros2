import copy
import json
import math
import random
from collections import deque
from pathlib import Path as FilePath

import cv2
import numpy as np
import rclpy
import tf2_ros
import zmq
from geometry_msgs.msg import Point, Pose, PoseStamped, Quaternion
from nav_msgs.msg import Path
from rclpy.node import Node
from rclpy.time import Time
from scipy.spatial.transform import Rotation, Slerp
from sensor_msgs.msg import CompressedImage
from std_msgs.msg import Float64, Header
from std_srvs.srv import Trigger
from visualization_msgs.msg import Marker, MarkerArray

from example_msgs.msg import PathFloat32


class LerobotRolloutNode(Node):
    def __init__(self):
        super().__init__("lerobot_rollout_node")

        self.declare_parameter("robot_name", "robot2")
        self.declare_parameter("lerobot_dataset_path", "")
        self.declare_parameter("picked_pose_reached_tolerance", 0.02)
        self.declare_parameter("action_mode", "delta_chain")
        self.declare_parameter("tether_link_frame", "")
        self.robot_name = (
            self.get_parameter("robot_name").get_parameter_value().string_value
        )
        self.dataset_path = (
            self.get_parameter("lerobot_dataset_path")
            .get_parameter_value()
            .string_value
        )
        self.picked_pose_reached_tolerance = (
            self.get_parameter("picked_pose_reached_tolerance")
            .get_parameter_value()
            .double_value
        )
        tether_link_param = (
            self.get_parameter("tether_link_frame").get_parameter_value().string_value
        )
        self.base_frame = f"{self.robot_name}/base"
        self.tether_link_frame = (
            tether_link_param
            if tether_link_param
            else f"{self.robot_name}/fr3_tether_link"
        )

        # Actions are deltas applied to the last observation pose. The result
        # is published as an absolute target pose and matching gripper path.
        self.pose_pub = self.create_publisher(PoseStamped, "/lerobot/target_pose", 10)
        self.trajectory_bundle_pub = self.create_publisher(
            PathFloat32, "/lerobot/target_trajectory_bundle", 10
        )
        self.trajectory_vis_pub = self.create_publisher(
            Path, "/lerobot/target_trajectory_vis", 10
        )
        # Visualises the delta translation as an arrow from the current pose.
        self.marker_pub = self.create_publisher(Marker, "/lerobot/action_marker", 10)
        # ZMQ REP server: replies to incoming observation requests over a
        # Unix domain socket (lower latency than TCP for same-host IPC).
        zmq_bind = "ipc://lerobot_rollout.sock"
        self.zmq_context = zmq.Context()
        self.socket = self.zmq_context.socket(zmq.REP)
        self.socket.bind(zmq_bind)
        self.poller = zmq.Poller()
        self.poller.register(self.socket, zmq.POLLIN)

        # D405 is the primary camera; D415 and pose are matched to it by
        # timestamp. D405 keeps only the latest frame, while D415 and pose
        # are buffered so we can find the closest match.
        self.latest_image_d405 = None
        self.latest_image_d405_stamp = None
        self.image_buffer_d415 = deque(maxlen=100)
        self.image_sub_d405 = self.create_subscription(
            CompressedImage,
            "/in_hand_camera/image_raw/compressed",
            self.image_callback_d405,
            10,
        )
        self.image_sub_d415 = self.create_subscription(
            CompressedImage,
            "/third_person_camera/image_raw/compressed",
            self.image_callback_d415,
            10,
        )
        # TF2 listener used to retrieve the rigid tether link pose in base_frame.
        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)

        self.gripper_sub = self.create_subscription(
            Float64,
            "/gripper/current_distance",
            self.gripper_callback,
            10,
        )
        self.gripper_buffer = deque(maxlen=100)

        # Absolute (x, y, z, roll, pitch, yaw) + frame of the tether link pose
        # returned by the most recent observation (fallback if real-time TF is unavailable).
        self.last_state = None

        # Latest live tether link pose, used to detect when a sampled pose is reached.
        self.latest_pose_xyz = None
        self.latest_pose_quat = None
        self.picked_trajectory_waypoints = []
        self.picked_trajectory_grippers = []
        self.sampled_ee_poses = self._load_dataset_ee_poses(self.dataset_path)
        self.picked_ee_pose_target = None
        self.pick_first_episode_pose_service = self.create_service(
            Trigger,
            "pickFirstEpisodePose",
            self.pick_first_episode_pose_callback,
        )
        self.toggle_suppress_action_service = self.create_service(
            Trigger,
            "toggleSuppressAction",
            self.toggle_suppress_action_callback,
        )
        self.suppress_action = (
            False  # suppress action marker while moving to a picked pose
        )

        # Poll TF periodically to keep latest_pose_* fresh and track picked pose arrival.
        self.pose_monitor_timer = self.create_timer(0.05, self._monitor_tether_link_pose)

        # Poll the ZMQ socket for requests without blocking the executor.
        self.zmq_timer = self.create_timer(0.01, self.poll_zmq)

        self.get_logger().info(
            f"LerobotRolloutNode started for robot_name={self.robot_name} "
            f"(base_frame={self.base_frame}, tether_link_frame={self.tether_link_frame})"
        )

    def gripper_callback(self, msg: Float64):
        fake_header = Header()
        fake_header.stamp = self.get_clock().now().to_msg()

        self.gripper_buffer.append(
            (self._stamp_to_sec(fake_header), copy.deepcopy(msg))
        )

    def image_callback_d405(self, msg: CompressedImage):
        self.latest_image_d405 = copy.deepcopy(msg)
        self.latest_image_d405_stamp = self._stamp_to_sec(msg.header)

    def image_callback_d415(self, msg: CompressedImage):
        self.image_buffer_d415.append(
            (self._stamp_to_sec(msg.header), copy.deepcopy(msg))
        )

    def _lookup_tether_link_pose(self, stamp_msg=None):
        """Look up tether_link_frame in base_frame via TF2.

        If stamp_msg is provided, tries exact timestamp lookup (with TF interpolation)
        first and falls back to the latest available transform if that fails.
        Returns (stamp_sec, PoseStamped) or None on failure.
        """
        transform = None
        if stamp_msg is not None:
            try:
                transform = self.tf_buffer.lookup_transform(
                    self.base_frame,
                    self.tether_link_frame,
                    Time.from_msg(stamp_msg),
                )
            except Exception:
                transform = None

        if transform is None:
            try:
                transform = self.tf_buffer.lookup_transform(
                    self.base_frame,
                    self.tether_link_frame,
                    Time(),
                )
            except Exception as exc:
                self.get_logger().warn(
                    f"TF lookup failed ({self.base_frame} -> {self.tether_link_frame}): {exc}",
                    throttle_duration_sec=1.0,
                )
                return None

        pose_msg = PoseStamped()
        pose_msg.header = copy.deepcopy(transform.header)
        pose_msg.header.frame_id = self.base_frame
        pose_msg.pose.position.x = transform.transform.translation.x
        pose_msg.pose.position.y = transform.transform.translation.y
        pose_msg.pose.position.z = transform.transform.translation.z
        pose_msg.pose.orientation.x = transform.transform.rotation.x
        pose_msg.pose.orientation.y = transform.transform.rotation.y
        pose_msg.pose.orientation.z = transform.transform.rotation.z
        pose_msg.pose.orientation.w = transform.transform.rotation.w

        self.latest_pose_xyz = (
            pose_msg.pose.position.x,
            pose_msg.pose.position.y,
            pose_msg.pose.position.z,
        )
        self.latest_pose_quat = (
            pose_msg.pose.orientation.x,
            pose_msg.pose.orientation.y,
            pose_msg.pose.orientation.z,
            pose_msg.pose.orientation.w,
        )
        return self._stamp_to_sec(pose_msg.header), pose_msg

    def _pose_msg_to_state(self, pose_msg: PoseStamped, gripper=None) -> dict:
        pose = pose_msg.pose
        roll, pitch, yaw = self._euler_from_quaternion(
            pose.orientation.x,
            pose.orientation.y,
            pose.orientation.z,
            pose.orientation.w,
        )
        state = {
            "x": pose.position.x,
            "y": pose.position.y,
            "z": pose.position.z,
            "roll": roll,
            "pitch": pitch,
            "yaw": yaw,
            "frame_id": pose_msg.header.frame_id,
        }
        if gripper is not None:
            state["gripper"] = gripper
        return state

    def _monitor_tether_link_pose(self):
        result = self._lookup_tether_link_pose()
        if result is None:
            return
        _, pose_msg = result

        if self.suppress_action:
            if self.picked_ee_pose_target is None:
                self.suppress_action = False
                self.get_logger().warn(
                    "suppress_action enabled without a picked target; disabling it"
                )
                return

            self._publish_picked_trajectory()

            tx, ty, tz, qx, qy, qz, qw = self.picked_ee_pose_target
            target_pos = np.array([tx, ty, tz])
            target_rot = Rotation.from_quat([qx, qy, qz, qw])

            current_pos = np.array(self.latest_pose_xyz)
            current_rot = Rotation.from_quat(
                [
                    pose_msg.pose.orientation.x,
                    pose_msg.pose.orientation.y,
                    pose_msg.pose.orientation.z,
                    pose_msg.pose.orientation.w,
                ]
            )
            delta_pos = np.linalg.norm(current_pos - target_pos)
            delta_rot = np.linalg.norm((current_rot * target_rot.inv()).as_rotvec())

            if (
                delta_pos <= self.picked_pose_reached_tolerance
                and delta_rot <= 2.0 / 180.0 * math.pi
            ):
                self.suppress_action = False
                self.picked_trajectory_waypoints = []
                self.picked_trajectory_grippers = []
                self.get_logger().info(
                    "Picked tether link pose reached; re-enabling action marker publishing"
                )

    def toggle_suppress_action_callback(self, request, response):
        del request
        self.suppress_action = not self.suppress_action

        if not self.suppress_action:
            self.picked_trajectory_waypoints = []
            self.picked_trajectory_grippers = []

        state = "enabled" if self.suppress_action else "disabled"
        response.success = True
        response.message = f"suppress_action is now {state}"
        self.get_logger().info(response.message)
        return response

    @staticmethod
    def _stamp_to_sec(header) -> float:
        return header.stamp.sec + header.stamp.nanosec * 1e-9

    @staticmethod
    def _resize_compressed_image(image_bytes, rotate_180=False, size=(224, 224)):
        image_array = np.frombuffer(image_bytes, dtype=np.uint8)
        image = cv2.imdecode(image_array, cv2.IMREAD_COLOR)
        if image is None:
            return bytes(image_bytes)

        if rotate_180:
            image = cv2.rotate(image, cv2.ROTATE_180)

        resized = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
        ok, encoded = cv2.imencode(".jpg", resized)
        if not ok:
            return bytes(image_bytes)
        return encoded.tobytes()

    @staticmethod
    def _find_closest(buffer, target, idx):
        if not buffer:
            return None
        return min(buffer, key=lambda item: abs(item[idx] - target))

    def _load_dataset_ee_poses(self, dataset_path):
        if not dataset_path:
            self.get_logger().info(
                "No lerobot_dataset_path provided; pickFirstEpisodePose will be unavailable"
            )
            return []
        else:
            self.get_logger().info(
                f"Loading first-frame ee poses from dataset path: {dataset_path}"
            )

        frames_path = FilePath(dataset_path) / "first_episode_frames.json"
        if not frames_path.exists():
            self.get_logger().warn(
                f"Dataset file not found: {frames_path}; pickFirstEpisodePose unavailable"
            )
            return []

        try:
            with frames_path.open("r", encoding="utf-8") as f:
                data = json.load(f)

            poses = []
            for e in data["episodes"]:
                ep_data = e["data"]
                if "observation.robot_tether_pose" in ep_data:
                    x, y, z, roll, pitch, yaw = ep_data["observation.robot_tether_pose"]
                    qx, qy, qz, qw = self._quaternion_from_euler(roll, pitch, yaw)
                    poses.append([x, y, z, qx, qy, qz, qw])
                elif "observation.ee_pos" in ep_data:
                    poses.append(ep_data["observation.ee_pos"])
        except Exception as exc:
            self.get_logger().warn(f"Failed loading {frames_path}: {exc}")
            return []

        self.get_logger().info(
            f"Loaded {len(poses)} first-frame poses from {frames_path}"
        )
        return poses

    def pick_first_episode_pose_callback(self, request, response):
        if not self.sampled_ee_poses:
            response.success = False
            response.message = (
                "No first-frame poses loaded; check lerobot_dataset_path and "
                "first_episode_frames.json"
            )
            return response

        self._lookup_tether_link_pose()
        if self.latest_pose_xyz is None:
            response.success = False
            response.message = (
                f"No TF transform available yet for {self.tether_link_frame}"
            )
            return response

        self.picked_ee_pose_target = random.choice(self.sampled_ee_poses)
        delta_xyz = [
            self.picked_ee_pose_target[0] - self.latest_pose_xyz[0],
            self.picked_ee_pose_target[1] - self.latest_pose_xyz[1],
            self.picked_ee_pose_target[2] - self.latest_pose_xyz[2],
        ]

        # visualise the action vector
        self._publish_delta_marker(
            {
                "x": self.latest_pose_xyz[0],
                "y": self.latest_pose_xyz[1],
                "z": self.latest_pose_xyz[2],
            },
            delta_xyz[0],
            delta_xyz[1],
            delta_xyz[2],
        )

        # Command the robot toward the picked first-frame pose through the
        # trajectory topic used by the motion controller.
        tx, ty, tz, qx, qy, qz, qw = self.picked_ee_pose_target
        start_xyz = np.array(self.latest_pose_xyz)
        target_xyz = np.array([tx, ty, tz])

        if self.latest_pose_quat is not None:
            start_quat = self.latest_pose_quat
        elif self.last_state is not None:
            start_quat = self._quaternion_from_euler(
                self.last_state["roll"],
                self.last_state["pitch"],
                self.last_state["yaw"],
            )
        else:
            start_quat = (qx, qy, qz, qw)

        quat_keyframes = Rotation.from_quat([start_quat, (qx, qy, qz, qw)])
        slerp = Slerp([0.0, 1.0], quat_keyframes)

        num_points = 10
        gripper_target = 0.08
        self.picked_trajectory_waypoints = []
        self.picked_trajectory_grippers = []
        for i in range(num_points):
            alpha = i / (num_points - 1)
            interp_xyz = (1.0 - alpha) * start_xyz + alpha * target_xyz
            interp_quat = slerp([alpha])[0].as_quat()
            self.picked_trajectory_waypoints.append(
                (
                    float(interp_xyz[0]),
                    float(interp_xyz[1]),
                    float(interp_xyz[2]),
                    float(interp_quat[0]),
                    float(interp_quat[1]),
                    float(interp_quat[2]),
                    float(interp_quat[3]),
                )
            )
            self.picked_trajectory_grippers.append(float(gripper_target))
        self._publish_picked_trajectory()

        response.success = True
        response.message = (
            "Picked first-frame ee pose and published trajectory/marker at "
            f"({self.picked_ee_pose_target[0]:.4f}, {self.picked_ee_pose_target[1]:.4f}, {self.picked_ee_pose_target[2]:.4f}); "
            "action marker publishing is temporarily suppressed until pose is reached"
        )
        self.suppress_action = True
        self.get_logger().info(response.message)
        return response

    @staticmethod
    def _euler_from_quaternion(x, y, z, w):
        # Returns (roll, pitch, yaw) using the standard ROS/tf convention.
        sinr_cosp = 2.0 * (w * x + y * z)
        cosr_cosp = 1.0 - 2.0 * (x * x + y * y)
        roll = math.atan2(sinr_cosp, cosr_cosp)

        sinp = 2.0 * (w * y - z * x)
        sinp = max(-1.0, min(1.0, sinp))
        pitch = math.asin(sinp)

        siny_cosp = 2.0 * (w * z + x * y)
        cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
        yaw = math.atan2(siny_cosp, cosy_cosp)
        return roll, pitch, yaw

    @staticmethod
    def _quaternion_from_euler(roll, pitch, yaw):
        # Returns (x, y, z, w) using the standard ROS/tf convention.
        cr = math.cos(roll * 0.5)
        sr = math.sin(roll * 0.5)
        cp = math.cos(pitch * 0.5)
        sp = math.sin(pitch * 0.5)
        cy = math.cos(yaw * 0.5)
        sy = math.sin(yaw * 0.5)

        qw = cr * cp * cy + sr * sp * sy
        qx = sr * cp * cy - cr * sp * sy
        qy = cr * sp * cy + sr * cp * sy
        qz = cr * cp * sy - sr * sp * cy
        return qx, qy, qz, qw

    def poll_zmq(self):
        # Non-blocking check for a pending request.
        events = dict(self.poller.poll(timeout=0))
        if self.socket not in events:
            return
        try:
            request = self.socket.recv_string(flags=zmq.NOBLOCK)
        except zmq.Again:
            return
        self.handle_request(request)

    def handle_request(self, request: str):
        # Requests are JSON: {"type": "observation"} or
        # {"type": "action", "action": [...], "action_mode": "delta_chain|relative|absolute"}.
        self.get_logger().debug(f"Received request: {request}")
        try:
            payload = json.loads(request)
        except (json.JSONDecodeError, TypeError):
            payload = None

        if isinstance(payload, dict) and payload.get("type") == "action":
            self._handle_action(payload)
        else:
            self._handle_observation(request)

    def _handle_action(self, payload: dict):
        action = payload.get("action")
        mode_raw = self.get_parameter("action_mode").get_parameter_value().string_value
        if isinstance(mode_raw, str):
            mode_key = mode_raw.strip().lower()
        else:
            mode_key = "delta_chain"

        mode_aliases = {
            "delta_chain": "delta_chain",
            "delta": "delta_chain",
            "cumulative_delta": "delta_chain",
            "relative": "relative",
            "ref": "relative",
            "absolute": "absolute",
            "abs": "absolute",
        }
        action_mode = mode_aliases.get(mode_key)
        if action_mode is None:
            self._reply_error(
                "action_mode must be one of: delta_chain (or delta), relative, absolute"
            )
            return

        action_trajectory = []
        if isinstance(action, (list, tuple)):
            if len(action) != 7:
                self._reply_error(
                    "action must be a 7-element "
                    "[dx, dy, dz, droll, dpitch, dyaw, gripper] vector"
                )
                return
            try:
                values = [float(v) for v in action]
                action_trajectory.append(values)
            except (TypeError, ValueError):
                self._reply_error("action vector must contain numbers")
                return
        elif isinstance(action, dict):
            timesteps = set()
            for k, v in action.items():
                k_fields = k.split(".")
                timestep = int(k_fields[1][1:])
                timesteps.add(timestep)
            max_timesteps = max(timesteps)

            for i in range(max_timesteps + 1):
                try:
                    action_vector = [
                        float(action.get(f"eef.t{i}.x.pos", 0.0)),
                        float(action.get(f"eef.t{i}.y.pos", 0.0)),
                        float(action.get(f"eef.t{i}.z.pos", 0.0)),
                        float(action.get(f"eef.t{i}.roll.pos", 0.0)),
                        float(action.get(f"eef.t{i}.pitch.pos", 0.0)),
                        float(action.get(f"eef.t{i}.yaw.pos", 0.0)),
                        float(action.get(f"gripper.t{i}.pos", 0.0)),
                    ]
                    action_trajectory.append(action_vector)
                except (TypeError, ValueError):
                    self._reply_error("action trajectory contains non-numeric values")
                    return
                # print(action_vector)
        else:
            self._reply_error(
                "action must be either a 7-element list/tuple or a timestep dictionary"
            )
            return

        if not action_trajectory:
            self._reply_error("action trajectory is empty")
            return

        # Compute the new trajectory anchored at the real-time tether link pose from TF
        # (falling back to self.last_state only if TF lookup fails).
        rt_pose_match = self._lookup_tether_link_pose()
        if rt_pose_match is not None:
            ref = self._pose_msg_to_state(rt_pose_match[1])
        elif self.last_state is not None:
            ref = self.last_state
        else:
            self._reply_error(
                f"no real-time TF pose for {self.tether_link_frame} or prior observation; "
                "cannot apply action"
            )
            return

        action_array = np.asarray(action_trajectory, dtype=float)
        if action_mode == "delta_chain":
            # Cumulative integration for pose channels only. Gripper remains
            # absolute and is read from raw action_trajectory below.
            processed_array = np.cumsum(action_array[:, :6], axis=0)
        elif action_mode == "relative":
            processed_array = action_array[:, :6]
        else:  # absolute
            processed_array = action_array[:, :6]

        absolute_trajectory = []
        for i, values in enumerate(processed_array):
            x_or_dx, y_or_dy, z_or_dz, roll_or_droll, pitch_or_dpitch, yaw_or_dyaw = (
                values
            )
            # Gripper is always absolute: never cumulative or offset from ref.
            gripper = action_trajectory[i][6]
            # self.get_logger().info("gripper commands: %s", gripper)
            if action_mode == "absolute":
                abs_x = x_or_dx
                abs_y = y_or_dy
                abs_z = z_or_dz
                abs_roll = roll_or_droll
                abs_pitch = pitch_or_dpitch
                abs_yaw = yaw_or_dyaw
            else:
                abs_x = ref["x"] + x_or_dx
                abs_y = ref["y"] + y_or_dy
                abs_z = ref["z"] + z_or_dz
                abs_roll = ref["roll"] + roll_or_droll
                abs_pitch = ref["pitch"] + pitch_or_dpitch
                abs_yaw = ref["yaw"] + yaw_or_dyaw

            qx, qy, qz, qw = self._quaternion_from_euler(abs_roll, abs_pitch, abs_yaw)
            absolute_trajectory.append((abs_x, abs_y, abs_z, qx, qy, qz, qw, gripper))

        abs_x, abs_y, abs_z, qx, qy, qz, qw, gripper = absolute_trajectory[-1]
        if action_mode == "absolute":
            abs_roll = action_trajectory[-1][3]
            abs_pitch = action_trajectory[-1][4]
            abs_yaw = action_trajectory[-1][5]
            marker_dx = abs_x - ref["x"]
            marker_dy = abs_y - ref["y"]
            marker_dz = abs_z - ref["z"]
            marker_scale = 1.0
        else:
            abs_roll = ref["roll"] + processed_array[-1][3]
            abs_pitch = ref["pitch"] + processed_array[-1][4]
            abs_yaw = ref["yaw"] + processed_array[-1][5]
            marker_dx, marker_dy, marker_dz = action_trajectory[-1][:3]
            marker_scale = 10.0

        if not self.suppress_action:
            # publish the target pose to ROS topics for the robot to execute
            pose_msg = PoseStamped()
            pose_msg.header.stamp = self.get_clock().now().to_msg()
            pose_msg.header.frame_id = self.base_frame
            pose_msg.pose.position.x = abs_x
            pose_msg.pose.position.y = abs_y
            pose_msg.pose.position.z = abs_z
            pose_msg.pose.orientation.x = qx
            pose_msg.pose.orientation.y = qy
            pose_msg.pose.orientation.z = qz
            pose_msg.pose.orientation.w = qw
            self.pose_pub.publish(pose_msg)

            # Visualise the delta action as an arrow from the real-time tether link pose
            self._publish_delta_marker(
                ref, marker_dx, marker_dy, marker_dz, arrow_scale=marker_scale
            )

        self._publish_trajectory_bundle(absolute_trajectory)

        self.socket.send_multipart(
            [
                json.dumps(
                    {
                        "status": "ok",
                        "type": "action",
                        "pose": {
                            "x": abs_x,
                            "y": abs_y,
                            "z": abs_z,
                            "roll": abs_roll,
                            "pitch": abs_pitch,
                            "yaw": abs_yaw,
                        },
                        "gripper": gripper,
                    }
                ).encode("utf-8")
            ]
        )

    def _handle_observation(self, request: str):
        # The default request returns the full synchronised observation
        # (D405 + D415 + matched tether link pose from TF).
        if self.latest_image_d405 is None:
            self._reply_error("no D405 image received yet")
            return

        target_stamp = self.latest_image_d405_stamp

        # Match D415, tether link TF pose, and gripper to D405 timestamp.
        d415_match = self._find_closest(self.image_buffer_d415, target_stamp, 0)
        pose_match = self._lookup_tether_link_pose(self.latest_image_d405.header.stamp)
        gripper_match = self._find_closest(self.gripper_buffer, target_stamp, 0)

        if d415_match is None:
            self._reply_error("no D415 image received yet")
            return
        if pose_match is None:
            self._reply_error(
                f"no TF transform available yet for {self.tether_link_frame}"
            )
            return
        if gripper_match is None:
            self._reply_error("no gripper data received yet")
            return

        d415_stamp, d415_msg = d415_match
        pose_stamp, pose_msg = pose_match
        gripper_stamp, gripper_msg = gripper_match

        pose = pose_msg.pose
        # Remember this pose as fallback reference if real-time TF lookup later fails.
        self.last_state = self._pose_msg_to_state(pose_msg, gripper=gripper_msg.data)
        meta = {
            "request": request,
            "d405_stamp": target_stamp,
            "d415_stamp": d415_stamp,
            "d415_dt": d415_stamp - target_stamp,
            "pose_stamp": pose_stamp,
            "pose_dt": pose_stamp - target_stamp,
            "pose_frame_id": self.tether_link_frame,
            "d405_format": self.latest_image_d405.format,
            "d415_format": d415_msg.format,
            "pose": {
                "position": {
                    "x": pose.position.x,
                    "y": pose.position.y,
                    "z": pose.position.z,
                },
                "orientation": {
                    "x": pose.orientation.x,
                    "y": pose.orientation.y,
                    "z": pose.orientation.z,
                    "w": pose.orientation.w,
                },
            },
            "gripper": {
                "distance": gripper_msg.data,
                "stamp": gripper_stamp,
                "dt": gripper_stamp - target_stamp,
            },
        }

        d405_image_resized = self._resize_compressed_image(self.latest_image_d405.data)
        d415_image_resized = self._resize_compressed_image(d415_msg.data)

        # Multipart reply: [metadata json, D405 jpeg bytes, D415 jpeg bytes].
        self.socket.send_multipart(
            [
                json.dumps(meta).encode("utf-8"),
                d405_image_resized,
                d415_image_resized,
            ]
        )

    def _reply_error(self, message: str):
        # REP sockets must reply once per request, even on failure.
        self.get_logger().warn(f"ZMQ request not served: {message}")
        self.socket.send_multipart([json.dumps({"error": message}).encode("utf-8")])

    def _publish_picked_trajectory(self):
        if not self.picked_trajectory_waypoints:
            return

        if len(self.picked_trajectory_waypoints) != len(
            self.picked_trajectory_grippers
        ):
            self.get_logger().warn(
                "Picked trajectory pose/gripper lengths differ; skipping publish"
            )
            return

        self._publish_trajectory_bundle(
            [
                (*waypoint, gripper)
                for waypoint, gripper in zip(
                    self.picked_trajectory_waypoints, self.picked_trajectory_grippers
                )
            ]
        )

    def _publish_trajectory_bundle(self, trajectory_waypoints):
        if not trajectory_waypoints:
            return

        path_msg = Path()
        path_msg.header.stamp = self.get_clock().now().to_msg()
        path_msg.header.frame_id = self.base_frame
        poses = []
        gripper_values = []

        for x, y, z, qx, qy, qz, qw, gripper in trajectory_waypoints:
            poses.append(
                PoseStamped(
                    header=path_msg.header,
                    pose=Pose(
                        position=Point(x=x, y=y, z=z),
                        orientation=Quaternion(x=qx, y=qy, z=qz, w=qw),
                    ),
                )
            )
            gripper_values.append(float(gripper))

        path_msg.poses = poses

        bundle_msg = PathFloat32()
        bundle_msg.path = path_msg
        bundle_msg.values = gripper_values
        self.trajectory_vis_pub.publish(path_msg)
        self.trajectory_bundle_pub.publish(bundle_msg)

    def _publish_delta_marker(self, ref, dx, dy, dz, arrow_scale=10.0):
        # Arrow from the current pose position pointing in the (dx, dy, dz)
        # direction, defined by start/end points.
        marker = Marker()
        marker.header.stamp = self.get_clock().now().to_msg()
        marker.header.frame_id = self.base_frame
        marker.ns = "lerobot_action_delta"
        marker.id = 0
        marker.type = Marker.ARROW
        marker.action = Marker.ADD

        start = Point(x=ref["x"], y=ref["y"], z=ref["z"])
        end = Point(
            x=ref["x"] + dx * arrow_scale,
            y=ref["y"] + dy * arrow_scale,
            z=ref["z"] + dz * arrow_scale,
        )
        marker.points = [start, end]

        # scale.x = shaft diameter, scale.y = head diameter, scale.z = head len.
        marker.scale.x = 0.01
        marker.scale.y = 0.02
        marker.scale.z = 0.03
        marker.color.r = 1.0
        marker.color.g = 0.0
        marker.color.b = 0.0
        marker.color.a = 1.0
        self.marker_pub.publish(marker)


def main(args=None):
    rclpy.init(args=args)
    node = LerobotRolloutNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()

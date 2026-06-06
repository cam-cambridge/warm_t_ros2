import copy
import json
import math
from collections import deque

import rclpy
import zmq
from geometry_msgs.msg import Point, PoseStamped
from rclpy.node import Node
from sensor_msgs.msg import CompressedImage
from std_msgs.msg import Float64
from visualization_msgs.msg import Marker


class LerobotRolloutNode(Node):
    def __init__(self):
        super().__init__("lerobot_rollout_node")

        self.declare_parameter("robot_name", "robot2")
        self.robot_name = (
            self.get_parameter("robot_name").get_parameter_value().string_value
        )
        self.base_frame = f"{self.robot_name}/base"

        # Actions are deltas applied to the last observation pose. The result
        # is published as an absolute target pose; the gripper goes separately.
        self.pose_pub = self.create_publisher(PoseStamped, "/lerobot/target_pose", 10)
        self.gripper_pub = self.create_publisher(
            Float64, "/lerobot/gripper_command", 10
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
            "/D405/camera_d405/color/image_raw/compressed",
            self.image_callback_d405,
            10,
        )
        self.image_sub_d415 = self.create_subscription(
            CompressedImage,
            "/D415/camera_d415/color/image_raw/compressed",
            self.image_callback_d415,
            10,
        )
        # Subscribe to robot pose topic
        self.pose_sub = self.create_subscription(
            PoseStamped,
            "/robot2/franka_robot_state_broadcaster/current_pose",
            self.pose_callback,
            10,
        )
        self.pose_buffer = deque(maxlen=100)

        self.gripper_sub = self.create_subscription(
            Float64,
            "/gripper/current_distance",
            self.gripper_callback,
            10,
        )
        self.gripper_buffer = deque(maxlen=100)

        # Absolute (x, y, z, roll, pitch, yaw) + frame of the pose returned by
        # the most recent observation; used as the reference for delta actions.
        self.last_state = None

        # Poll the ZMQ socket for requests without blocking the executor.
        self.zmq_timer = self.create_timer(0.01, self.poll_zmq)

        self.get_logger().info(
            f"LerobotRolloutNode started for robot_name={self.robot_name}"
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

    def pose_callback(self, msg: PoseStamped):
        # PoseStamped carries a header, so match poses by their own timestamp.
        self.pose_buffer.append((self._stamp_to_sec(msg.header), copy.deepcopy(msg)))

    @staticmethod
    def _stamp_to_sec(header) -> float:
        return header.stamp.sec + header.stamp.nanosec * 1e-9

    @staticmethod
    def _find_closest(buffer, target, idx):
        if not buffer:
            return None
        return min(buffer, key=lambda item: abs(item[idx] - target))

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
        # {"type": "action", "action": [x, y, z, roll, pitch, yaw, gripper]}.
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
        if not isinstance(action, (list, tuple)) or len(action) != 7:
            self._reply_error(
                "action must be a 7-element "
                "[dx, dy, dz, droll, dpitch, dyaw, gripper] vector"
            )
            return
        try:
            values = [float(v) for v in action]
        except (TypeError, ValueError):
            self._reply_error("action vector must contain numbers")
            return
        if self.last_state is None:
            self._reply_error(
                "no observation returned yet; cannot apply a delta action"
            )
            return

        dx, dy, dz, droll, dpitch, dyaw, gripper = values
        ref = self.last_state
        abs_x = ref["x"] + dx
        abs_y = ref["y"] + dy
        abs_z = ref["z"] + dz
        abs_roll = ref["roll"] + droll
        abs_pitch = ref["pitch"] + dpitch
        abs_yaw = ref["yaw"] + dyaw
        qx, qy, qz, qw = self._quaternion_from_euler(abs_roll, abs_pitch, abs_yaw)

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

        gripper_msg = Float64()
        gripper_msg.data = gripper * 3
        self.gripper_pub.publish(gripper_msg)

        self._publish_delta_marker(ref, dx, dy, dz)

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
        # (D405 + D415 + matched pose).
        if self.latest_image_d405 is None:
            self._reply_error("no D405 image received yet")
            return

        target_stamp = self.latest_image_d405_stamp

        # Match D415 and pose to D405 by camera/header timestamp.
        d415_match = self._find_closest(self.image_buffer_d415, target_stamp, 0)
        pose_match = self._find_closest(self.pose_buffer, target_stamp, 0)
        gripper_match = self._find_closest(self.gripper_buffer, target_stamp, 0)

        if d415_match is None:
            self._reply_error("no D415 image received yet")
            return
        if pose_match is None:
            self._reply_error("no pose received yet")
            return
        if gripper_match is None:
            self._reply_error("no gripper data received yet")
            return

        d415_stamp, d415_msg = d415_match
        pose_stamp, pose_msg = pose_match
        gripper_stamp, gripper_msg = gripper_match

        pose = pose_msg.pose
        roll, pitch, yaw = self._euler_from_quaternion(
            pose.orientation.x,
            pose.orientation.y,
            pose.orientation.z,
            pose.orientation.w,
        )
        # Remember this pose as the reference for the next delta action.
        self.last_state = {
            "x": pose.position.x,
            "y": pose.position.y,
            "z": pose.position.z,
            "roll": roll,
            "pitch": pitch,
            "yaw": yaw,
            "frame_id": pose_msg.header.frame_id,
        }
        meta = {
            "request": request,
            "d405_stamp": target_stamp,
            "d415_stamp": d415_stamp,
            "d415_dt": d415_stamp - target_stamp,
            "pose_stamp": pose_stamp,
            "pose_dt": pose_stamp - target_stamp,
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

        # Multipart reply: [metadata json, D405 jpeg bytes, D415 jpeg bytes].
        self.socket.send_multipart(
            [
                json.dumps(meta).encode("utf-8"),
                bytes(self.latest_image_d405.data),
                bytes(d415_msg.data),
            ]
        )

    def _reply_error(self, message: str):
        # REP sockets must reply once per request, even on failure.
        self.get_logger().warn(f"ZMQ request not served: {message}")
        self.socket.send_multipart([json.dumps({"error": message}).encode("utf-8")])

    def _publish_delta_marker(self, ref, dx, dy, dz):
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
        # Exaggerate the delta so the arrow is easier to see.
        arrow_scale = 10.0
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

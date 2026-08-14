#!/usr/bin/env python3

import math

import numpy as np
import rclpy
import tf2_geometry_msgs
import tf2_ros
from geometry_msgs.msg import Point, PointStamped, Pose, PoseArray, PoseStamped
from rclpy.node import Node
from rclpy.qos import QoSProfile
from rclpy.time import Time
from scipy.spatial.transform import Rotation
from std_msgs.msg import Float64MultiArray
from std_srvs.srv import Trigger
from visualization_msgs.msg import Marker, MarkerArray


class HandTetherMotionController(Node):
    """Drive EE target location from hand landmarks using 3 tether points."""

    HAND_INDICES = {
        "left": {
            "wrist": 15,
            "index": 19,
            "pinky": 17,
        },
        "right": {
            "wrist": 16,
            "index": 20,
            "pinky": 18,
        },
    }
    RIGHT_HIP_INDEX = 24

    def __init__(self):
        super().__init__("hand_tether_motion_controller")

        qos = QoSProfile(depth=10)

        self.robot_ns = (
            self.declare_parameter("robot_ns", "robot2")
            .get_parameter_value()
            .string_value
        )
        self.arm_topic_ns = (
            self.declare_parameter("arm_topic_ns", "right_arm")
            .get_parameter_value()
            .string_value
        )
        self.hand_side = (
            self.declare_parameter("hand_side", "right")
            .get_parameter_value()
            .string_value
        )
        self.target_frame = (
            self.declare_parameter("target_frame", "right_arm/base_link")
            .get_parameter_value()
            .string_value
        )
        self.landmark_topic = (
            self.declare_parameter("landmark_topic", "/landmark_array")
            .get_parameter_value()
            .string_value
        )
        self.ee_frame = (
            self.declare_parameter(
                "end_effector_frame",
                f"{self.robot_ns}/robotiq_140_robotiq_arg2f_base_link",
            )
            .get_parameter_value()
            .string_value
        )
        self.ee_tether_radius = (
            self.declare_parameter("ee_tether_radius", 0.2)
            .get_parameter_value()
            .double_value
        )
        self.ee_tether_z_offset = (
            self.declare_parameter("ee_tether_z_offset", 0.23)
            .get_parameter_value()
            .double_value
        )
        self.min_ee_height = (
            self.declare_parameter("min_ee_height", 0.10)
            .get_parameter_value()
            .double_value
        )
        self.max_ee_height = (
            self.declare_parameter("max_ee_height", 1.20)
            .get_parameter_value()
            .double_value
        )

        if self.hand_side not in self.HAND_INDICES:
            self.get_logger().warn(
                f"Unsupported hand_side '{self.hand_side}', defaulting to 'left'"
            )
            self.hand_side = "left"

        # Robot tether points in EE frame (for visualization and correspondence).
        self.robot_tether_pub = self.create_publisher(
            MarkerArray, f"{self.robot_ns}/tether_points", qos
        )

        # Human target tether points for arm controller (flattened xyz triplets).
        self.arm_tether_pub = self.create_publisher(
            Float64MultiArray, f"{self.arm_topic_ns}/tether_points", qos
        )

        # Visualization in world frame.
        self.arm_tether_vis_pub = self.create_publisher(
            MarkerArray, f"{self.arm_topic_ns}/tether_points_vis", qos
        )
        self.tether_vis_pub = self.create_publisher(
            MarkerArray, "tether_points_vis", qos
        )

        # Gate publishing to controller-facing tether_points topic.
        self.tether_publish_enabled = False
        self.tether_gate_service = self.create_service(
            Trigger,
            "hand_tether_motion_controller/toggle_tether_publish",
            self.toggle_tether_publish_callback,
        )

        self.landmark_sub = self.create_subscription(
            PoseArray, self.landmark_topic, self.landmark_callback, qos
        )
        self.current_pose_sub = self.create_subscription(
            PoseStamped,
            f"/{self.robot_ns}/franka_robot_state_broadcaster/current_pose",
            self.current_pose_callback,
            qos,
        )

        self.hand_points_pose_pub = self.create_publisher(
            PoseArray, "/retarget_points_right", qos
        )

        self.current_pose = None
        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)

        self.get_logger().info(
            "hand_tether_motion_controller started: "
            f"landmarks={self.landmark_topic}, hand_side={self.hand_side}, "
            f"robot_pose=/{self.robot_ns}/franka_robot_state_broadcaster/current_pose"
        )
        self.get_logger().info(
            "Tether publish gate initialized: enabled=false "
            "(service: hand_tether_motion_controller/toggle_tether_publish)"
        )

    def toggle_tether_publish_callback(self, request, response):
        del request
        self.tether_publish_enabled = not self.tether_publish_enabled
        state = "enabled" if self.tether_publish_enabled else "disabled"
        response.success = True
        response.message = f"tether_points publishing {state}"
        self.get_logger().info(response.message)
        return response

    def current_pose_callback(self, msg: PoseStamped):
        self.current_pose = msg

    def _clamp_height(self, z_value: float) -> float:
        return max(self.min_ee_height, min(self.max_ee_height, z_value))

    def _publish_robot_tether_points(self):
        radius = self.ee_tether_radius
        num_tether_points = 4
        offsets = [
            (
                radius * math.cos(-i * (2.0 * math.pi / num_tether_points)),
                radius * math.sin(-i * (2.0 * math.pi / num_tether_points)),
                0.0,
            )
            for i in range(num_tether_points)
        ]

        marker_array = MarkerArray()
        robot_markers = []
        now_msg = self.get_clock().now().to_msg()

        colors = [
            (0.0, 1.0, 0.0),  # green
            (0.0, 0.0, 1.0),  # blue
            (1.0, 0.0, 0.0),  # red
            (1.0, 1.0, 0.0),  # yellow
        ]
        for i, (dx, dy, dz) in enumerate(offsets):
            marker = Marker()
            marker.header.frame_id = (
                f"{self.robot_ns}/robotiq_140_robotiq_arg2f_base_link"
            )
            marker.header.stamp = self.get_clock().now().to_msg()
            marker.ns = "robot_tether_points"
            marker.id = i
            marker.type = Marker.SPHERE
            marker.action = Marker.ADD
            marker.pose.position.x = dx
            marker.pose.position.y = dy
            marker.pose.position.z = dz + self.ee_tether_z_offset
            marker.pose.orientation.w = 1.0
            marker.scale.x = 0.01
            marker.scale.y = 0.01
            marker.scale.z = 0.01
            marker.color.r = colors[i][0]
            marker.color.g = colors[i][1]
            marker.color.b = colors[i][2]
            marker.color.a = 1.0
            robot_markers.append(marker)

        marker_array.markers = robot_markers

        self.robot_tether_pub.publish(marker_array)

    def landmark_callback(self, msg: PoseArray):
        self._publish_robot_tether_points()

        indices = self.HAND_INDICES[self.hand_side]
        required = [indices["wrist"], indices["index"], indices["pinky"]]

        landmark_poses = list(msg.poses)
        if len(landmark_poses) <= max(required + [self.RIGHT_HIP_INDEX]):
            self.get_logger().warn(
                (
                    f"Landmark array too short ({len(landmark_poses)}) for hand indices "
                    f"{required} and right hip index {self.RIGHT_HIP_INDEX}"
                ),
                throttle_duration_sec=1.0,
            )
            return

        scale_factor = 1.4

        # Re-base points so right hip is the origin in the hip frame.
        right_hip_x = landmark_poses[self.RIGHT_HIP_INDEX].position.x * scale_factor
        right_hip_y = landmark_poses[self.RIGHT_HIP_INDEX].position.y * scale_factor
        right_hip_z = landmark_poses[self.RIGHT_HIP_INDEX].position.z
        hand_points = []
        for idx in required:
            hand_point = PointStamped()
            hand_point.header = msg.header
            hand_point.header.stamp = Time().to_msg()
            hand_point.header.frame_id = self.target_frame

            hand_point.point = landmark_poses[idx].position
            hand_point.point.x = hand_point.point.x * scale_factor - right_hip_x
            hand_point.point.y = hand_point.point.y * scale_factor - right_hip_y
            hand_point.point.z = hand_point.point.z - right_hip_z - 0.2
            hand_points.append(hand_point)

        # Resample tether points from hand points onto a horizontal plane
        # (parallel to the ground plane) and clamp height by configured limits.
        plane_z = self._clamp_height(
            sum(point.point.z for point in hand_points) / len(hand_points)
        )
        tether_points = []
        num_hand_points = 4
        for i in range(num_hand_points):
            tether_point = PointStamped()
            tether_point.header = hand_points[0].header

            index_to_pinky_vector = np.array(
                [
                    hand_points[2].point.x - hand_points[1].point.x,
                    hand_points[2].point.y - hand_points[1].point.y,
                    0.0,
                ]
            )
            index_to_pinky_vector = index_to_pinky_vector / np.linalg.norm(
                index_to_pinky_vector
            )

            center_of_hand = [
                sum([p.point.x for p in hand_points]) / len(hand_points),
                sum([p.point.y for p in hand_points]) / len(hand_points),
                plane_z,
            ]

            angle = (
                i * (2.0 * math.pi / num_hand_points) + 90.0 / 180.0 * math.pi
            )  # offset by 90 degrees for better alignment
            radius = self.ee_tether_radius
            rotated_vector = [
                index_to_pinky_vector[0] * math.cos(angle)
                - index_to_pinky_vector[1] * math.sin(angle),
                index_to_pinky_vector[0] * math.sin(angle)
                + index_to_pinky_vector[1] * math.cos(angle),
                0.0,
            ]
            rotated_vector = np.array(rotated_vector) * radius
            tether_point_xyz = np.array(center_of_hand) + np.array(rotated_vector)

            tether_point.point.x = tether_point_xyz[0]
            tether_point.point.y = tether_point_xyz[1]
            tether_point.point.z = plane_z
            tether_points.append(tether_point)

        tether_msg = Float64MultiArray()
        vis_markers = MarkerArray()
        vis_marker_list = []
        now_msg = self.get_clock().now().to_msg()

        colors = [
            (0.0, 1.0, 0.0),  # green
            (0.0, 0.0, 1.0),  # blue
            (1.0, 0.0, 0.0),  # red
            (1.0, 1.0, 0.0),  # yellow
        ]

        try:
            transform = self.tf_buffer.lookup_transform(
                f"robot2/world",
                f"right_arm/base_link",
                rclpy.time.Time.from_msg(msg.header.stamp),
            )
        except tf2_ros.LookupException as e:
            self.get_logger().warn(
                f"Transform lookup failed: {e}", throttle_duration_sec=1.0
            )
            return
        for i, tether_point in enumerate(tether_points):
            point_stamped = tf2_geometry_msgs.do_transform_point(
                PointStamped(
                    header=tf2_ros.Header(frame_id=msg.header.frame_id),
                    point=Point(
                        x=tether_point.point.x,
                        y=tether_point.point.y,
                        z=tether_point.point.z,
                    ),
                ),
                transform,
            ).point
            tether_msg.data.extend(
                [
                    point_stamped.x,
                    point_stamped.y,
                    point_stamped.z,
                ]
            )

            marker = Marker()
            marker.header.frame_id = self.target_frame
            marker.header.stamp = self.get_clock().now().to_msg()
            marker.ns = "resampled_tether_points"
            marker.id = i
            marker.type = Marker.SPHERE
            marker.action = Marker.ADD
            marker.pose.position.x = tether_point.point.x
            marker.pose.position.y = tether_point.point.y
            marker.pose.position.z = tether_point.point.z
            marker.pose.orientation.w = 1.0
            marker.scale.x = 0.015
            marker.scale.y = 0.015
            marker.scale.z = 0.015
            marker.color.r = colors[i][0]
            marker.color.g = colors[i][1]
            marker.color.b = colors[i][2]
            marker.color.a = 1.0
            vis_marker_list.append(marker)

        hand_points_pose_array = PoseArray()
        hand_points_pose_array.header.frame_id = self.target_frame
        hand_points_pose_array.header.stamp = now_msg

        for i, hand_point in enumerate(hand_points):
            hand_marker = Marker()
            hand_marker.header.frame_id = self.target_frame
            hand_marker.header.stamp = self.get_clock().now().to_msg()
            hand_marker.ns = "hand_points"
            hand_marker.id = 1000 + i
            hand_marker.type = Marker.SPHERE
            hand_marker.action = Marker.ADD
            hand_marker.pose.position.x = hand_point.point.x
            hand_marker.pose.position.y = hand_point.point.y
            hand_marker.pose.position.z = hand_point.point.z
            hand_marker.pose.orientation.w = 1.0
            hand_marker.scale.x = 0.012
            hand_marker.scale.y = 0.012
            hand_marker.scale.z = 0.012
            hand_marker.color.r = 0.0
            hand_marker.color.g = 0.4
            hand_marker.color.b = 1.0
            hand_marker.color.a = 1.0
            vis_marker_list.append(hand_marker)

            hand_pose = Pose()
            hand_pose.position = hand_point.point
            hand_pose.orientation.w = 1.0
            hand_points_pose_array.poses.append(hand_pose)

        vis_markers.markers = vis_marker_list

        self.hand_points_pose_pub.publish(hand_points_pose_array)

        if self.tether_publish_enabled:
            self.arm_tether_pub.publish(tether_msg)
        self.arm_tether_vis_pub.publish(vis_markers)
        self.tether_vis_pub.publish(vis_markers)


def main(args=None):
    rclpy.init(args=args)
    node = HandTetherMotionController()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()

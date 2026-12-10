#!/usr/bin/env python3

import math

import rclpy
import tf2_geometry_msgs
import tf2_ros
from geometry_msgs.msg import Point, PointStamped, Pose, PoseArray, PoseStamped
from nav_msgs.msg import Path
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from rclpy.time import Time
from scipy.spatial.transform import Rotation
from std_msgs.msg import Float64, Float64MultiArray, Header
from std_srvs.srv import SetBool, Trigger
from visualization_msgs.msg import Marker, MarkerArray

from example_msgs.msg import PathFloat32


def quaternion_angle(q1, q2) -> float:
    """
    Returns the shortest angular difference [rad]
    between two unit quaternions.
    """

    dot = q1.x * q2.x + q1.y * q2.y + q1.z * q2.z + q1.w * q2.w

    # q and -q represent the same rotation
    dot = abs(dot)

    # numerical safety
    dot = max(min(dot, 1.0), -1.0)

    return 2.0 * math.acos(dot)


def pose_cost(
    current_pose: Pose,
    candidate_pose: Pose,
    position_weight: float = 1.0,
    orientation_weight: float = 0.5,
) -> float:
    """
    Combined SE(3) distance metric.
    """

    dx = current_pose.position.x - candidate_pose.position.x
    dy = current_pose.position.y - candidate_pose.position.y
    dz = current_pose.position.z - candidate_pose.position.z

    position_error_sq = dx * dx + dy * dy + dz * dz

    theta = quaternion_angle(current_pose.orientation, candidate_pose.orientation)

    orientation_error_sq = theta * theta

    return (
        position_weight * position_error_sq + orientation_weight * orientation_error_sq
    )


def find_closest_path_index(
    current_pose: Pose,
    path: Path,
    position_weight: float = 1.0,
    orientation_weight: float = 0.5,
) -> int:

    if len(path.poses) == 0:
        return -1

    best_idx = 0
    best_cost = float("inf")

    for i, pose_stamped in enumerate(path.poses):

        cost = pose_cost(
            current_pose=current_pose,
            candidate_pose=pose_stamped.pose,
            position_weight=position_weight,
            orientation_weight=orientation_weight,
        )

        if cost < best_cost:
            best_cost = cost
            best_idx = i

    return best_idx


class EEMotionController(Node):
    def __init__(self):
        super().__init__("ee_motion_controller")

        qos = QoSProfile(depth=10)

        self.robot_ns = "robot2"
        arm_mapping = {
            "robot1": "left_arm",
            "robot2": "right_arm",
        }

        self.robot2_arm_tether_target_pub = self.create_publisher(
            MarkerArray, f"{self.robot_ns}/tether_points", qos
        )
        self.right_arm_tethering_point_pub = self.create_publisher(
            Float64MultiArray, f"{arm_mapping[self.robot_ns]}/tether_points", qos
        )
        self.right_arm_tethering_point_vis_pub = self.create_publisher(
            MarkerArray, f"{arm_mapping[self.robot_ns]}/tether_points_vis", qos
        )
        # We are the sole publisher of robot2/tether_points, so keep a local
        # cache of what we last published instead of subscribing to the topic.
        self.latest_robot_tether_points = None

        # Autonomy gate controls whether target points are published to the
        # controller-facing topic right_arm/tether_points.
        self.autonomy_gate_enabled = False
        self.autonomy_gate_service = self.create_service(
            SetBool,
            "ee_motion_controller/set_autonomy_gate",
            self.set_autonomy_gate_callback,
        )
        self.go_to_current_pose_service = self.create_service(
            Trigger,
            "setGoToCurrentPose",
            self.set_go_to_current_pose_callback,
        )

        self.target_trajectory_sub = self.create_subscription(
            PathFloat32,
            "/lerobot/target_trajectory_bundle",
            self.target_trajectory_callback,
            qos,
        )
        self.gripper_command_pub = self.create_publisher(
            Float64, "/lerobot/gripper_command", qos
        )
        self.min_lookahead_points = 1
        self.max_lookahead_points = 3
        self.lookahead_points = 2
        self.speed_for_max_lookahead = 0.3  # m/s
        self.current_speed_mps = 0.0
        self.prev_pose_for_speed = None
        self.prev_pose_time = None
        self.latest_target_trajectory = None

        self.current_pose_sub = self.create_subscription(
            PoseStamped,
            f"/{self.robot_ns}/franka_robot_state_broadcaster/current_pose",
            self.current_pose_callback,
            QoSProfile(depth=10, reliability=ReliabilityPolicy.BEST_EFFORT),
        )
        self.current_pose = None

        # Control loop timer
        self.control_loop_timer = self.create_timer(0.1, self.control_loop)

        self.robot_ns = "robot2"
        self.end_effector_frame = f"{self.robot_ns}/robotiq_140_robotiq_arg2f_base_link"
        self.end_effector_z_offset = 0.23  # distance from end effector frame to the tether point in the z direction
        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)
        self.get_logger().info(
            "Autonomy gate initialized: enabled=false "
            "(service: ee_motion_controller/set_autonomy_gate)"
        )

    def set_autonomy_gate_callback(self, request, response):
        self.autonomy_gate_enabled = not self.autonomy_gate_enabled
        state = "enabled" if self.autonomy_gate_enabled else "disabled"
        response.success = True
        response.message = f"Autonomy gate is {state}"
        self.get_logger().info(response.message)
        return response

    def set_go_to_current_pose_callback(self, request, response):
        del request

        if (
            self.latest_robot_tether_points is None
            or len(self.latest_robot_tether_points.markers) == 0
        ):
            response.success = False
            response.message = "No robot tether_points received yet"
            return response

        target_frame = f"{self.robot_ns}/base"
        tether_msg = Float64MultiArray()
        tether_marker_array = MarkerArray()
        tether_markers = []

        try:
            for i, marker in enumerate(self.latest_robot_tether_points.markers):
                point_stamped = PointStamped()
                point_stamped.header = marker.header
                point_stamped.point = marker.pose.position

                transform = self.tf_buffer.lookup_transform(
                    target_frame,
                    point_stamped.header.frame_id,
                    Time(),
                )
                transformed_point = tf2_geometry_msgs.do_transform_point(
                    point_stamped, transform
                )

                tx = transformed_point.point.x
                ty = transformed_point.point.y
                tz = transformed_point.point.z
                tether_msg.data.extend([tx, ty, tz])

                tether_marker = Marker()
                tether_marker.header.frame_id = target_frame
                tether_marker.header.stamp = self.get_clock().now().to_msg()
                tether_marker.ns = "tether_points"
                tether_marker.id = i
                tether_marker.type = Marker.SPHERE
                tether_marker.action = Marker.ADD
                tether_marker.pose.position.x = tx
                tether_marker.pose.position.y = ty
                tether_marker.pose.position.z = tz
                tether_marker.pose.orientation.w = 1.0
                tether_marker.scale.x = 0.01
                tether_marker.scale.y = 0.01
                tether_marker.scale.z = 0.01
                tether_marker.color.r = 0.0
                tether_marker.color.g = 1.0
                tether_marker.color.b = 0.0
                tether_marker.color.a = 1.0
                tether_markers.append(tether_marker)
        except Exception as exc:
            response.success = False
            response.message = f"Transform failed: {exc}"
            self.get_logger().warn(response.message)
            return response

            tether_marker_array.markers = tether_markers
        self.right_arm_tethering_point_pub.publish(tether_msg)
        self.right_arm_tethering_point_vis_pub.publish(tether_marker_array)

        response.success = True
        response.message = (
            f"Published {len(self.latest_robot_tether_points.markers)} tether points "
            f"in {target_frame}"
        )
        self.get_logger().info(response.message)
        return response

    def current_pose_callback(self, msg):
        now = self.get_clock().now()
        if self.prev_pose_for_speed is not None and self.prev_pose_time is not None:
            dt = (now - self.prev_pose_time).nanoseconds / 1e9
            if dt > 1e-6:
                dx = msg.pose.position.x - self.prev_pose_for_speed.position.x
                dy = msg.pose.position.y - self.prev_pose_for_speed.position.y
                dz = msg.pose.position.z - self.prev_pose_for_speed.position.z
                instant_speed = math.sqrt(dx * dx + dy * dy + dz * dz) / dt
                # Light smoothing to reduce jitter in lookahead changes.
                self.current_speed_mps = (
                    0.8 * self.current_speed_mps + 0.2 * instant_speed
                )

        self.prev_pose_for_speed = msg.pose
        self.prev_pose_time = now
        self.current_pose = msg
        self.current_pose.header.stamp = now.to_msg()

    def _dynamic_lookahead_points(self) -> int:
        if self.speed_for_max_lookahead <= 0.0:
            return self.lookahead_points

        if self.current_speed_mps < self.speed_for_max_lookahead:
            dynamic_lookahead = min(
                self.max_lookahead_points, self.lookahead_points + 1
            )
        else:
            dynamic_lookahead = max(
                self.min_lookahead_points, self.lookahead_points - 1
            )
            speed_ratio = 0.0  # avoid jitter when nearly stationary

        self.lookahead_points = dynamic_lookahead
        return int(round(dynamic_lookahead))

    def target_trajectory_callback(self, msg):
        if len(msg.path.poses) == 0:
            return

        if len(msg.values) != len(msg.path.poses):
            self.get_logger().warn(
                "Received trajectory bundle with mismatched pose/gripper lengths; skipping update"
            )
            return

        if self.latest_target_trajectory is not None:
            # find closest point in the old trajectory to the new trajectory's first point
            first_point = msg.path.poses[0].pose
            closest_idx = find_closest_path_index(
                current_pose=first_point,
                path=self.latest_target_trajectory.path,
                position_weight=1.0,
                orientation_weight=0.25,
            )

            # trim the old trajectory to only include points after the closest point
            self.latest_target_trajectory.path.poses = (
                self.latest_target_trajectory.path.poses[closest_idx:]
            )
            self.latest_target_trajectory.values = self.latest_target_trajectory.values[
                closest_idx:
            ]

            # merge the new trajectory with the old trajectory
            poses = []
            gripper_values = []
            for i in range(
                max(
                    len(self.latest_target_trajectory.path.poses),
                    len(msg.path.poses),
                )
            ):
                old_pose = (
                    self.latest_target_trajectory.path.poses[i]
                    if i < len(self.latest_target_trajectory.path.poses)
                    else msg.path.poses[i]
                )
                new_pose = (
                    msg.path.poses[i]
                    if i < len(msg.path.poses)
                    else self.latest_target_trajectory.path.poses[i]
                )
                merged_pose = PoseStamped()
                merged_pose.header = Header()
                merged_pose.header.stamp = msg.path.header.stamp
                merged_pose.header.frame_id = msg.path.header.frame_id
                merged_pose.pose.position.x = (
                    old_pose.pose.position.x + new_pose.pose.position.x
                ) / 2.0
                merged_pose.pose.position.y = (
                    old_pose.pose.position.y + new_pose.pose.position.y
                ) / 2.0
                merged_pose.pose.position.z = (
                    old_pose.pose.position.z + new_pose.pose.position.z
                ) / 2.0

                # Merge quaternions by averaging and normalizing
                old_q = old_pose.pose.orientation
                new_q = new_pose.pose.orientation
                merged_q_x = (old_q.x + new_q.x) / 2.0
                merged_q_y = (old_q.y + new_q.y) / 2.0
                merged_q_z = (old_q.z + new_q.z) / 2.0
                merged_q_w = (old_q.w + new_q.w) / 2.0

                # Normalize the quaternion
                norm = math.sqrt(
                    merged_q_x**2 + merged_q_y**2 + merged_q_z**2 + merged_q_w**2
                )
                merged_pose.pose.orientation.x = merged_q_x / norm
                merged_pose.pose.orientation.y = merged_q_y / norm
                merged_pose.pose.orientation.z = merged_q_z / norm
                merged_pose.pose.orientation.w = merged_q_w / norm
                poses.append(merged_pose)

                old_gripper = (
                    self.latest_target_trajectory.values[i]
                    if i < len(self.latest_target_trajectory.values)
                    else msg.values[i]
                )
                new_gripper = (
                    msg.values[i]
                    if i < len(msg.values)
                    else self.latest_target_trajectory.values[i]
                )
                gripper_values.append(0.5 * (old_gripper + new_gripper))

            self.latest_target_trajectory.path.header = msg.path.header
            self.latest_target_trajectory.path.poses = poses
            self.latest_target_trajectory.values = gripper_values
        else:
            self.latest_target_trajectory = msg

    def control_loop(self):
        if self.current_pose is None or self.latest_target_trajectory is None:
            return

        # Check if pose and trajectory are not too stale
        now = self.get_clock().now()
        pose_age = (
            now - Time.from_msg(self.current_pose.header.stamp)
        ).nanoseconds / 1e9
        trajectory_age = (
            now - Time.from_msg(self.latest_target_trajectory.path.header.stamp)
        ).nanoseconds / 1e9
        max_age = 6.0  # seconds

        if pose_age > max_age or trajectory_age > max_age:
            self.get_logger().warn(
                f"Data too stale: pose_age={pose_age:.3f}s, trajectory_age={trajectory_age:.3f}s",
                throttle_duration_sec=1.0,
            )
            return

        target_path = self.latest_target_trajectory.path
        current_pose = self.current_pose.pose
        closest_idx = find_closest_path_index(
            current_pose,
            target_path,
            position_weight=1.0,
            orientation_weight=0.25,
        )

        lookahead_points = self._dynamic_lookahead_points()
        self.get_logger().info(
            f"Closest path index: {closest_idx}, Lookahead points: {lookahead_points}, current_speed_mps: {self.current_speed_mps:.3f}",
            throttle_duration_sec=0.5,
        )

        # Find index where trajectory drops below table (z < 0)
        below_table_idx = len(target_path.poses) - 1  # default to end of path
        for i, pose_stamped in enumerate(target_path.poses):
            if pose_stamped.pose.position.z < 0:
                below_table_idx = i
                break

        target_idx = min(closest_idx + lookahead_points, below_table_idx)

        waypoint = target_path.poses[target_idx].pose

        if len(self.latest_target_trajectory.values) != len(target_path.poses):
            self.get_logger().warn(
                "Stored trajectory bundle has mismatched pose/gripper lengths; skipping control iteration"
            )
            return

        gripper_command = float(self.latest_target_trajectory.values[closest_idx])

        # msg is in robot/world frame
        px = waypoint.position.x
        py = waypoint.position.y
        pz = waypoint.position.z

        # Extract rotation from orientation
        qx = waypoint.orientation.x
        qy = waypoint.orientation.y
        qz = waypoint.orientation.z
        qw = waypoint.orientation.w
        rotation = Rotation.from_quat([qx, qy, qz, qw])

        radius = 0.2
        offsets = [
            (radius, 0.0, 0.0),
            (-radius * 0.5, radius * 0.866, 0.0),
            (-radius * 0.5, -radius * 0.866, 0.0),
        ]

        marker_array = MarkerArray()
        robot_markers = []
        tether_msg = Float64MultiArray()
        tether_marker_array = MarkerArray()
        tether_markers = []

        for i, (dx, dy, dz) in enumerate(offsets):
            # tether point on the robot in end effector frame
            marker = Marker()
            marker.header.frame_id = self.end_effector_frame
            marker.header.stamp = self.get_clock().now().to_msg()
            marker.ns = "robot_tether_points"
            marker.id = i
            marker.type = Marker.SPHERE
            marker.action = Marker.ADD
            marker.pose.position.x = dx
            marker.pose.position.y = dy
            marker.pose.position.z = dz + self.end_effector_z_offset
            marker.pose.orientation.w = 1.0
            marker.scale.x = 0.01
            marker.scale.y = 0.01
            marker.scale.z = 0.01
            marker.color.r = 1.0
            marker.color.g = 0.0
            marker.color.b = 0.0
            marker.color.a = 1.0
            robot_markers.append(marker)

            # Apply rotation to offset
            rotated_offset = rotation.apply([dx, dy, dz])
            tx = px + rotated_offset[0]
            ty = py + rotated_offset[1]
            tz = pz + rotated_offset[2]

            # tether point in robot/world frame
            tether_msg.data.extend([tx, ty, tz])

            tether_marker = Marker()
            tether_marker.header.frame_id = "robot2/world"
            tether_marker.header.stamp = self.get_clock().now().to_msg()
            tether_marker.ns = "tether_points"
            tether_marker.id = i
            tether_marker.type = Marker.SPHERE
            tether_marker.action = Marker.ADD
            tether_marker.pose.position.x = tx
            tether_marker.pose.position.y = ty
            tether_marker.pose.position.z = tz
            tether_marker.pose.orientation.w = 1.0
            tether_marker.scale.x = 0.01
            tether_marker.scale.y = 0.01
            tether_marker.scale.z = 0.01
            tether_marker.color.r = 0.0
            tether_marker.color.g = 1.0
            tether_marker.color.b = 0.0
            tether_marker.color.a = 1.0
            tether_markers.append(tether_marker)

        marker_array.markers = robot_markers
        tether_marker_array.markers = tether_markers
        self.latest_robot_tether_points = marker_array
        self.robot2_arm_tether_target_pub.publish(marker_array)
        gripper_msg = Float64()

        gripper_msg.data = gripper_command * 1.3
        self.gripper_command_pub.publish(gripper_msg)
        if self.autonomy_gate_enabled:
            self.right_arm_tethering_point_pub.publish(tether_msg)
        self.right_arm_tethering_point_vis_pub.publish(tether_marker_array)


def main(args=None):
    rclpy.init(args=args)
    node = EEMotionController()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()

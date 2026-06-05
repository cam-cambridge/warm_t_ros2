#!/usr/bin/env python3

import rclpy
import tf2_geometry_msgs
import tf2_ros
from geometry_msgs.msg import Point, PointStamped, PoseStamped
from rclpy.node import Node
from rclpy.qos import QoSProfile
from rclpy.time import Time
from scipy.spatial.transform import Rotation
from std_msgs.msg import Float64MultiArray, Header
from std_srvs.srv import SetBool, Trigger
from visualization_msgs.msg import Marker, MarkerArray


class EEMotionController(Node):
    def __init__(self):
        super().__init__("ee_motion_controller")

        qos = QoSProfile(depth=10)

        self.robot2_arm_tether_target_pub = self.create_publisher(
            MarkerArray, "robot2/tether_points", qos
        )
        self.right_arm_tethering_point_pub = self.create_publisher(
            Float64MultiArray, "right_arm/tether_points", qos
        )
        self.right_arm_tethering_point_vis_pub = self.create_publisher(
            MarkerArray, "right_arm/tether_points_vis", qos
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

        self.target_pose_sub = self.create_subscription(
            PoseStamped, "/lerobot/target_pose", self.target_pose_callback, qos
        )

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
                tether_marker_array.markers.append(tether_marker)
        except Exception as exc:
            response.success = False
            response.message = f"Transform failed: {exc}"
            self.get_logger().warn(response.message)
            return response

        self.right_arm_tethering_point_pub.publish(tether_msg)
        self.right_arm_tethering_point_vis_pub.publish(tether_marker_array)

        response.success = True
        response.message = (
            f"Published {len(self.latest_robot_tether_points.markers)} tether points "
            f"in {target_frame}"
        )
        self.get_logger().info(response.message)
        return response

    def target_pose_callback(self, msg):
        # msg is in robot/world frame
        px = msg.pose.position.x
        py = msg.pose.position.y
        pz = msg.pose.position.z

        # Extract rotation from orientation
        qx = msg.pose.orientation.x
        qy = msg.pose.orientation.y
        qz = msg.pose.orientation.z
        qw = msg.pose.orientation.w
        rotation = Rotation.from_quat([qx, qy, qz, qw])

        radius = 0.05
        offsets = [
            (radius, 0.0, 0.0),
            (-radius * 0.5, radius * 0.866, 0.0),
            (-radius * 0.5, -radius * 0.866, 0.0),
        ]

        marker_array = MarkerArray()
        tether_msg = Float64MultiArray()
        tether_marker_array = MarkerArray()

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
            marker_array.markers.append(marker)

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
            tether_marker_array.markers.append(tether_marker)

        self.latest_robot_tether_points = marker_array
        self.robot2_arm_tether_target_pub.publish(marker_array)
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

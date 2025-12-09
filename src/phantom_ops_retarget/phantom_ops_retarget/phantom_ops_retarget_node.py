"""ROS2 node that retargets landmark PoseArray into a PointCloud of 3D points."""
import rclpy
from rclpy.node import Node

from geometry_msgs.msg import PoseArray
from geometry_msgs.msg import Point
from visualization_msgs.msg import Marker, MarkerArray
from std_msgs.msg import String
from rclpy.qos import QoSProfile, DurabilityPolicy, ReliabilityPolicy

import numpy as np

from phantom_ops_retarget.utils import fk
from visualization_msgs.msg import Marker
from copy import deepcopy
from geometry_msgs.msg import Pose
from urdf_parser_py.urdf import URDF


class PhantomOpsRetarget(Node):
    def __init__(self):
        super().__init__('phantom_ops_retarget')
        qos = QoSProfile(depth=10)
        # subscribes to PoseArray published by example_pubsub broadcaster
        self.sub = self.create_subscription(
            PoseArray, 'landmark_array', self._cb_landmarks, qos)
        # publishes a PointCloud message containing the 3D points
        self.pub = self.create_publisher(PoseArray, 'retarget_points', qos)
        self.marker_pub = self.create_publisher(
            MarkerArray, 'retarget_marker', qos)
        self.get_logger().info('phantom_ops_retarget node started; listening on "landmark_array"')

        qos.durability = DurabilityPolicy.TRANSIENT_LOCAL
        qos.reliability = ReliabilityPolicy.RELIABLE
        self.urdf_sub = self.create_subscription(
            String,
            'robot_description',
            self.urdf_callback,
            qos
        )

        self.robot_arm_length = None

    def urdf_callback(self, msg: String):
        self.get_logger().info(f'Received URDF of length {len(msg.data)}')
        self.get_logger().info(f'received data: {msg.data}')

        poses = []
        for link_number in range(9):
            link_name = f'panda_link{link_number}'

            urdf = URDF.from_xml_string(msg.data)
            self.get_logger().info(f'urdf: {urdf}')
            self.get_logger().info(
                f'Available links: {[link.name for link in urdf.links]}')

            T = fk(urdf, {}, 'world', link_name)
            self.get_logger().info(f'Transform to {link_name}:\n{T}')
            pos = T[0:3, 3]
            self.get_logger().info(
                f'Position of {link_name}: x={pos[0]}, y={pos[1]}, z={pos[2]}')
            poses.append(pos)

        poses = np.array(poses)
        distances = np.linalg.norm(poses[1:] - poses[:-1], axis=1)
        self.robot_arm_length = np.sum(distances)
        self.get_logger().info(
            f'Calculated arm length: {self.robot_arm_length} meters')

    def _cb_landmarks(self, msg: PoseArray):
        if self.robot_arm_length is None:
            self.get_logger().warn(
                'Robot arm length not yet known; cannot retarget landmarks.')
            return

        len_poses = len(msg.poses)
        left_arm_poses = msg.poses[:len_poses//2]
        right_arm_poses = msg.poses[len_poses//2:]

        left_arm_xyz = np.array(
            [[pose.position.x, pose.position.y, pose.position.z] for pose in left_arm_poses])
        right_arm_xyz = np.array(
            [[pose.position.x, pose.position.y, pose.position.z] for pose in right_arm_poses])
        left_arm_length = np.sum(np.linalg.norm(
            left_arm_xyz[1:] - left_arm_xyz[:-1], axis=1))
        right_arm_length = np.sum(np.linalg.norm(
            right_arm_xyz[1:] - right_arm_xyz[:-1], axis=1))

        left_arm_length_scale_factor = self.robot_arm_length / \
            left_arm_length if left_arm_length > 0 else 1.0
        right_arm_length_scale_factor = self.robot_arm_length / \
            right_arm_length if right_arm_length > 0 else 1.0
        self.get_logger().info(
            f'Left arm length: {left_arm_length} meters, scale factor: {left_arm_length_scale_factor}')
        self.get_logger().info(
            f'Right arm length: {right_arm_length} meters, scale factor: {right_arm_length_scale_factor}')

        retarget_msg = PoseArray()
        retarget_msg.header = msg.header
        new_poses = []

        def _scale_and_recalc_world(arm_poses, arm_xyz, scale_factor):
            if len(arm_poses) == 0 or len(arm_xyz) == 0:
                return
            hip_pos = arm_xyz[0]
            for pose, point in zip(arm_poses, arm_xyz):
                new_pose = deepcopy(pose)
                rel = np.array(point) - np.array(hip_pos)
                scaled_rel = rel * float(scale_factor)
                new_world = np.array(hip_pos) + scaled_rel
                new_pose.position.x = float(new_world[0])
                new_pose.position.y = float(new_world[1])
                new_pose.position.z = float(new_world[2])
                new_poses.append(new_pose)

        _scale_and_recalc_world(
            left_arm_poses, left_arm_xyz, left_arm_length_scale_factor)
        _scale_and_recalc_world(
            right_arm_poses, right_arm_xyz, right_arm_length_scale_factor)

        retarget_msg.poses = new_poses
        self.pub.publish(retarget_msg)
        self.get_logger().info(f'Published {len(new_poses)} retargeted poses')

        marker_array = pose_array_to_marker_array(retarget_msg)
        self.marker_pub.publish(marker_array)
        self.get_logger().info('Published retargeted marker array')


def pose_array_to_marker_array(pose_array: PoseArray) -> MarkerArray:
    marker = Marker()
    marker.header = pose_array.header
    marker.type = Marker.SPHERE_LIST
    marker.action = Marker.ADD
    marker.scale.x = 0.02  # sphere diameter
    marker.scale.y = 0.02
    marker.scale.z = 0.02
    marker.color.a = 1.0  # fully opaque
    marker.color.r = 0.0
    marker.color.g = 1.0
    marker.color.b = 0.0

    for pose in pose_array.poses:
        point = Point()
        point.x = pose.position.x
        point.y = pose.position.y
        point.z = pose.position.z
        marker.points.append(point)

    marker_array = MarkerArray()
    marker_array.markers.append(marker)

    return marker_array


def main(args=None):
    rclpy.init(args=args)
    node = PhantomOpsRetarget()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()

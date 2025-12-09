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
    LEFT_ARM_POSE_INDEX = [
        23, 11, 13, 15, 17, 19, 21
    ]
    RIGHT_ARM_POSE_INDEX = [
        x + 1 for x in LEFT_ARM_POSE_INDEX
    ]
    ALL_POSE_INDEX = LEFT_ARM_POSE_INDEX + RIGHT_ARM_POSE_INDEX
    LEFT_ARM_LINKAGES = [
        (23, 11), (11, 13), (13, 15), (15, 17), (17, 19), (19, 15), (15, 21)
    ]
    RIGHT_ARM_LINKAGES = [
        (x + 1, y + 1) for (x, y) in LEFT_ARM_LINKAGES
    ]
    BODY_LINKAGES = [(23, 24), (11, 12)]

    def __init__(self):
        super().__init__('phantom_ops_retarget')
        qos = QoSProfile(depth=10)
        # subscribes to PoseArray published by example_pubsub broadcaster
        self.sub = self.create_subscription(
            PoseArray, 'landmark_array', self._cb_landmarks, qos)
        # publishes a PointCloud message containing the 3D points
        self.pub_left = self.create_publisher(
            PoseArray, 'retarget_points_left', qos)
        self.pub_right = self.create_publisher(
            PoseArray, 'retarget_points_right', qos)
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

        left_hip_landmark = msg.poses[23]
        right_hip_landmark = msg.poses[24]

        def recentre_landmark(landmark: Pose, base: Pose) -> Pose:
            new_landmark = deepcopy(landmark)
            new_landmark.position.x -= base.position.x
            new_landmark.position.y -= base.position.y
            new_landmark.position.z -= base.position.z
            return new_landmark

        # everything is relative to hip positions
        left_arm_poses = [recentre_landmark(
            msg.poses[i], left_hip_landmark) for i in self.LEFT_ARM_POSE_INDEX]
        right_arm_poses = [recentre_landmark(
            msg.poses[i], right_hip_landmark) for i in self.RIGHT_ARM_POSE_INDEX]

        left_arm_xyz = np.array(
            [[pose.position.x, pose.position.y, pose.position.z] for pose in left_arm_poses])
        right_arm_xyz = np.array(
            [[pose.position.x, pose.position.y, pose.position.z] for pose in right_arm_poses])
        left_arm_length = np.sum(np.linalg.norm(
            left_arm_xyz[1:] - left_arm_xyz[:-1], axis=1))
        right_arm_length = np.sum(np.linalg.norm(
            right_arm_xyz[1:] - right_arm_xyz[:-1], axis=1))

        left_arm_length_scale_factor = (self.robot_arm_length /
                                        left_arm_length) if left_arm_length > 0 else 1.0
        right_arm_length_scale_factor = (self.robot_arm_length /
                                         right_arm_length) if right_arm_length > 0 else 1.0
        # self.get_logger().info(
        #     f'Left arm length: {left_arm_length} meters, scale factor: {left_arm_length_scale_factor}')
        # self.get_logger().info(
        #     f'Right arm length: {right_arm_length} meters, scale factor: {right_arm_length_scale_factor}')

        def _scale_and_recalc_world(arm_poses, scale_factor):
            new_poses = []

            if len(arm_poses) == 0:
                return
            for pose in arm_poses:
                new_pose = deepcopy(pose)
                new_pose.position.x = new_pose.position.x * scale_factor
                new_pose.position.y = new_pose.position.y * scale_factor
                new_pose.position.z = new_pose.position.z * scale_factor
                new_poses.append(new_pose)

            return new_poses

        left_new_poses = _scale_and_recalc_world(
            left_arm_poses, left_arm_length_scale_factor)
        right_new_poses = _scale_and_recalc_world(
            right_arm_poses, right_arm_length_scale_factor)

        left_retarget_msg = PoseArray()
        left_retarget_msg.header = msg.header
        left_retarget_msg.header.frame_id = "camera_frame"
        left_retarget_msg.header.stamp = self.get_clock().now().to_msg()
        left_retarget_msg.poses = left_new_poses
        self.pub_left.publish(left_retarget_msg)
        # self.get_logger().info(
        #     f'Published left hand {len(left_new_poses)} retargeted poses')
        marker_array = pose_array_to_marker_array(left_retarget_msg, ns='left_hand')
        self.marker_pub.publish(marker_array)

        right_retarget_msg = PoseArray()
        right_retarget_msg.header = msg.header
        right_retarget_msg.header.frame_id = "camera_frame"
        right_retarget_msg.header.stamp = self.get_clock().now().to_msg()
        right_retarget_msg.poses = right_new_poses
        self.pub_right.publish(right_retarget_msg)
        # self.get_logger().info(
        #     f'Published right hand {len(right_new_poses)} retargeted poses')
        marker_array = pose_array_to_marker_array(
            right_retarget_msg, ns='right_hand')
        self.marker_pub.publish(marker_array)

        kept = left_new_poses + right_new_poses
        marker_array = MarkerArray()
        for linkage in self.LEFT_ARM_LINKAGES + self.RIGHT_ARM_LINKAGES + self.BODY_LINKAGES:
            m_line = Marker()
            m_line.header.frame_id = "camera_frame"
            m_line.header.stamp = self.get_clock().now().to_msg()
            m_line.ns = "filtered_landmark_linkages"
            m_line.id = linkage[0] * 100 + linkage[1]  # unique id
            m_line.type = Marker.LINE_STRIP
            m_line.action = Marker.ADD
            m_line.scale.x = 0.02  # line width
            m_line.color.r = 1.0
            m_line.color.g = 1.0
            m_line.color.b = 0.0
            m_line.color.a = 0.8
            m_line.lifetime = rclpy.duration.Duration(seconds=5).to_msg()
            p_start = kept[self.ALL_POSE_INDEX.index(
                linkage[0])]
            p_end = kept[self.ALL_POSE_INDEX.index(
                linkage[1])]
            m_line.points = [p_start.position, p_end.position]

            marker_array.markers.append(m_line)

        self.marker_pub.publish(marker_array)


def pose_array_to_marker_array(pose_array: PoseArray, ns: str) -> MarkerArray:
    marker = Marker()
    marker.header = pose_array.header
    marker.header.frame_id = "camera_frame"
    marker.header.stamp = rclpy.clock.Clock().now().to_msg()
    marker.type = Marker.SPHERE_LIST
    marker.action = Marker.ADD
    marker.scale.x = 0.05  # sphere diameter
    marker.scale.y = 0.05
    marker.scale.z = 0.05
    marker.color.a = 1.0  # fully opaque
    if ns == 'left_hand':
        marker.color.r = 1.0
        marker.color.g = 0.0
        marker.color.b = 0.0
    else:
        marker.color.r = 0.0
        marker.color.g = 1.0
        marker.color.b = 0.0
    marker.id = 0
    marker.ns = ns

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

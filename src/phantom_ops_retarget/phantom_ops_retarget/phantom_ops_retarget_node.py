"""ROS2 node that retargets landmark PoseArray into a PointCloud of 3D points."""

from copy import deepcopy

import numpy as np
import rclpy
import tf2_geometry_msgs
import tf2_ros
from geometry_msgs.msg import Point, PointStamped, Pose, PoseArray
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from scipy.spatial.transform import Rotation
from std_msgs.msg import Float64MultiArray, Header, String
from std_srvs.srv import Trigger
from tf2_ros import Buffer, TransformListener
from urdf_parser_py.urdf import URDF
from visualization_msgs.msg import Marker, MarkerArray

from phantom_ops_retarget.utils import fk


def relative_pos(pose: Pose, base: Pose) -> Pose:
    """Calculate the pose of 'pose' relative to 'base'."""
    new_pose = deepcopy(pose)
    new_pose.position.x -= base.position.x
    new_pose.position.y -= base.position.y
    new_pose.position.z -= base.position.z
    return new_pose


def scale_pos(arm_poses, scale_factor):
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


def pose_array_to_marker_array(pose_array: PoseArray, ns: str) -> MarkerArray:
    marker = Marker()
    marker.header = pose_array.header
    marker.type = Marker.SPHERE_LIST
    marker.action = Marker.ADD
    marker.scale.x = 0.05  # sphere diameter
    marker.scale.y = 0.05
    marker.scale.z = 0.05
    marker.color.a = 0.8  # fully opaque
    if "left" in ns:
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


class PhantomOpsRetarget(Node):
    LEFT_ARM_POSE_INDEX = [23, 11, 13, 15, 17, 19, 21]
    RIGHT_ARM_POSE_INDEX = [x + 1 for x in LEFT_ARM_POSE_INDEX]
    ALL_POSE_INDEX = LEFT_ARM_POSE_INDEX + RIGHT_ARM_POSE_INDEX
    LEFT_ARM_LINKAGES = [
        (23, 11),
        (11, 13),
        (13, 15),
        (15, 17),
        (17, 19),
        (19, 15),
        (15, 21),
    ]
    RIGHT_ARM_LINKAGES = [(x + 1, y + 1) for (x, y) in LEFT_ARM_LINKAGES]
    BODY_LINKAGES = [(23, 24), (11, 12)]
    LEFT_WRIST_INDEX = 15
    RIGHT_WRIST_INDEX = LEFT_WRIST_INDEX + 1

    def __init__(self):
        super().__init__("phantom_ops_retarget")
        qos = QoSProfile(depth=10)
        # subscribes to PoseArray published by example_pubsub broadcaster
        self.sub = self.create_subscription(
            PoseArray, "landmark_array", self._cb_landmarks, qos
        )
        # publishes a PointCloud message containing the 3D points
        self.pub_left = self.create_publisher(PoseArray, "retarget_points_left", qos)
        self.pub_right = self.create_publisher(PoseArray, "retarget_points_right", qos)
        self.marker_pub = self.create_publisher(MarkerArray, "retarget_marker", qos)
        self.target_pub = self.create_publisher(
            Float64MultiArray, "target_from_ros", qos
        )
        self.get_logger().info(
            'phantom_ops_retarget node started; listening on "landmark_array"'
        )

        qos.durability = DurabilityPolicy.TRANSIENT_LOCAL
        qos.reliability = ReliabilityPolicy.RELIABLE
        self.urdf_sub = self.create_subscription(
            String, "robot_description", self.urdf_callback, qos
        )

        self.robot_arm_length = None

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        self.teleop_gate_srv = self.create_service(
            Trigger, "teleop_toggle", self.teleop_gate_callback
        )
        self.teleop_gate = False

        self.robot_arm_tether_target_pub = self.create_publisher(
            MarkerArray, "NS_1/franka/robot_tether_points", qos
        )

    def teleop_gate_callback(self, request, response):
        new_state = "opened" if not self.teleop_gate else "closed"
        self.get_logger().info(f"Teleop gate {new_state}.")
        self.teleop_gate = not self.teleop_gate

        response.success = True
        response.message = f"Teleop gate {new_state}"
        return response

    def urdf_callback(self, msg: String):
        self.get_logger().info(f"Received URDF of length {len(msg.data)}")
        self.get_logger().debug(f"received data: {msg.data}")

        self.urdf = URDF.from_xml_string(msg.data)
        self.get_logger().debug(f"urdf: {self.urdf}")
        self.get_logger().debug(
            f"Available links: {[link.name for link in self.urdf.links]}"
        )
        poses = []
        self.link_names = []
        for link_name in [f"panda_link{link_number}" for link_number in range(9)] + [
            "end_effector_frame"
        ]:
            T = fk(self.urdf, {}, "world", link_name)
            self.get_logger().debug(f"Transform to {link_name}:\n{T}")
            pos = T[0:3, 3]
            self.get_logger().info(
                f"Position of {link_name}: x={pos[0]}, y={pos[1]}, z={pos[2]}"
            )
            poses.append(pos)
            self.link_names.append(link_name)

        poses = np.array(poses)
        distances = np.linalg.norm(poses[1:] - poses[:-1], axis=1)
        self.robot_arm_length = np.sum(distances)
        self.urdf_poses = poses
        self.get_logger().info(f"Calculated arm length: {self.robot_arm_length} meters")

    def _publish_pos(self, poses, header, side: str):
        pose_array_msg = PoseArray()
        pose_array_msg.header = header
        pose_array_msg.poses = poses

        if side == "left":
            self.pub_left.publish(pose_array_msg)
            arm_indices = self.LEFT_ARM_POSE_INDEX
            arm_linkages = self.LEFT_ARM_LINKAGES
        else:
            self.pub_right.publish(pose_array_msg)
            arm_indices = self.RIGHT_ARM_POSE_INDEX
            arm_linkages = self.RIGHT_ARM_LINKAGES

        # visualize joints as balls
        marker_array = pose_array_to_marker_array(pose_array_msg, ns=side)

        # visualize linkages as lines
        for linkage in arm_linkages:
            m_line = Marker()
            m_line.header = header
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
            p_start = poses[arm_indices.index(linkage[0])]
            p_end = poses[arm_indices.index(linkage[1])]
            m_line.points = [p_start.position, p_end.position]

            marker_array.markers.append(m_line)

        self.marker_pub.publish(marker_array)

    def _cb_landmarks(self, msg: PoseArray):
        if self.robot_arm_length is None:
            self.get_logger().warn(
                "Robot arm length not yet known; cannot retarget landmarks."
            )
            return

        left_hip_landmark = msg.poses[23]
        right_hip_landmark = msg.poses[24]

        # everything is relative to hip positions
        left_arm_poses = [
            relative_pos(msg.poses[i], left_hip_landmark)
            for i in self.LEFT_ARM_POSE_INDEX
        ]
        right_arm_poses = [
            relative_pos(msg.poses[i], right_hip_landmark)
            for i in self.RIGHT_ARM_POSE_INDEX
        ]

        # calculate cumulative length of each arm
        left_arm_xyz = np.array(
            [
                [pose.position.x, pose.position.y, pose.position.z]
                for pose in left_arm_poses[:-2]
            ]
        )
        right_arm_xyz = np.array(
            [
                [pose.position.x, pose.position.y, pose.position.z]
                for pose in right_arm_poses[:-2]
            ]
        )
        left_arm_segment_lengths = np.linalg.norm(
            left_arm_xyz[1:] - left_arm_xyz[:-1], axis=1
        )
        right_arm_segment_lengths = np.linalg.norm(
            right_arm_xyz[1:] - right_arm_xyz[:-1], axis=1
        )
        left_arm_cumulative_length = np.cumsum(left_arm_segment_lengths)
        right_arm_cumulative_length = np.cumsum(right_arm_segment_lengths)
        left_arm_length = left_arm_cumulative_length[-1]
        right_arm_length = right_arm_cumulative_length[-1]

        # scale factor to match robot length
        left_arm_length_scale_factor = (
            (self.robot_arm_length / left_arm_length) if left_arm_length > 0 else 1.0
        )
        right_arm_length_scale_factor = (
            (self.robot_arm_length / right_arm_length) if right_arm_length > 0 else 1.0
        )
        self.get_logger().debug(
            f"Left arm length: {left_arm_length} meters, scale factor: {left_arm_length_scale_factor}"
        )
        self.get_logger().debug(
            f"Right arm length: {right_arm_length} meters, scale factor: {right_arm_length_scale_factor}"
        )

        left_new_poses = scale_pos(left_arm_poses, left_arm_length_scale_factor)
        right_new_poses = scale_pos(right_arm_poses, right_arm_length_scale_factor)

        self._publish_pos(left_new_poses, msg.header, side="left")
        self._publish_pos(right_new_poses, msg.header, side="right")

        # sample 10 tether points along each arm and publish as target
        n_points = 10
        distances_along_arm = (
            np.linspace(0, 1, num=n_points + 1)[1:] * self.robot_arm_length
        )  # assume scaled arm is same length as robot arm

        # print("right arm cumulative length:", right_arm_cumulative_length)
        right_arm_scaled_cumulative_length = (
            right_arm_cumulative_length * right_arm_length_scale_factor
        )
        tether_points_right = []
        for d in distances_along_arm:
            segment_index = np.searchsorted(right_arm_scaled_cumulative_length, d)
            if segment_index == len(right_arm_scaled_cumulative_length):
                segment_index -= 1  # clamp to last segment if at the end
            segment_start = np.array(
                [
                    right_new_poses[segment_index].position.x,
                    right_new_poses[segment_index].position.y,
                    right_new_poses[segment_index].position.z,
                ]
            )
            segment_end = np.array(
                [
                    right_new_poses[segment_index + 1].position.x,
                    right_new_poses[segment_index + 1].position.y,
                    right_new_poses[segment_index + 1].position.z,
                ]
            )
            segment_vector = segment_end - segment_start
            d_in_seg = d - (
                right_arm_scaled_cumulative_length[segment_index - 1]
                if segment_index > 0
                else 0
            )
            tether_point = (
                segment_start
                + (d_in_seg / np.linalg.norm(segment_vector)) * segment_vector
            )
            tether_points_right.append(tether_point)

        ma = MarkerArray()
        for i, point in enumerate(tether_points_right):
            m = Marker()
            m.header = msg.header
            m.type = Marker.SPHERE
            m.action = Marker.ADD
            m.scale.x = 0.04
            m.scale.y = 0.04
            m.scale.z = 0.04
            m.color.a = 1.0
            m.color.r = 1.0
            m.color.g = 0.5
            m.color.b = 0.0
            m.id = i
            m.ns = "right_arm_tether_points"
            m.pose.position.x = point[0]
            m.pose.position.y = point[1]
            m.pose.position.z = point[2]
            ma.markers.append(m)
        self.marker_pub.publish(ma)

        # calculate corresponding target points on the robot arm
        robot_segment_lengths = np.linalg.norm(
            self.urdf_poses[1:] - self.urdf_poses[:-1], axis=1
        )
        robot_cumulative_lengths = np.cumsum(robot_segment_lengths)

        # get current transforms of each robot link using tf
        link_poses = []
        for link_name in self.link_names:
            try:
                transform = self.tf_buffer.lookup_transform(
                    "world", link_name, rclpy.time.Time()
                )
                pos = np.array(
                    [
                        transform.transform.translation.x,
                        transform.transform.translation.y,
                        transform.transform.translation.z,
                    ]
                )
                link_poses.append(pos)
                self.get_logger().debug(
                    f"TF Position of {link_name}: x={pos[0]}, y={pos[1]}, z={pos[2]}"
                )
            except Exception as e:
                self.get_logger().warn(
                    f"Failed to lookup transform for {link_name}: {e}",
                    throttle_duration_sec=1,
                )
                return

        ma = MarkerArray()
        target_points = []
        starting_joint_names = []
        for i, d in enumerate(distances_along_arm):
            segment_index = np.searchsorted(robot_cumulative_lengths, d)
            if segment_index == len(robot_cumulative_lengths):
                segment_index -= 1  # clamp to last segment if at the end

            # self.get_logger().info(f"d: {d}, segment index: {segment_index}")
            segment_base_name = self.link_names[segment_index]
            segment_start = link_poses[segment_index]
            segment_end = link_poses[segment_index + 1]
            # self.get_logger().info(f"d: {d}, segment start: {segment_start}, segment end: {segment_end}")
            segment_vector = segment_end - segment_start
            d_in_seg = d - (
                robot_cumulative_lengths[segment_index - 1] if segment_index > 0 else 0
            )
            target_point = (
                segment_start
                + (d_in_seg / np.linalg.norm(segment_vector)) * segment_vector
            )

            # transform target point from world frame into segment local frame
            transform = self.tf_buffer.lookup_transform(
                segment_base_name, "world", rclpy.time.Time()
            )
            point_stamped = tf2_geometry_msgs.do_transform_point(
                PointStamped(
                    header=Header(frame_id="world"),
                    point=Point(
                        x=target_point[0],
                        y=target_point[1],
                        z=target_point[2],
                    ),
                ),
                transform,
            ).point
            target_point = np.array([point_stamped.x, point_stamped.y, point_stamped.z])
            target_points.append(target_point)

            try:
                starting_joint_names.append(self.link_names[segment_index])

                m = Marker()
                m.header = Header()
                m.header.frame_id = segment_base_name
                m.header.stamp = self.get_clock().now().to_msg()
                m.ns = "robot_arm_tether_points"
                m.id = i
                m.type = Marker.CUBE
                m.action = Marker.ADD
                m.scale.x = 0.04
                m.scale.y = 0.04
                m.scale.z = 0.04
                m.color.a = 1.0
                m.color.r = 0.0
                m.color.g = 0.5
                m.color.b = 1.0
                m.pose.position.x = target_point[0]
                m.pose.position.y = target_point[1]
                m.pose.position.z = target_point[2]
                ma.markers.append(m)

            except Exception as e:
                self.get_logger().warn(
                    f"Failed to lookup transform for joint frame: {e}",
                    throttle_duration_sec=1,
                )

        self.robot_arm_tether_target_pub.publish(ma)

        # publish right hand wrist pos to /target_from_ros
        if self.teleop_gate:
            right_wrist_pos_index = self.RIGHT_ARM_POSE_INDEX.index(
                self.RIGHT_WRIST_INDEX
            )
            right_wrist_pos = right_new_poses[right_wrist_pos_index]
            # Transform wrist position from camera frame to world frame using tf
            try:
                transform = self.tf_buffer.lookup_transform(
                    "world", msg.header.frame_id, rclpy.time.Time()
                )
                target_msg = Float64MultiArray()
                for tether_point in tether_points_right:
                    point_stamped = tf2_geometry_msgs.do_transform_point(
                        PointStamped(
                            header=Header(frame_id=msg.header.frame_id),
                            point=Point(
                                x=tether_point[0],
                                y=tether_point[1],
                                z=tether_point[2],
                            ),
                        ),
                        transform,
                    ).point
                    target_msg.data.extend(
                        [point_stamped.x, point_stamped.y, point_stamped.z]
                    )
                self.target_pub.publish(target_msg)
                # self.get_logger().info(f'Publishing right wrist position: {right_wrist_pos}')
            except Exception as e:
                self.get_logger().warn(f"Failed to transform wrist position: {e}")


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

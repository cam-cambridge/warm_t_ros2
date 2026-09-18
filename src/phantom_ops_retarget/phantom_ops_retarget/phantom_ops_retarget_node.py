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
        self.namespace_left = self.declare_parameter("namespace_left", "robot1").value
        self.namespace_right = self.declare_parameter("namespace_right", "robot2").value
        self.link_names_left = [
            link_name
            for link_name in self.declare_parameter("link_names_left", [""]).value
            if link_name
        ]
        self.link_names_right = [
            link_name
            for link_name in self.declare_parameter("link_names_right", [""]).value
            if link_name
        ]
        self.end_effector_frame_left = self.declare_parameter(
            "end_effector_frame_left", ""
        ).value
        self.end_effector_frame_right = self.declare_parameter(
            "end_effector_frame_right", ""
        ).value
        # subscribes to PoseArray published by example_pubsub broadcaster
        self.sub = self.create_subscription(
            PoseArray, "landmark_array", self._cb_landmarks, qos
        )
        self.pub_left = self.create_publisher(PoseArray, "retarget_points_left", qos)
        self.pub_right = self.create_publisher(PoseArray, "retarget_points_right", qos)
        self.marker_pub = self.create_publisher(MarkerArray, "retarget_marker", qos)
        self.left_arm_tethering_point_pub = self.create_publisher(
            Float64MultiArray, "left_arm/tether_points", qos
        )
        self.right_arm_tethering_point_pub = self.create_publisher(
            Float64MultiArray, "right_arm/tether_points", qos
        )
        self.get_logger().info(
            'phantom_ops_retarget node started; listening on "landmark_array"'
        )

        qos.durability = DurabilityPolicy.TRANSIENT_LOCAL
        qos.reliability = ReliabilityPolicy.RELIABLE
        robot_description_topic = self.declare_parameter(
            "robot_description_topic", "robot1/robot_description"
        ).value
        self.urdf_sub = self.create_subscription(
            String, robot_description_topic, self.urdf_callback, qos
        )

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        self.teleop_gate_srv = self.create_service(
            Trigger, "teleop_toggle", self.teleop_gate_callback
        )
        self.teleop_gate = False

        qos = QoSProfile(depth=10)
        self.robot_tether_target_pubs = {}
        for namespace in sorted({self.namespace_left, self.namespace_right}):
            self.robot_tether_target_pubs[namespace] = self.create_publisher(
                MarkerArray,
                f"{namespace}/tether_points",
                qos,
            )

        self.hip_to_shoulder_interpolation_ratio = (
            self.declare_parameter("hip_to_shoulder_interpolation_ratio", 0.5)
            .get_parameter_value()
            .double_value
        )

        self.eef_tether_point_lever_distance = (
            self.declare_parameter("eef_tether_point_lever_distance", 0.5)
            .get_parameter_value()
            .double_value
        )

        self.eef_only_mode = (
            self.declare_parameter("eef_only_mode", False)
            .get_parameter_value()
            .bool_value
        )
        self.eef_offset_vector_left = np.array(
            self.declare_parameter("eef_offset_vector_left", [0.0, 0.0, 0.1]).value,
            dtype=float,
        )
        self.eef_offset_vector_right = np.array(
            self.declare_parameter("eef_offset_vector_right", [0.0, 0.0, 0.1]).value,
            dtype=float,
        )
        self.eef_frame_y_vector_left = np.array(
            self.declare_parameter("eef_frame_y_vector_left", [-1.0, 0.0, 0.0]).value,
            dtype=float,
        )
        self.eef_frame_y_vector_right = np.array(
            self.declare_parameter("eef_frame_y_vector_right", [1.0, 0.0, 0.0]).value,
            dtype=float,
        )

        self.max_arm_movement_per_update = (
            self.declare_parameter("max_arm_movement_per_update", 0.05)
            .get_parameter_value()
            .double_value
        )
        self._previous_arm_poses = {}

    def _get_side_config(self, side: str):
        if side == "left":
            return (
                self.namespace_left,
                self.link_names_left,
                self.end_effector_frame_left,
            )
        return (
            self.namespace_right,
            self.link_names_right,
            self.end_effector_frame_right,
        )

    @staticmethod
    def _qualify_frame(namespace, link_name: str) -> str:
        """Prefix a TF frame id with a namespace, unless the namespace is empty (single-body robots)."""
        return f"{namespace}/{link_name}" if namespace else link_name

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
        self.get_logger().info(
            f"Available links: {[link.name for link in self.urdf.links]}"
        )
        link_names = [link.name for link in self.urdf.links]
        if any("fr3" in link_name for link_name in link_names):
            self.get_logger().info("URDF contains 'fr3', proceeding with retargeting.")
            default_link_names = [f"fr3_link{link_number}" for link_number in range(9)]
            if not self.link_names_left:
                self.link_names_left = default_link_names
            if not self.link_names_right:
                self.link_names_right = default_link_names
            if not self.end_effector_frame_left:
                self.end_effector_frame_left = "fr3_hand_tcp"
            if not self.end_effector_frame_right:
                self.end_effector_frame_right = "fr3_hand_tcp"
            if any("robotiq" in link_name for link_name in link_names):
                self.get_logger().info(
                    "URDF contains 'robotiq', using gripper end effector frame."
                )
                if not self.end_effector_frame_left:
                    self.end_effector_frame_left = "robotiq_140_robotiq_arg2f_base_link"
                if not self.end_effector_frame_right:
                    self.end_effector_frame_right = (
                        "robotiq_140_robotiq_arg2f_base_link"
                    )
        elif any("l_gripperA" in link_name for link_name in link_names):
            self.get_logger().info(
                "URDF contains 'l_gripperA', guessing this is sciurus"
            )
            default_left_link_names = ["body_link"] + [
                f"l_link{i}" for i in range(1, 8)
            ]
            default_right_link_names = ["body_link"] + [
                f"r_link{i}" for i in range(1, 8)
            ]
            if not self.link_names_left:
                self.link_names_left = default_left_link_names
            if not self.link_names_right:
                self.link_names_right = default_right_link_names
            if not self.end_effector_frame_left:
                self.end_effector_frame_left = "l_gripperA_link"
            if not self.end_effector_frame_right:
                self.end_effector_frame_right = "r_gripperA_link"

        if (
            not self.link_names_left
            or not self.link_names_right
            or not self.end_effector_frame_left
            or not self.end_effector_frame_right
        ):
            self.get_logger().error(
                "URDF does not contain expected link names; retargeting does not work."
            )
            return

    def robot_arm_length(self, side="left"):
        namespace, link_names, _ = self._get_side_config(side)
        if (
            not hasattr(self, "urdf")
            or len(self.urdf.links) == 0
            or len(link_names) == 0
        ):
            self.get_logger().warn(
                "URDF not yet received; cannot calculate robot arm length.",
                throttle_duration_sec=1,
            )
            return None

        if hasattr(self, "_robot_arm_length") and self._robot_arm_length is not None:
            if side in self._robot_arm_length.keys():
                return self._robot_arm_length[side]
        else:
            self._robot_arm_length = {}

        poses = self.get_robot_link_poses(side=side)
        if poses is None or len(poses) == 0:
            self.get_logger().warn(
                "Link poses not available; cannot calculate robot arm length.",
                throttle_duration_sec=1,
            )
            return None

        poses = [[pose.position.x, pose.position.y, pose.position.z] for pose in poses]
        print("pre np array", poses)
        poses = np.array(poses)
        print("post np array", poses)

        distances = np.linalg.norm(poses[1:] - poses[:-1], axis=1)
        self._robot_arm_length[side] = np.sum(distances)
        self.get_logger().info(
            f"Calculated robot arm ({side}) length: {self._robot_arm_length[side]} meters"
        )

        return self._robot_arm_length[side]

    def _publish_pos(self, poses, header, side: str):
        frame_id = f"{side}_arm/base_link"
        pose_array_msg = PoseArray()
        pose_array_msg.header = Header()
        pose_array_msg.header.stamp = header.stamp
        pose_array_msg.header.frame_id = frame_id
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
            m_line.header = Header()
            m_line.header.stamp = header.stamp
            m_line.header.frame_id = frame_id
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

    def _check_arm_movement(self, new_poses, side: str) -> bool:
        """Reject an update if any joint jumped further than the allowed limit since the last accepted frame."""
        previous_poses = self._previous_arm_poses.get(side)
        if previous_poses is not None and len(previous_poses) == len(new_poses):
            max_movement = max(
                np.linalg.norm(
                    np.array(
                        [
                            new_pose.position.x - prev_pose.position.x,
                            new_pose.position.y - prev_pose.position.y,
                            new_pose.position.z - prev_pose.position.z,
                        ]
                    )
                )
                for new_pose, prev_pose in zip(new_poses, previous_poses)
            )
            if max_movement > self.max_arm_movement_per_update:
                self.get_logger().warn(
                    f"{side.capitalize()} arm moved suddenly ({max_movement:.3f} m); "
                    "refusing to publish this update.",
                    throttle_duration_sec=1,
                )
                return False

        self._previous_arm_poses[side] = new_poses
        return True

    def process_one_arm(self, msg: PoseArray, side: str):
        if side == "left":
            arm_pose_indices = self.LEFT_ARM_POSE_INDEX
        else:
            arm_pose_indices = self.RIGHT_ARM_POSE_INDEX

        hip_index = arm_pose_indices[0]
        hip_landmark = msg.poses[hip_index]
        shoulder_index = arm_pose_indices[1]
        shoulder_landmark = msg.poses[shoulder_index]
        hip_to_shoulder_vector = np.array(
            [
                shoulder_landmark.position.x - hip_landmark.position.x,
                shoulder_landmark.position.y - hip_landmark.position.y,
                shoulder_landmark.position.z - hip_landmark.position.z,
            ]
        )
        # adjust the hip point towards the sholder
        msg.poses[hip_index].position.x += (
            hip_to_shoulder_vector[0] * self.hip_to_shoulder_interpolation_ratio
        )
        msg.poses[hip_index].position.y += (
            hip_to_shoulder_vector[1] * self.hip_to_shoulder_interpolation_ratio
        )
        msg.poses[hip_index].position.z += (
            hip_to_shoulder_vector[2] * self.hip_to_shoulder_interpolation_ratio
        )

        # get arm points relative to hip
        arm_poses = [relative_pos(msg.poses[i], hip_landmark) for i in arm_pose_indices]

        # extract just the xyz positions
        arm_xyz = np.array(
            [
                [pose.position.x, pose.position.y, pose.position.z]
                for pose in arm_poses[:-3]  # exclude hand poses
            ]
        )

        # calculate length of each arm segment
        arm_segment_lengths = np.linalg.norm(arm_xyz[1:] - arm_xyz[:-1], axis=1)

        # calculate cumulative length of the arm
        arm_cumulative_length = np.cumsum(arm_segment_lengths)
        arm_length = arm_cumulative_length[-1]

        # calculate scale factor to match robot length
        robot_name, _, _ = self._get_side_config(side)
        arm_length_scale_factor = (
            (self.robot_arm_length(side) / arm_length) if arm_length > 0 else 1.0
        )
        self.get_logger().debug(
            f"{side.capitalize()} arm length: {arm_length} meters, scale factor: {arm_length_scale_factor}"
        )

        # scale arm poses
        new_poses = scale_pos(arm_poses, arm_length_scale_factor)

        # reject and skip publishing (including visualization) if the arm moved suddenly
        if not self._check_arm_movement(new_poses, side):
            return None

        # publish scaled arm poses
        self._publish_pos(new_poses, msg.header, side=side)

        return new_poses

    def sample_tether_points_along_arm(self, scaled_arm_poses, n_points=10):
        arm_xyz = np.array(
            [
                [pose.position.x, pose.position.y, pose.position.z]
                for pose in scaled_arm_poses
            ]
        )

        # calculate length of each arm segment
        arm_segment_lengths = np.linalg.norm(arm_xyz[1:] - arm_xyz[:-1], axis=1)

        # calculate cumulative length of the arm
        arm_cumulative_length = np.cumsum(arm_segment_lengths)
        scaled_arm_length = arm_cumulative_length[-1]

        # calculate the distance along the arm where the tether points should be sampled
        distances_along_arm = (
            np.linspace(0, 1, num=n_points + 1)[1:] * scaled_arm_length
        )

        # extract just the xyz positions
        arm_xyz = np.array(
            [
                [pose.position.x, pose.position.y, pose.position.z]
                for pose in scaled_arm_poses
            ]
        )

        # calculate length of each arm segment
        arm_segment_lengths = np.linalg.norm(arm_xyz[1:] - arm_xyz[:-1], axis=1)

        # calculate cumulative length of the arm
        arm_cumulative_length = np.cumsum(arm_segment_lengths)

        tether_points = []
        segment_indices = []
        for d in distances_along_arm:
            segment_index = np.searchsorted(arm_cumulative_length, d)
            if segment_index == len(arm_cumulative_length):
                segment_index -= 1  # clamp to last segment if at the end
            segment_indices.append(segment_index)
            segment_start = np.array(
                [
                    arm_xyz[segment_index][0],
                    arm_xyz[segment_index][1],
                    arm_xyz[segment_index][2],
                ]
            )
            segment_end = np.array(
                [
                    arm_xyz[segment_index + 1][0],
                    arm_xyz[segment_index + 1][1],
                    arm_xyz[segment_index + 1][2],
                ]
            )
            segment_vector = segment_end - segment_start
            d_in_seg = d - (
                arm_cumulative_length[segment_index - 1] if segment_index > 0 else 0
            )
            tether_point = (
                segment_start
                + (d_in_seg / np.linalg.norm(segment_vector)) * segment_vector
            )
            tether_points.append(tether_point)

        return tether_points, segment_indices

    def get_robot_link_poses(self, side="left", source_frame="world", timeout_sec=1):
        name_space, link_names, _ = self._get_side_config(side)
        link_poses = []
        for link_name in link_names:
            try:
                transform = self.tf_buffer.lookup_transform(
                    source_frame,
                    self._qualify_frame(name_space, link_name),
                    rclpy.time.Time(),
                )
                pos = Pose(
                    position=Point(
                        x=transform.transform.translation.x,
                        y=transform.transform.translation.y,
                        z=transform.transform.translation.z,
                    ),
                    orientation=transform.transform.rotation,
                )
                link_poses.append(pos)
                self.get_logger().debug(
                    f"TF Position of {link_name}: x={pos.position.x}, y={pos.position.y}, z={pos.position.z}"
                )
            except Exception as e:
                self.get_logger().warn(
                    f"Failed to lookup transform for {link_name}: {e}",
                    throttle_duration_sec=1,
                )
                return []

        return link_poses

    def sample_tether_points_along_robot(self, n_points=10, side="left"):
        # get current transforms of each robot link using tf
        name_space, link_names, _ = self._get_side_config(side)
        link_poses = self.get_robot_link_poses(side)

        if len(link_poses) == 0:
            self.get_logger().warn(
                "Link poses not available; cannot sample tether points along robot.",
                throttle_duration_sec=1,
            )
            return [], []

        tether_points, segment_indices = self.sample_tether_points_along_arm(
            link_poses, n_points
        )

        target_points = []
        segment_names = []
        for segment_index, tether_point in zip(segment_indices, tether_points):
            link_name = link_names[segment_index]

            # transform target point from world frame into segment local frame
            transform = self.tf_buffer.lookup_transform(
                self._qualify_frame(name_space, link_name), "world", rclpy.time.Time()
            )
            point_stamped = tf2_geometry_msgs.do_transform_point(
                PointStamped(
                    header=Header(frame_id="world"),
                    point=Point(
                        x=tether_point[0],
                        y=tether_point[1],
                        z=tether_point[2],
                    ),
                ),
                transform,
            ).point
            target_point = np.array([point_stamped.x, point_stamped.y, point_stamped.z])
            target_points.append(target_point)
            segment_names.append(link_name)

        return target_points, segment_names

    def sample_tether_points_in_hand(self, scaled_arm_poses):
        index_finger_pose = scaled_arm_poses[-2]
        pinky_finger_pose = scaled_arm_poses[-3]
        wrist_pose = scaled_arm_poses[-4]

        # Calculate vectors from wrist to index and pinky
        wrist_to_index = np.array(
            [
                index_finger_pose.position.x - wrist_pose.position.x,
                index_finger_pose.position.y - wrist_pose.position.y,
                index_finger_pose.position.z - wrist_pose.position.z,
            ]
        )
        wrist_to_pinky = np.array(
            [
                pinky_finger_pose.position.x - wrist_pose.position.x,
                pinky_finger_pose.position.y - wrist_pose.position.y,
                pinky_finger_pose.position.z - wrist_pose.position.z,
            ]
        )

        # Compute the cross product to find the perpendicular vector
        perpendicular_vector = np.cross(wrist_to_index, wrist_to_pinky)
        perpendicular_vector = perpendicular_vector / np.linalg.norm(
            perpendicular_vector
        )  # Normalize

        # calculate halfway point between index and pinky relative to wrist
        halfway_vector = (wrist_to_index + wrist_to_pinky) / 2
        wrist_postion_xyz = np.array(
            [
                wrist_pose.position.x,
                wrist_pose.position.y,
                wrist_pose.position.z,
            ]
        )
        halfway_point_xyz = wrist_postion_xyz + halfway_vector
        tether_point_to_hand_distance = (
            self.eef_tether_point_lever_distance
        )  # from wrist towards fingers
        hand_tether_points = [
            halfway_point_xyz + tether_point_to_hand_distance * perpendicular_vector,
            halfway_point_xyz - tether_point_to_hand_distance * perpendicular_vector,
        ]  # offset by an amount in the perpendicular direction

        return hand_tether_points

    def visualise_tether_points(
        self,
        msg: PoseArray,
        tether_points,
        side: str,
        frame_ids=None,
        publish_namespace=None,
        marker_namespace=None,
        marker_type=None,
    ):
        if frame_ids is None:
            frame_ids = []
        default_frame_id = f"{side}_arm/base_link"
        ma = MarkerArray()
        for i, point in enumerate(tether_points):
            m = Marker()
            m.header = Header()
            m.header.stamp = msg.header.stamp
            m.header.frame_id = (
                default_frame_id
                if len(frame_ids) != len(tether_points)
                else frame_ids[i]
            )
            if marker_type is not None:
                m.type = marker_type
            else:
                m.type = Marker.SPHERE if "robot" not in side else Marker.CUBE
            m.action = Marker.ADD
            m.scale.x = 0.04
            m.scale.y = 0.04
            m.scale.z = 0.04
            m.color.a = 1.0
            if "left" in side:
                m.color.r = 1.0
                m.color.g = 0.5
                m.color.b = 0.0
            else:
                m.color.r = 0.0
                m.color.g = 0.5
                m.color.b = 1.0
            m.ns = marker_namespace or f"{side}_arm_tether_points"
            m.id = i
            m.pose.position.x = point[0]
            m.pose.position.y = point[1]
            m.pose.position.z = point[2]
            ma.markers.append(m)

        if publish_namespace:
            publisher = self.robot_tether_target_pubs.get(publish_namespace)
            if publisher is not None:
                publisher.publish(ma)
            else:
                self.get_logger().warn(
                    f"No marker publisher configured for namespace '{publish_namespace}'.",
                    throttle_duration_sec=1,
                )
        else:
            self.marker_pub.publish(ma)

    def _get_eef_tether_points(self, side: str):
        if side == "left":
            offset = np.asarray(self.eef_offset_vector_left, dtype=float)
            frame_y = np.asarray(self.eef_frame_y_vector_left, dtype=float)
        else:
            offset = np.asarray(self.eef_offset_vector_right, dtype=float)
            frame_y = np.asarray(self.eef_frame_y_vector_right, dtype=float)

        norm = np.linalg.norm(frame_y)
        if norm > 0:
            frame_y = frame_y / norm
        else:
            frame_y = np.array([1.0, 0.0, 0.0], dtype=float)

        lever_distance = self.eef_tether_point_lever_distance
        return [
            frame_y * lever_distance + offset,
            -frame_y * lever_distance + offset,
        ]

    def _cb_landmarks(self, msg: PoseArray):
        n_tether_points = 10
        tether_data = {"left": {}, "right": {}}
        for side in ["left", "right"]:
            robot_name, _, end_effector_frame = self._get_side_config(side)
            if self.robot_arm_length(side) is None:
                self.get_logger().warn(
                    f"Robot arm length for {robot_name} not yet known; cannot retarget {side} arm.",
                    throttle_duration_sec=1,
                )
                continue

            # filter, scale and translate arm poses
            new_poses = self.process_one_arm(msg, side=side)
            if new_poses is None:
                # sudden movement rejected: skip tether points and visualization for this side
                continue
            tether_data[side]["processed_arm_poses"] = new_poses
            # sample 10 tether points along each arm and publish as target
            arm_poses = new_poses[:-3]  # without the hand
            tether_points, _ = self.sample_tether_points_along_arm(
                arm_poses, n_tether_points
            )
            hand_tether_points = self.sample_tether_points_in_hand(new_poses)
            tether_points.extend(hand_tether_points)
            if self.eef_only_mode:
                tether_points = tether_points[-3:]
            tether_data[side]["sampled_tether_points"] = tether_points

            # publish tether points as markers
            self.visualise_tether_points(msg, tether_points, side)

            # calculate corresponding target points on the robot arm
            # has to be joint relative for the VM controller
            target_points, segment_names = self.sample_tether_points_along_robot(
                n_tether_points, side=side
            )

            if len(target_points) != 0:
                eef_tether_points = self._get_eef_tether_points(side)
                target_points.extend(eef_tether_points)
                segment_names.extend([end_effector_frame] * len(eef_tether_points))

                if self.eef_only_mode:
                    target_points = target_points[-3:]
                    segment_names = segment_names[-3:]

                tether_data[side]["robot_target_points"] = target_points
                tether_data[side]["robot_target_segment_names"] = segment_names

                # VM controller listens to this visualization topic for robot tether points
                self.visualise_tether_points(
                    msg,
                    target_points,
                    side,
                    frame_ids=[f"{robot_name}/{segment}" for segment in segment_names],
                    publish_namespace=robot_name,
                    marker_namespace=f"{robot_name}_{side}_arm_tether_points",
                    marker_type=Marker.CUBE,
                )

            # publish right tether pos to /target_from_ros which is picked up by the VM controller
            if self.teleop_gate:
                # Transform tether positions from operator frame to world frame using tf
                try:
                    transform = self.tf_buffer.lookup_transform(
                        f"{robot_name}/world",
                        f"{side}_arm/base_link",
                        rclpy.time.Time.from_msg(msg.header.stamp),
                    )
                    target_msg = Float64MultiArray()
                    for tether_point in tether_points:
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

                    if side == "left":
                        self.left_arm_tethering_point_pub.publish(target_msg)
                    else:
                        self.right_arm_tethering_point_pub.publish(target_msg)
                except Exception as e:
                    self.get_logger().warn(
                        f"Failed to transform tether point: {e}",
                        throttle_duration_sec=1,
                    )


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

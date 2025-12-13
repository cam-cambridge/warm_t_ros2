from typing import List

import rclpy
from geometry_msgs.msg import Pose, PoseArray
from rclpy.node import Node
from visualization_msgs.msg import Marker, MarkerArray

# /workspaces/vscode_ros2_workspace/src/phantom_ops_retarget/phantom_ops_retarget/filtering_node.py


class LandmarkFilterNode(Node):
    """
    Subscribes to /landmark_array (visualization_msgs/MarkerArray) and publishes a filtered
    MarkerArray on /landmark_array_filtered.

    Filtering rules (configurable via ROS params):
      - max_range: drop landmarks farther than this (meters)
      - min_separation: drop landmarks that are closer than this to any already-kept landmark
    """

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

    def __init__(self):
        super().__init__("landmark_filter_node")

        self.pub = self.create_publisher(PoseArray, "/landmark_array_filtered", 10)
        self.sub = self.create_subscription(
            PoseArray, "/landmark_array", self.callback, 10
        )

        self.filtered_landmark_marker_pub = self.create_publisher(
            MarkerArray, "/landmark_array_filtered_markers", 10
        )

        self.get_logger().info(f"LandmarkFilterNode started")

    def callback(self, msg: PoseArray):
        kept: List[Pose] = []

        left_hip_landmark = msg.poses[23]
        right_hip_landmark = msg.poses[24]
        body_center_x = (
            left_hip_landmark.position.x + right_hip_landmark.position.x
        ) / 2.0
        body_center_y = (
            left_hip_landmark.position.y + right_hip_landmark.position.y
        ) / 2.0
        body_center_z = (
            left_hip_landmark.position.z + right_hip_landmark.position.z
        ) / 2.0

        def recentre_landmark(landmark: Pose) -> Pose:
            landmark.position.x -= body_center_x
            landmark.position.y -= body_center_y
            landmark.position.z -= body_center_z
            return landmark

        left_arm_landmarks = [
            recentre_landmark(msg.poses[i]) for i in self.LEFT_ARM_POSE_INDEX
        ]
        right_arm_landmarks = [
            recentre_landmark(msg.poses[i]) for i in self.RIGHT_ARM_POSE_INDEX
        ]

        kept = left_arm_landmarks + right_arm_landmarks

        out = PoseArray()
        ms = MarkerArray()
        out.header = msg.header
        for idx, landmark in zip(
            self.LEFT_ARM_POSE_INDEX + self.RIGHT_ARM_POSE_INDEX, kept
        ):
            out.poses.append(landmark)

            m = Marker()
            m.header.frame_id = "camera_frame"
            m.header.stamp = self.get_clock().now().to_msg()
            m.ns = "filtered_landmarks"
            m.id = idx
            m.type = Marker.SPHERE
            m.action = Marker.ADD
            m.pose = landmark
            m.scale.x = 0.05
            m.scale.y = 0.05
            m.scale.z = 0.05
            if idx in self.LEFT_ARM_POSE_INDEX:
                m.color.r = 1.0
                m.color.g = 0.0
                m.color.b = 0.0
            else:
                m.color.r = 0.0
                m.color.g = 1.0
                m.color.b = 0.0
            m.color.a = 1.0
            m.lifetime = rclpy.duration.Duration(seconds=5).to_msg()

            ms.markers.append(m)

        for linkage in (
            self.LEFT_ARM_LINKAGES + self.RIGHT_ARM_LINKAGES + self.BODY_LINKAGES
        ):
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
            p_start = kept[self.ALL_POSE_INDEX.index(linkage[0])]
            p_end = kept[self.ALL_POSE_INDEX.index(linkage[1])]
            m_line.points = [p_start.position, p_end.position]

            ms.markers.append(m_line)

        self.pub.publish(out)
        self.filtered_landmark_marker_pub.publish(ms)


def main(args=None):
    rclpy.init(args=args)
    node = LandmarkFilterNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()

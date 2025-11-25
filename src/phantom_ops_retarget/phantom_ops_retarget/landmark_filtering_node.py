from typing import List
import rclpy
from rclpy.node import Node
from visualization_msgs.msg import Marker, MarkerArray
from geometry_msgs.msg import Pose, PoseArray

# /workspaces/vscode_ros2_workspace/src/phantom_ops_retarget/phantom_ops_retarget/filtering_node.py



class LandmarkFilterNode(Node):
    """
    Subscribes to /landmark_array (visualization_msgs/MarkerArray) and publishes a filtered
    MarkerArray on /landmark_array_filtered.

    Filtering rules (configurable via ROS params):
      - max_range: drop landmarks farther than this (meters)
      - min_separation: drop landmarks that are closer than this to any already-kept landmark
    """

    def __init__(self):
        super().__init__("landmark_filter_node")

        self.pub = self.create_publisher(PoseArray, "/landmark_array_filtered", 10)
        self.sub = self.create_subscription(
            PoseArray, "/landmark_array", self.callback, 10
        )

        self.get_logger().info(
            f"LandmarkFilterNode started"
        )

    def callback(self, msg: PoseArray):
        kept: List[Pose] = []

        LEFT_ARM_POSE_INDEX = [
            23, 11, 13, 15, 17, 19, 21
        ]
        RIGHT_ARM_POSE_INDEX = [
            x + 1 for x in LEFT_ARM_POSE_INDEX
        ]

        left_arm_landmarks = [msg.poses[i] for i in LEFT_ARM_POSE_INDEX]
        right_arm_landmarks = [msg.poses[i] for i in RIGHT_ARM_POSE_INDEX]


        kept = left_arm_landmarks + right_arm_landmarks

        out = PoseArray()
        out.header = msg.header
        for landmark in kept:
            out.poses.append(landmark)
            # out.markers.append(marker)

        self.pub.publish(out)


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

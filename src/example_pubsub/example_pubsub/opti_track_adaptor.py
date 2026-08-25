import numpy as np
import rclpy
from geometry_msgs.msg import Pose, PoseArray
from mocap4r2_msgs.msg import RigidBodies
from rclpy.node import Node
from std_msgs.msg import Float64, Header
from visualization_msgs.msg import Marker, MarkerArray

from example_pubsub.opti_media_mapping import MEDIAPIPE_ID_TO_OPTITRACK_NAME

# Import the RigidBodies message type (adjust import based on your package)
# from your_package.msg import RigidBodies

RIGHT_FINGER_RIGID_BODY_NAMES = ("366", "367")
LEFT_FINGER_RIGID_BODY_NAMES = ("368", "369")


class OptiTrackAdaptor(Node):
    def __init__(self):
        super().__init__("opti_track_adaptor")

        # Subscribe to RigidBodies topic
        self.subscription = self.create_subscription(
            RigidBodies, "rigid_bodies", self.rigid_bodies_callback, 10
        )

        # Publisher for PoseArray
        self.publisher = self.create_publisher(PoseArray, "optitrack/poses", 10)

        self.landmark_publisher = self.create_publisher(
            PoseArray, "optitrack/landmarks", 10
        )

        self.landmark_visualization_publisher = self.create_publisher(
            MarkerArray, "optitrack/landmark_visualization", 10
        )

        self.right_finger_distance_publisher = self.create_publisher(
            Float64, "hand/finger_distance", 10
        )

        self.left_finger_distance_publisher = self.create_publisher(
            Float64, "hand/left/finger_distance", 10
        )

        self.get_logger().info("OptiTrack Adaptor node started")

    def rigid_bodies_callback(self, msg):
        """Convert RigidBodies message to PoseArray"""
        pose_array = PoseArray()
        pose_array.header = Header()
        pose_array.header.stamp = self.get_clock().now().to_msg()
        pose_array.header.frame_id = "world"

        # Convert rigid bodies to poses
        # Adjust this based on RigidBodies message structure
        opti_poses = {}
        for rigid_body in msg.rigidbodies:
            pose_array.poses.append(rigid_body.pose)
            opti_poses[rigid_body.rigid_body_name] = rigid_body.pose

        self.publisher.publish(pose_array)

        pose_array = PoseArray()
        pose_array.header.frame_id = "opti_track_frame"
        pose_array.header.stamp = self.get_clock().now().to_msg()
        marker_array = MarkerArray()
        for media_id, opti_name in enumerate(MEDIAPIPE_ID_TO_OPTITRACK_NAME):
            if opti_name in opti_poses:
                pose = opti_poses[opti_name]
                # self.get_logger().info(
                #     f'OptiTrack Name: {opti_name}, Position: '
                #     f'({pose.position.x:.2f}, {pose.position.y:.2f}, {pose.position.z:.2f})'
                # )
                pose_array.poses.append(pose)
                marker = Marker()
                marker.header = Header()
                marker.header.frame_id = "opti_track_frame"
                marker.header.stamp = self.get_clock().now().to_msg()
                marker.ns = "opti_landmarks"
                marker.id = media_id
                marker.type = Marker.SPHERE
                marker.action = Marker.ADD
                marker.pose = pose
                marker.scale.x = 0.05
                marker.scale.y = 0.05
                marker.scale.z = 0.05
                marker.color.a = 1.0
                marker.color.r = 0.0
                marker.color.g = 1.0
                marker.color.b = 0.0
                marker_array.markers.append(marker)
            else:
                # self.get_logger().warn(
                #     f"OptiTrack Name: {opti_name} not found in current rigid bodies"
                # )
                # raise ValueError(
                #     f"OptiTrack Name: {opti_name} not found in current rigid bodies"
                # )
                pass

        self.landmark_publisher.publish(pose_array)
        self.landmark_visualization_publisher.publish(marker_array)

        right_finger_distance = self._compute_finger_distance(
            opti_poses, RIGHT_FINGER_RIGID_BODY_NAMES, "right"
        )
        if right_finger_distance is not None:
            self.right_finger_distance_publisher.publish(
                Float64(data=right_finger_distance)
            )

        left_finger_distance = self._compute_finger_distance(
            opti_poses, LEFT_FINGER_RIGID_BODY_NAMES, "left"
        )
        if left_finger_distance is not None:
            self.left_finger_distance_publisher.publish(
                Float64(data=left_finger_distance)
            )

    def _compute_finger_distance(self, opti_poses, finger_rigid_body_names, hand_side):
        finger_poses = []
        for finger_id in finger_rigid_body_names:
            finger_pose = opti_poses.get(finger_id)
            if finger_pose is None:
                self.get_logger().warn(
                    f"{hand_side.title()} finger rigid body {finger_id} not found in opti_poses",
                    throttle_duration_sec=5.0,
                )
                return None
            finger_poses.append(finger_pose)

        finger_distance = np.linalg.norm(
            np.array(
                [
                    finger_poses[0].position.x - finger_poses[1].position.x,
                    finger_poses[0].position.y - finger_poses[1].position.y,
                    finger_poses[0].position.z - finger_poses[1].position.z,
                ]
            )
        )
        return finger_distance


def main(args=None):
    rclpy.init(args=args)
    node = OptiTrackAdaptor()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()

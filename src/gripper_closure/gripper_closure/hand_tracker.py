import cv2
import mediapipe as mp
import message_filters
import numpy as np
import rclpy
from cv_bridge import CvBridge
from rclpy.node import Node
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import Float64

# IMPORT YOUR FILTER
from gripper_closure.KalmanFilter import StabilizedKalmanFilter


class HandTrackerNode(Node):
    def __init__(self):
        super().__init__("hand_tracker_node")

        # Parameters
        self.declare_parameter("camera_topic_rgb", "/camera/camera/color/image_raw")
        self.declare_parameter(
            "camera_topic_depth", "/camera/camera/aligned_depth_to_color/image_raw"
        )
        self.declare_parameter("camera_info_topic", "/camera/camera/color/camera_info")

        # Initialize Kalman Filter
        # dim=1 because we are only filtering ONE value (the distance)
        # dt=0.033 assumes ~30FPS camera
        self.kf = StabilizedKalmanFilter(
            dt=0.033, dim=1, stabilization_factor=1.0, max_missing=4
        )

        # MediaPipe Setup
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.5,
        )
        self.bridge = CvBridge()

        # Subscribers
        rgb_sub = message_filters.Subscriber(
            self, Image, self.get_parameter("camera_topic_rgb").value
        )
        depth_sub = message_filters.Subscriber(
            self, Image, self.get_parameter("camera_topic_depth").value
        )

        self.ts = message_filters.ApproximateTimeSynchronizer(
            [rgb_sub, depth_sub], 10, 0.1
        )
        self.ts.registerCallback(self.image_callback)

        self.create_subscription(
            CameraInfo,
            self.get_parameter("camera_info_topic").value,
            self.info_callback,
            10,
        )
        self.intrinsics = None

        self.distance_pub = self.create_publisher(Float64, "/hand/finger_distance", 10)
        self.image_pub = self.create_publisher(Image, "/hand/debug_image", 10)

    def info_callback(self, msg):
        if self.intrinsics is None:
            self.intrinsics = np.array(msg.k).reshape((3, 3))
            print("Finished setting up...")

    def get_3d_point(self, u, v, depth_image):
        if u >= depth_image.shape[1] or v >= depth_image.shape[0]:
            return None
        z_depth = depth_image[v, u] * 0.001  # mm to meters
        if z_depth <= 0:
            return None

        fx, fy = self.intrinsics[0, 0], self.intrinsics[1, 1]
        cx, cy = self.intrinsics[0, 2], self.intrinsics[1, 2]
        x = (u - cx) * z_depth / fx
        y = (v - cy) * z_depth / fy
        return np.array([x, y, z_depth])

    def image_callback(self, rgb_msg, depth_msg):
        if self.intrinsics is None:
            return

        # 1. Always Predict (Advance the Kalman state)
        # self.kf.predict()

        try:
            cv_image = self.bridge.imgmsg_to_cv2(rgb_msg, "bgr8")
            depth_image = self.bridge.imgmsg_to_cv2(depth_msg, "passthrough")
        except Exception:
            return

        results = self.hands.process(cv2.cvtColor(cv_image, cv2.COLOR_BGR2RGB))
        raw_distance = None

        # 2. Try to calculate raw distance
        if results.multi_hand_landmarks and results.multi_handedness:
            for hand_landmarks, handedness in zip(
                results.multi_hand_landmarks, results.multi_handedness
            ):
                # handedness.classification is a list; label is "Right" or "Left"
                # label = handedness.classification[0].label
                # if label.lower() != "right":
                #     continue
                h, w, _ = cv_image.shape
                t = hand_landmarks.landmark[4]  # Thumb
                i = hand_landmarks.landmark[8]  # Index

                p1 = self.get_3d_point(int(t.x * w), int(t.y * h), depth_image)
                p2 = self.get_3d_point(int(i.x * w), int(i.y * h), depth_image)

                if p1 is not None and p2 is not None:
                    dist = np.linalg.norm(p1 - p2)
                    # Basic sanity check (0 to 20cm)
                    if 0.0 < dist < 0.20:
                        raw_distance = dist

                        # Debug Drawing
                        cv2.line(
                            cv_image,
                            (int(t.x * w), int(t.y * h)),
                            (int(i.x * w), int(i.y * h)),
                            (0, 255, 0),
                            2,
                        )

        msg = Float64()

        # 2. Filter Logic & Publishing
        if raw_distance is not None:
            # Hand is visible: Advance and update the filter
            self.kf.predict()
            self.kf.update(raw_distance)

            filtered_dist = float(self.kf.get_position()[0])
            msg.data = filtered_dist
            self.distance_pub.publish(msg)

            # Visual Debug
            cv2.putText(
                cv_image,
                f"Raw: {raw_distance:.3f}",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 255),
                2,
            )
            cv2.putText(
                cv_image,
                f"KF:  {filtered_dist:.3f}",
                (10, 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2,
            )

        else:
            # Hand is lost: Do NOT predict or update. The Kalman state freezes.
            # Send exactly 0.0 to signal the gripper controller to hold position.
            msg.data = 0.0
            self.distance_pub.publish(msg)

            # Visual Debug
            cv2.putText(
                cv_image,
                "Hand Lost - KF Frozen - Sending 0.0",
                (10, 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 0, 255),
                2,
            )

        # 3. Update Filter
        # If raw_distance is None, the filter increments 'missing_count'
        # self.kf.update(raw_distance)

        # msg = Float64()
        # msg.data = float(raw_distance) if raw_distance else 0.08
        # self.distance_pub.publish(msg)

        # 4. Publish Filtered Result
        # We publish if we have a fresh reading OR if we are "coasting" (missing_count < max)
        # We do NOT publish if the filter has reset (missing_count > max), preventing sending 0.0
        # if self.kf.missing_count < self.kf.max_missing:
        #     filtered_dist = float(self.kf.get_position()[0])

        #     msg = Float64()
        #     msg.data = filtered_dist
        #     self.distance_pub.publish(msg)

        #     # Visual Debug for Filtered Data
        #     cv2.putText(
        #         cv_image,
        #         f"Raw: {raw_distance if raw_distance else 0:.3f}",
        #         (10, 30),
        #         cv2.FONT_HERSHEY_SIMPLEX,
        #         0.7,
        #         (0, 255, 255),
        #         2,
        #     )
        #     cv2.putText(
        #         cv_image,
        #         f"KF:  {filtered_dist:.3f}",
        #         (10, 60),
        #         cv2.FONT_HERSHEY_SIMPLEX,
        #         0.7,
        #         (0, 255, 0),
        #         2,
        #     )
        # else:
        #     msg.data = 0.0  # No valid data, publish 0.0 or choose to not publish at all
        #     self.distance_pub.publish(msg)
        #     cv2.putText(
        #         cv_image,
        #         "Hand Lost - Sending 0.0",
        #         (10, 60),
        #         cv2.FONT_HERSHEY_SIMPLEX,
        #         0.7,
        #         (0, 0, 255),
        #         2,
        #     )

        self.image_pub.publish(self.bridge.cv2_to_imgmsg(cv_image, "bgr8"))


def main(args=None):
    rclpy.init(args=args)
    node = HandTrackerNode()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
    main()

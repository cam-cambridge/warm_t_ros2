from example_pubsub.KalmanFilter import StabilizedKalmanFilter
import rclpy
from geometry_msgs.msg import Pose, PoseArray
from sensor_msgs.msg import Image, CameraInfo
from cv_bridge import CvBridge
import message_filters
import cv2
import numpy as np
import mediapipe as mp
from rclpy.node import Node
from std_msgs.msg import Header
from visualization_msgs.msg import Marker, MarkerArray

# from example_pubsub.opti_media_mapping import MEDIAPIPE_ID_TO_OPTITRACK_NAME


# Import the RigidBodies message type (adjust import based on your package)
# from your_package.msg import RigidBodies


class MediaPipePoseLandmarker(Node):
    def __init__(self):
        super().__init__("mediapipe_pose_landmarker")

        # Publisher for PoseArray
        # self.publisher = self.create_publisher(PoseArray, "mediapipe/poses", 10)

        self.landmark_publisher = self.create_publisher(
            PoseArray, "mediapipe/landmarks", 10
        )

        self.image_pub = self.create_publisher(Image, '/camera/pose_overlay', 10)

        self.landmark_visualization_publisher = self.create_publisher(
            MarkerArray, "mediapipe/landmark_visualization", 10
        )

        self.get_logger().info("MediaPipe Pose Landmarks node started")

        self.bridge = CvBridge()

        # 1. Initialize MediaPipe Pose
        self.mp_pose = mp.solutions.pose
        self.pose = self.mp_pose.Pose(
            static_image_mode=False,
            model_complexity=1,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )
        self.mp_drawing = mp.solutions.drawing_utils

        self.declare_parameter('kalman_dt', 0.033)
        kalman_dt = self.get_parameter('kalman_dt').get_parameter_value().double_value
        self.get_logger().info(f'Kalman Filter initialized with dt = {kalman_dt}')
        self.filtered_landmarks = [StabilizedKalmanFilter(dt=kalman_dt) for _ in range(33)]

        # Camera Intrinsics placeholders
        self.intrinsics_loaded = False
        self.fx = self.fy = self.cx = self.cy = 0.0

        # 2. Setup Subscribers based on your exact topics
        color_sub = message_filters.Subscriber(self, Image, '/camera/camera/color/image_raw')
        depth_sub = message_filters.Subscriber(self, Image, '/camera/camera/aligned_depth_to_color/image_raw')
        info_sub = message_filters.Subscriber(self, CameraInfo, '/camera/camera/color/camera_info')

        # 3. Synchronize the topics (0.05s slop to allow slight delays)
        self.ts = message_filters.ApproximateTimeSynchronizer(
            [color_sub, depth_sub, info_sub], queue_size=10, slop=0.05)
        self.ts.registerCallback(self.sync_callback)

        self.get_logger().info('3D Pose Tracker Node Started!')

    def sync_callback(self, color_msg, depth_msg, info_msg):

        pose_array = PoseArray()
        pose_array.header = Header()
        pose_array.header.stamp = self.get_clock().now().to_msg()
        pose_array.header.frame_id = "mediapipe_frame"

        marker_array = MarkerArray()

        # Extract Camera Intrinsics (Only need to do this once)
        if not self.intrinsics_loaded:
            self.fx = info_msg.k[0]
            self.cx = info_msg.k[2]
            self.fy = info_msg.k[4]
            self.cy = info_msg.k[5]
            self.intrinsics_loaded = True

        # Convert ROS messages to OpenCV/NumPy arrays
        try:
            color_image = self.bridge.imgmsg_to_cv2(color_msg, "bgr8")
            # RealSense depth is usually 16-bit integers (millimeters)
            depth_image = self.bridge.imgmsg_to_cv2(depth_msg, "16UC1")
        except Exception as e:
            self.get_logger().error(f"CV Bridge Error: {e}")
            return

        # 4. Run MediaPipe Pose
        color_rgb = cv2.cvtColor(color_image, cv2.COLOR_BGR2RGB)
        color_rgb.flags.writeable = False
        results = self.pose.process(color_rgb)
        color_rgb.flags.writeable = True

        if results.pose_landmarks:
            # self.mp_drawing.draw_landmarks(
            #     color_image, results.pose_landmarks, self.mp_pose.POSE_CONNECTIONS)

            filtered_pixels = {}

            h, w = color_image.shape[:2]

            # 3. Loop through landmarks using `enumerate` to get the index (0 to 32)
            for i, lm in enumerate(results.pose_landmarks.landmark):
                pose_msg = Pose()
                pose_msg.orientation.x = 0.0
                pose_msg.orientation.y = 0.0
                pose_msg.orientation.z = 0.0
                pose_msg.orientation.w = 1.0

                # Run the prediction step for this specific joint's filter
                self.filtered_landmarks[i].predict()

                u = int(lm.x * w)
                v = int(lm.y * h)

                valid_measurement = False
                raw_x = raw_y = raw_z = 0.0

                # 4. Check if we have a valid depth reading
                if 0 <= u < w and 0 <= v < h:
                    depth_mm = depth_image[v, u]
                    if depth_mm > 0:
                        raw_z = depth_mm / 1000.0
                        raw_x = (u - self.cx) * raw_z / self.fx
                        raw_y = (v - self.cy) * raw_z / self.fy
                        valid_measurement = True

                # 5. Update the filter
                if valid_measurement:
                    # Feed the real coordinates to the filter
                    self.filtered_landmarks[i].update([raw_x, raw_y, raw_z])
                else:
                    # If depth is 0, feed None.
                    # Your filter logic handles this gracefully by using its prediction!
                    self.filtered_landmarks[i].update(None)
                # 6. Extract the smoothed coordinates
                smoothed_pos = self.filtered_landmarks[i].get_position()
                X_f, Y_f, Z_f = smoothed_pos[0], smoothed_pos[1], smoothed_pos[2]

                pose_msg.position.x = float(X_f)
                pose_msg.position.y = float(Y_f)
                pose_msg.position.z = float(Z_f)

                pose_array.poses.append(pose_msg)

                if Z_f > 0.01:
                    u_filtered = int((X_f * self.fx / Z_f) + self.cx)
                    v_filtered = int((Y_f * self.fy / Z_f) + self.cy)

                    # Store the pixel if it is within the image bounds
                    if 0 <= u_filtered < w and 0 <= v_filtered < h:
                        filtered_pixels[i] = (u_filtered, v_filtered)

                marker = Marker()
                marker.header = Header()
                marker.header.frame_id = "mediapipe_frame"
                marker.header.stamp = self.get_clock().now().to_msg()
                marker.ns = "mediapipe_landmarks"
                marker.id = i
                marker.type = Marker.SPHERE
                marker.action = Marker.ADD
                marker.pose = pose_msg
                marker.scale.x = 0.05
                marker.scale.y = 0.05
                marker.scale.z = 0.05
                marker.color.a = 1.0
                marker.color.r = 0.0
                marker.color.g = 1.0
                marker.color.b = 0.0
                marker_array.markers.append(marker)

                for idx, pt in filtered_pixels.items():
                # cv2.circle(image, center_coordinates, radius, color(BGR), thickness)
                # Thickness -1 means a filled circle
                    cv2.circle(color_image, pt, 4, (0, 0, 255), -1)

            self.landmark_publisher.publish(pose_array)
            self.landmark_visualization_publisher.publish(marker_array)

        else:
            # OPTIONAL BUT RECOMMENDED:
            # If no human is detected in the frame, we should age the filters
            # so they eventually reset instead of freezing in place.
            for f in self.filtered_landmarks:
                f.predict()
                f.update(None)
                # Append to the array (maintaining the 0-32 index order)

        # Publish the debug image
        overlay_msg = self.bridge.cv2_to_imgmsg(color_image, encoding="bgr8")
        overlay_msg.header = color_msg.header

        self.image_pub.publish(overlay_msg)

def main(args=None):
    rclpy.init(args=args)
    node = MediaPipePoseLandmarker()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()

if __name__ == "__main__":
    main()

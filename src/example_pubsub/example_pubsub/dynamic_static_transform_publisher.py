import numpy as np
import rclpy
from geometry_msgs.msg import PoseArray, TransformStamped
from rclpy.node import Node
from scipy.optimize import Bounds, minimize
from scipy.spatial.transform import Rotation
from std_srvs.srv import Trigger
from tf2_ros import Buffer, TransformListener
from tf2_ros.static_transform_broadcaster import StaticTransformBroadcaster

from example_msgs.srv import SetRotation


class DynamicStaticTFPublisher(Node):
    def __init__(self):
        super().__init__("dynamic_static_tf_publisher")

        # Declare parameters
        self.declare_parameter("robot_frame", "world")
        self.declare_parameter("arm_frame", "target")
        self.declare_parameter("x", 0.0)
        self.declare_parameter("y", 0.0)
        self.declare_parameter("z", 0.0)
        self.declare_parameter("roll", 0.0)
        self.declare_parameter("pitch", 0.0)
        self.declare_parameter("yaw", 0.0)
        self.declare_parameter("arm_pose_topic", "retarget_points_right")
        self.declare_parameter("eef_frame_name", "fr3_hand_tcp")

        # Load parameters
        self.robot_frame = self.get_parameter("robot_frame").value
        self.arm_frame = self.get_parameter("arm_frame").value
        self.eef_frame_name = self.get_parameter("eef_frame_name").value

        self.transform = TransformStamped()
        self.transform.header.frame_id = self.robot_frame
        self.transform.child_frame_id = self.arm_frame

        # Static TF broadcaster
        self.broadcaster = StaticTransformBroadcaster(self)

        # Publish initial transform
        self.broadcast_tf(
            self.get_parameter("x").value,
            self.get_parameter("y").value,
            self.get_parameter("z").value,
            self.get_parameter("roll").value,
            self.get_parameter("pitch").value,
            self.get_parameter("yaw").value,
        )

        # Service setup
        self.srv = self.create_service(
            SetRotation, "set_rotation", self.set_rotation_callback
        )
        self.snap_srv = self.create_service(
            Trigger, "snap_to_robot_pose", self.snap_callback
        )

        self.get_logger().info("Dynamic static transform publisher started.")

        self.arm_pose_sub = self.create_subscription(
            PoseArray,
            self.get_parameter("arm_pose_topic").value,
            self.arm_pose_callback,
            10,
        )

        self.arm_pose = None

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

    def broadcast_tf(self, x, y, z, roll, pitch, yaw):
        self.get_logger().info(
            f"broadcast_tf with roll={roll}, pitch={pitch}, yaw={yaw}"
        )

        self.transform.transform.translation.x = x
        self.transform.transform.translation.y = y
        self.transform.transform.translation.z = z
        qx, qy, qz, qw = self.rpy_to_quaternion(roll, pitch, yaw)
        self.transform.transform.rotation.x = qx
        self.transform.transform.rotation.y = qy
        self.transform.transform.rotation.z = qz
        self.transform.transform.rotation.w = qw
        self.transform.header.stamp = self.get_clock().now().to_msg()
        self.broadcaster.sendTransform(self.transform)

    def arm_pose_callback(self, msg):
        self.arm_pose = msg

    def snap_callback(self, request, response):
        if self.arm_pose is None:
            error_msg = "No arm pose received yet."
            self.get_logger().warn(error_msg)
            response.success = False
            response.message = error_msg
            return response

        # get robot end effector position
        try:
            robot_name = self.robot_frame.split("/")[0]
            transform = self.tf_buffer.lookup_transform(
                self.robot_frame,
                f"{robot_name}/{self.eef_frame_name}",
                rclpy.time.Time(),
            )
            robot_eef_position = transform.transform.translation
            human_hand_position = self.arm_pose.poses[-1].position

            def objective_function(params, roll, pitch):
                yaw = params[0]

                r = Rotation.from_euler("xyz", [roll, pitch, yaw], degrees=True)
                rotated_hand = r.apply(
                    [
                        human_hand_position.x,
                        human_hand_position.y,
                        human_hand_position.z,
                    ]
                )
                distance = np.linalg.norm(
                    np.array(
                        [
                            robot_eef_position.x,
                            robot_eef_position.y,
                            robot_eef_position.z,
                        ]
                    )
                    - rotated_hand
                )
                return distance

            r = Rotation.from_quat(
                [
                    self.transform.transform.rotation.x,
                    self.transform.transform.rotation.y,
                    self.transform.transform.rotation.z,
                    self.transform.transform.rotation.w,
                ]
            )
            roll, pitch, yaw = r.as_euler("xyz", degrees=True)

            bounds = Bounds([-180], [180])
            res = minimize(
                objective_function,
                [yaw],
                method="trust-constr",
                bounds=bounds,
                args=(roll, pitch),
            )
            optimal_yaw = res.x[0]
            self.get_logger().info(f"Optimal yaw found: {optimal_yaw:.2f} degrees.")

            self.broadcast_tf(
                self.transform.transform.translation.x,
                self.transform.transform.translation.y,
                self.transform.transform.translation.z,
                roll,
                pitch,
                optimal_yaw,
            )

            response.success = True
            response.message = (
                f"Optimal yaw: {optimal_yaw:.2f} degrees. roll, pitch: {roll, pitch}"
            )
            return response
        except Exception as e:
            error_msg = f"Error snapping to robot pose: {e}"
            self.get_logger().error(error_msg)
            response.success = False
            response.message = error_msg
            return response

    def rpy_to_quaternion(self, roll, pitch, yaw):
        r = Rotation.from_euler("xyz", [roll, pitch, yaw], degrees=True)
        qx, qy, qz, qw = r.as_quat()
        return qx, qy, qz, qw

    def set_rotation_callback(self, request, response):
        self.broadcast_tf(
            self.transform.transform.translation.x,
            self.transform.transform.translation.y,
            self.transform.transform.translation.z,
            request.roll,
            request.pitch,
            request.yaw,
        )

        response.success = True
        response.message = "Rotation updated"
        self.get_logger().info(
            f"Updated rotation to [{request.roll}, {request.pitch}, {request.yaw}] degrees."
        )
        return response


def main(args=None):
    rclpy.init(args=args)
    node = DynamicStaticTFPublisher()
    rclpy.spin(node)
    rclpy.shutdown()


if __name__ == "__main__":
    main()

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import TransformStamped
from tf2_ros.static_transform_broadcaster import StaticTransformBroadcaster
from example_msgs.srv import SetRotation
from scipy.spatial.transform import Rotation

class DynamicStaticTFPublisher(Node):

    def __init__(self):
        super().__init__('dynamic_static_tf_publisher')

        # Declare parameters
        self.declare_parameter('parent_frame', 'world')
        self.declare_parameter('child_frame', 'target')
        self.declare_parameter('x', 0.0)
        self.declare_parameter('y', 0.0)
        self.declare_parameter('z', 0.0)
        self.declare_parameter('row', 0.0)
        self.declare_parameter('pitch', 0.0)
        self.declare_parameter('yaw', 0.0)

        # Load parameters
        parent = self.get_parameter('parent_frame').value
        child = self.get_parameter('child_frame').value

        self.transform = TransformStamped()
        self.transform.header.frame_id = parent
        self.transform.child_frame_id = child

        self.transform.transform.translation.x = self.get_parameter('x').value
        self.transform.transform.translation.y = self.get_parameter('y').value
        self.transform.transform.translation.z = self.get_parameter('z').value

        roll = self.get_parameter('row').value
        pitch = self.get_parameter('pitch').value
        yaw = self.get_parameter('yaw').value
        qx, qy, qz, qw = self.rpy_to_quaternion(roll, pitch, yaw)

        self.transform.transform.rotation.x = qx
        self.transform.transform.rotation.y = qy
        self.transform.transform.rotation.z = qz
        self.transform.transform.rotation.w = qw

        # Static TF broadcaster
        self.broadcaster = StaticTransformBroadcaster(self)

        # Publish initial transform
        self.broadcast_tf()

        # Service setup
        self.srv = self.create_service(
            SetRotation,
            'set_rotation',
            self.set_rotation_callback
        )

        self.get_logger().info("Dynamic static transform publisher started.")

    def rpy_to_quaternion(self, roll, pitch, yaw):
        r = Rotation.from_euler('xyz', [roll, pitch, yaw], degrees=True)
        qx, qy, qz, qw = r.as_quat()
        return qx, qy, qz, qw

    def broadcast_tf(self):
        self.transform.header.stamp = self.get_clock().now().to_msg()
        self.broadcaster.sendTransform(self.transform)

    def set_rotation_callback(self, request, response):
        qx, qy, qz, qw = self.rpy_to_quaternion(request.roll, request.pitch, request.yaw)

        self.transform.transform.rotation.x = qx
        self.transform.transform.rotation.y = qy
        self.transform.transform.rotation.z = qz
        self.transform.transform.rotation.w = qw
        self.broadcast_tf()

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


if __name__ == '__main__':
    main()

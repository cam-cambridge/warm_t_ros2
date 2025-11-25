from example_msgs.msg import Landmark, LandmarkArray
from geometry_msgs.msg import Pose, PoseArray
import rclpy
from rclpy.node import Node
from std_msgs.msg import String


class Receiver(Node):
    def __init__(self):
        super().__init__('receiver')
        self.subscription = self.create_subscription(
            PoseArray,
            'landmark_array',
            self.listener_callback,
            10)
        # prevent unused variable warning
        self.subscription

    def listener_callback(self, msg):
        for landmark in msg.poses:
            # self.get_logger().info(
            #     f'Received Landmark - x: {landmark.position.x}, y: {landmark.position.y}, z: {landmark.position.z}'
            # )
            pass


def main(args=None):
    rclpy.init(args=args)
    node = Receiver()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()

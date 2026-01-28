#!/usr/bin/env python3

# ROS2 node that listens to /NS_1/franka/joint_states, renames joints, and republishes to
# /joint_states.

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState


class JointStateSpoofer(Node):
    def __init__(self):
        super().__init__("joint_state_spoofer")

        # Subscriber listens to /joint_state (as requested)
        self.sub = self.create_subscription(
            JointState,
            "franka/joint_states",
            self.callback,
            10,
        )

        # Publisher publishes to /NS_1/franka/joint_states
        self.pub = self.create_publisher(JointState, "/joint_states", 10)

        self.get_logger().info("JointStateSpoofer started")

        self.declare_parameter("re_timestamp", False)
        self.re_timestamp = self.get_parameter("re_timestamp").value

    def map_name(self, name: str) -> str:
        joint_number = int(name[-1])
        if "finger" not in name:
            name = "panda_joint" + str(joint_number)
        return name

    def callback(self, msg: JointState):
        msg.name = [self.map_name(n) for n in msg.name][:7]
        msg.position = msg.position[:7]
        msg.velocity = msg.velocity[:7]
        msg.effort = msg.effort[:7]
        if self.re_timestamp:
            msg.header.stamp = self.get_clock().now().to_msg()
        # publish
        self.pub.publish(msg)


def main(args=None):
    rclpy.init(args=args)
    node = JointStateSpoofer()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()

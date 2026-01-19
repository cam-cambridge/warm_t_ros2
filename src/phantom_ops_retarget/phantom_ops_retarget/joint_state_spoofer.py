#!/usr/bin/env python3

# ROS2 node that listens to /joint_state, renames joints, and republishes to
# /NS_1/franka/joint_states.

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState


class JointStateSpoofer(Node):
    def __init__(self):
        super().__init__("joint_state_spoofer")

        self.declare_parameter("source_topic", "joint_states")
        self.declare_parameter("target_topic", "NS_1/franka/joint_states")

        # Subscriber listens to /joint_state (as requested)
        self.sub = self.create_subscription(
            JointState,
            self.get_parameter("source_topic").get_parameter_value().string_value,
            self.callback,
            10,
        )

        # Publisher publishes to /NS_1/franka/joint_states
        self.pub = self.create_publisher(
            JointState,
            self.get_parameter("target_topic").get_parameter_value().string_value,
            10,
        )

        self.get_logger().info("JointStateSpoofer started")

    def map_name(self, name: str) -> str:
        joint_number = int(name[-1])
        if "finger" not in name:
            name = "fr3_joint" + str(joint_number)
        return name

    def callback(self, msg: JointState):
        msg.name = [self.map_name(n) for n in msg.name][:7]
        msg.position = msg.position[:7]
        msg.velocity = msg.velocity[:7]
        msg.effort = msg.effort[:7]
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

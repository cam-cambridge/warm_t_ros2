import json

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState

#!/usr/bin/env python3
# File: /workspaces/vscode_ros2_workspace/src/phantom_ops_retarget/phantom_ops_retarget/joint_state_spoofer.py
#
# ROS2 node that listens to /joint_state, renames joints, and republishes to
# /NS_1/franka/joint_states.
#
# Usage:
# - By default this node will prefix each incoming joint name with "NS_1/franka/".
# - To provide an explicit mapping, set the `name_map` parameter to a JSON object
#   mapping original_name -> new_name, e.g. '{"joint1":"franka_joint1","joint2":"franka_joint2"}'
# - You can also set `prefix` parameter to change the default prefix behavior.


class JointStateSpoofer(Node):
    def __init__(self):
        super().__init__("joint_state_spoofer")

        # Subscriber listens to /joint_state (as requested)
        self.sub = self.create_subscription(
            JointState,
            "/NS_1/franka/joint_states",
            self.callback,
            10,
        )

        # Publisher publishes to /NS_1/franka/joint_states
        self.pub = self.create_publisher(JointState, "/joint_states", 10)

        self.get_logger().info("JointStateSpoofer started")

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

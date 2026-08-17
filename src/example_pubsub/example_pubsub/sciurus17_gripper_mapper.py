#!/usr/bin/env python3

import rclpy
from rclpy.node import Node
from std_msgs.msg import Float64, Float64MultiArray


def map_distance_to_gripper_position(
    finger_distance,
    threshold=0.05,
    open_position=0.08,
    closed_position=0.0,
):
    """Toggle gripper between open and closed based on a single threshold."""
    if finger_distance >= threshold:
        return float(open_position)
    return float(closed_position)


class Sciurus17GripperMapper(Node):
    def __init__(self):
        super().__init__("sciurus17_gripper_mapper")

        self.declare_parameter("hand_side", "left")
        self.declare_parameter("finger_distance_topic", "/hand/finger_distance")
        self.declare_parameter("gripper_command_topic", "")
        self.declare_parameter("threshold", 0.05)
        self.declare_parameter("open_position", 0.08)
        self.declare_parameter("closed_position", 0.0)

        hand_side = self.get_parameter("hand_side").value
        distance_topic = self.get_parameter("finger_distance_topic").value
        command_topic = self.get_parameter("gripper_command_topic").value

        if not command_topic:
            command_topic = (
                "right_gripper_position_controller/commands"
                if hand_side == "right"
                else "left_gripper_position_controller/commands"
            )

        self._publisher = self.create_publisher(Float64MultiArray, command_topic, 10)
        self._subscription = self.create_subscription(
            Float64, distance_topic, self._distance_callback, 10
        )

        self._threshold = float(self.get_parameter("threshold").value)
        self._open_position = float(self.get_parameter("open_position").value)
        self._closed_position = float(self.get_parameter("closed_position").value)

        self.get_logger().info(
            "Mapped %s -> %s using threshold=%.3f, hand_side=%s",
            distance_topic,
            command_topic,
            self._threshold,
            hand_side,
        )

    def _distance_callback(self, msg):
        target = map_distance_to_gripper_position(
            msg.data,
            threshold=self._threshold,
            open_position=self._open_position,
            closed_position=self._closed_position,
        )

        command_msg = Float64MultiArray()
        command_msg.data = [float(target)]
        self._publisher.publish(command_msg)


def main(args=None):
    rclpy.init(args=args)
    node = Sciurus17GripperMapper()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()

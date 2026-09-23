import time

import rclpy
from pymodbus.client import ModbusSerialClient
from rclpy.node import Node
from std_msgs.msg import Float64


class RobotiqModbusController(Node):
    def __init__(self):
        super().__init__("robotiq_modbus_controller")

        # --- Configurations ---
        self.usb_port = "/dev/ttyUSB0"
        self.slave_id = 9
        self.width_limit = 0.140  # Robotiq 2F-140 max width is 14cm
        self.command_cooldown_seconds = (
            self.declare_parameter("command_cooldown_seconds", 0.1)
            .get_parameter_value()
            .double_value
        )
        self.last_width = 0.0

        # --- Modbus Connection ---
        self.get_logger().info(f"Connecting to gripper on {self.usb_port}...")
        self.client = ModbusSerialClient(
            port=self.usb_port, baudrate=115200, timeout=0.1
        )

        if not self.client.connect():
            self.get_logger().error(
                "Failed to connect! Check USB and 'dialout' permissions."
            )
            return

        # Initialize and calibrate the hardware
        self.activate_gripper()

        # --- ROS 2 Publishers & Timers (NEW) ---
        self.state_pub = self.create_publisher(Float64, "/gripper/current_distance", 10)
        # Read gripper state at 10Hz
        self.timer = self.create_timer(0.1, self.publish_gripper_state)

        # --- ROS 2 Subscriber ---
        self.subscription = self.create_subscription(
            Float64, "/hand/finger_distance", self.listener_callback, 10
        )
        self.get_logger().info("Gripper active. Listening on /hand/finger_distance")

    def activate_gripper(self):
        self.get_logger().info("Activating Gripper (Clearing faults & calibrating)...")
        self.client.write_registers(
            1000, [0x0000, 0x0000, 0x0000], device_id=self.slave_id
        )
        time.sleep(0.5)
        self.client.write_registers(
            1000, [0x0100, 0x0000, 0x0000], device_id=self.slave_id
        )
        time.sleep(3.0)  # Wait for calibration open/close stroke
        self.get_logger().info("Activation complete.")

        msg = Float64()
        msg.data = 0.2
        self.listener_callback(
            msg
        )  # Open gripper to 20cm to ensure it's fully open after calibration

        self.last_width_time = self.get_clock().now()
        self.last_width = 0.2

    def publish_gripper_state(self):
        try:
            # Robotiq's status registers start at 2000.
            # We read 3 registers: 2000, 2001, and 2002.
            result = self.client.read_holding_registers(
                2000, count=3, device_id=self.slave_id
            )

            if not result.isError():
                # Register 2002 holds Actual Position (MSB) and Actual Current (LSB)
                reg_2002 = result.registers[2]

                # Bitwise shift to get the High Byte (0-255 scale)
                actual_pos_raw = (reg_2002 >> 8) & 0xFF

                # Reverse the mapping logic: map 0-255 back to 0.14m - 0.0m
                current_distance = self.width_limit * (1.0 - (actual_pos_raw / 255.0))

                msg = Float64()
                msg.data = current_distance
                self.state_pub.publish(msg)
            else:
                self.get_logger().warn("Failed to read Modbus registers.", once=True)

        except Exception as e:
            self.get_logger().error(f"Modbus read error: {e}", once=True)

    def listener_callback(self, msg):
        target_width = msg.data

        # 1. Handle "Hand Lost" signal (NEW)
        # If tracker sends exactly 0.0, it means hand is lost.
        # By returning early, we don't send a new Modbus command, holding the current width.
        if target_width == 0.0:
            return

        # 2. Safety Clamping (0.001 to 0.14m)
        if target_width > 0.1:
            target_width = 0.08
        else:
            target_width = 0.001

        # 3. Deadband Filtering (Prevent jitter & serial bus spam)
        # if abs(target_width - self.last_width) < 0.005:
        # return

        # 4. Map Distance to Robotiq Registers
        mapped_position = int((1.0 - (target_width / self.width_limit)) * 255.0)
        mapped_position = max(0, min(mapped_position, 255))

        # 5. Formulate and Send Modbus Registers
        registers = [0x0900, mapped_position, 0xFF7F]

        try:
            if target_width != self.last_width:
                if (
                    self.get_clock().now() - self.last_width_time
                    < rclpy.duration.Duration(seconds=self.command_cooldown_seconds)
                ):
                    return

                self.client.write_registers(1000, registers, device_id=self.slave_id)

                # Only update last_width if the write was successful
                self.last_width = target_width
                self.last_width_time = self.get_clock().now()

        except Exception as e:
            self.get_logger().warn(f"Modbus write failed: {e}")


def main(args=None):
    rclpy.init(args=args)
    node = RobotiqModbusController()
    rclpy.spin(node)

    if hasattr(node, "client"):
        node.client.close()
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()

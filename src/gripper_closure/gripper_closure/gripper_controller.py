import rclpy
from rclpy.node import Node
from std_msgs.msg import Float64
from pymodbus.client import ModbusSerialClient
import time

class RobotiqModbusController(Node):
    def __init__(self):
        super().__init__('robotiq_modbus_controller')

        # --- Configurations ---
        self.usb_port = '/dev/ttyUSB0'
        self.slave_id = 9
        self.width_limit = 0.140 # Robotiq 2F-140 max width is 14cm
        self.last_width = 0.0

        # --- Modbus Connection ---
        self.get_logger().info(f"Connecting to gripper on {self.usb_port}...")
        self.client = ModbusSerialClient(
            port=self.usb_port,
            baudrate=115200,
            timeout=0.1
        )

        if not self.client.connect():
            self.get_logger().error("Failed to connect! Check USB and 'dialout' permissions.")
            return

        # Initialize and calibrate the hardware
        self.activate_gripper()

        # --- ROS 2 Subscriber ---
        self.subscription = self.create_subscription(
            Float64,
            '/hand/finger_distance',
            self.listener_callback,
            10)
        self.get_logger().info("Gripper active. Listening on /hand/finger_distance")

    def activate_gripper(self):
        self.get_logger().info("Activating Gripper (Clearing faults & calibrating)...")
        self.client.write_registers(1000, [0x0000, 0x0000, 0x0000], device_id=self.slave_id)
        time.sleep(0.5)
        self.client.write_registers(1000, [0x0100, 0x0000, 0x0000], device_id=self.slave_id)
        time.sleep(3.0) # Wait for calibration open/close stroke
        self.get_logger().info("Activation complete.")

    def listener_callback(self, msg):
        target_width = msg.data

        # 1. Safety Clamping (0.0 to 0.14m)
        target_width = max(0.0, min(target_width, self.width_limit))

        # 2. Deadband Filtering (Prevent jitter & serial bus spam)
        # Only send Modbus command if change is > 2mm
        if abs(target_width - self.last_width) < 0.002:
            return

        # 3. Map Distance to Robotiq Registers
        # 0 position = fully open (140mm)
        # 255 position = fully closed (0mm)
        mapped_position = int((1.0 - (target_width / self.width_limit)) * 255.0)
        mapped_position = max(0, min(mapped_position, 255)) # Safety clamp register

        # 4. Formulate and Send Modbus Registers
        # Reg 1000: 0x0900 (Go To command)
        # Reg 1001: Position (0-255)
        # Reg 1002: Speed and Force (0xFFFF = max speed, max force)
        registers = [
            0x0900,
            mapped_position,
            0x7F7F
        ]

        try:
            self.client.write_registers(1000, registers, device_id=self.slave_id)
        except Exception as e:
            self.get_logger().warn(f"Modbus write failed: {e}")

        self.last_width = target_width

def main(args=None):
    rclpy.init(args=args)
    node = RobotiqModbusController()
    rclpy.spin(node)

    if hasattr(node, 'client'):
        node.client.close()
    node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()

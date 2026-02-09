import rclpy
from rclpy.node import Node
from rclpy.action import ActionClient
from std_msgs.msg import Float64
from franka_msgs.action import Move

class FrankaGripperController(Node):
    def __init__(self):
        super().__init__('franka_gripper_controller')

        self.subscription = self.create_subscription(
            Float64,
            '/hand/finger_distance',
            self.listener_callback,
            10)

        self._action_client = ActionClient(self, Move, '/robot1/franka_gripper/move')

        self.last_width = 0.0
        self.moving = False
        self.width_limit = 0.08 # Franka gripper max width is ~8cm

    def listener_callback(self, msg):
        target_width = msg.data

        # 1. Safety Clamping
        target_width = max(0.0, min(target_width, self.width_limit))

        # 2. Deadband Filtering (Prevent jitter)
        # Only move if change is > 2mm
        if abs(target_width - self.last_width) < 0.002:
            return

        # 3. Action Execution Logic
        # If we are already moving, we might want to wait or cancel.
        # For simplicity, we only send a goal if not currently waiting for a result
        # OR if you need high speed, you check if the server is available.
        if not self.moving:
            self.send_goal(target_width)

    def send_goal(self, width):
        self.moving = True
        goal_msg = Move.Goal()
        goal_msg.width = width
        goal_msg.speed = 0.5 # Adjust speed (m/s)

        self._action_client.wait_for_server()

        self.get_logger().info(f'Sending goal width: {width}')
        self._send_goal_future = self._action_client.send_goal_async(goal_msg)
        self._send_goal_future.add_done_callback(self.goal_response_callback)

        self.last_width = width

    def goal_response_callback(self, future):
        goal_handle = future.result()
        if not goal_handle.accepted:
            self.get_logger().info('Goal rejected')
            self.moving = False
            return

        self._get_result_future = goal_handle.get_result_async()
        self._get_result_future.add_done_callback(self.get_result_callback)

    def get_result_callback(self, future):
        # Action finished
        self.moving = False

def main(args=None):
    rclpy.init(args=args)
    node = FrankaGripperController()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()

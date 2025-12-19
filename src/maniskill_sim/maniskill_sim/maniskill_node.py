import time

import gymnasium as gym
import mani_skill.envs
import numpy as np
import rclpy
from PIL import Image as PILImage
from rclpy.node import Node
from rclpy.qos import QoSProfile
from sensor_msgs.msg import Image, JointState
from std_msgs.msg import Float32MultiArray, Float64MultiArray
from std_srvs.srv import Empty


def numpy_to_image_msg(img: np.ndarray) -> Image:
    """Convert an HxWxC uint8 numpy array (RGB) to sensor_msgs/Image"""

    image = PILImage.fromarray(img)
    img = np.array(image.resize((128, 128)))

    if img is None:
        return None
    if img.ndim == 2:
        height, width = img.shape
        channels = 1
        encoding = "mono8"
    else:
        height, width, channels = img.shape
        if channels == 3:
            encoding = "rgb8"
        elif channels == 4:
            encoding = "rgba8"
        else:
            encoding = "rgb8"

    msg = Image()
    msg.height = int(height)
    msg.width = int(width)
    msg.encoding = encoding
    msg.is_bigendian = 0
    msg.step = int(width * channels)
    # ensure contiguous uint8
    arr = np.ascontiguousarray(img, dtype=np.uint8)
    msg.data = arr.tobytes()
    return msg


class ManiSkillBridge(Node):
    def __init__(self):
        super().__init__("maniskil_bridge")
        qos = QoSProfile(depth=10)
        self.joint_pub = self.create_publisher(JointState, "joint_states", qos)
        self.image_pub = self.create_publisher(Image, "camera/image_raw", qos)
        # self.action_sub = self.create_subscription(
        #     Float32MultiArray, 'action', self.action_callback, qos)

        self.pos_command_sub = self.create_subscription(
            JointState, "position_command", self.position_command_callback, qos
        )

        self.joint_torque_sub = self.create_subscription(
            Float64MultiArray, "joint_torque_command", self.joint_torque_callback, qos
        )

        self.action_pub = self.create_publisher(
            Float32MultiArray, "action_applied", qos
        )

        self.pending_action = None

        # publish at approx 10 Hz
        self.timer = self.create_timer(0.1, self._timer_cb)
        print("ManiSkill bridge node initialized.")

        self.get_logger().set_level(rclpy.logging.LoggingSeverity.DEBUG)
        self.last_joint_state = JointState()

        # declare a string parameter "control_mode" with a default value
        self.declare_parameter("control_mode", "pd_joint_pos")
        self.control_mode = (
            self.get_parameter("control_mode").get_parameter_value().string_value
        )
        self.get_logger().info(f"control_mode parameter: {self.control_mode}")

        self.get_logger().info("Initializing ManiSkill environment...")
        self.env = self._make_env()
        self.env.reset()
        self._publish_joint_state()
        if self.env is None:
            self.get_logger().error("Could not create ManiSkill environment.")

        self.env_reset_server = self.create_service(
            Empty, "reset_env", self.reset_env_callback
        )

        self.action_count = 0

    def reset_env_callback(self, request, response):
        if self.env is not None:
            self.env.reset()
            self._publish_joint_state()
            self.get_logger().info("Environment reset.")
        else:
            self.get_logger().warning("Environment not initialized; cannot reset.")
        return response

    def _make_env(self):
        # Try common creation patterns for ManiSkill envs
        try:
            env = gym.make(
                "PickCube-v1",
                obs_mode="rgb",  # Options: "rgb", "pointcloud", "state"
                control_mode=self.control_mode,
                render_mode="rgb_array",  # For rendering observations
                num_envs=1,  # Number of parallel environments
                # Simulation and control frequencies
                sim_config={"sim_freq": 200, "control_freq": 100},
            )
            return env
        except Exception as e:
            self.get_logger().warning(f"gym.make failed: {e}")

        return None

    def joint_torque_callback(self, msg: Float64MultiArray):
        obs = self.env.get_obs()
        joint_vel = np.array(obs["agent"]["qvel"].cpu().numpy()[0][:7])
        joint_vel += np.array(msg.data[:7]) * 2
        self.pending_action = joint_vel.tolist()
        self._apply_action()

    def position_command_callback(self, msg: JointState):
        # store pending action; will be applied on next timer tick
        try:
            arr = np.array(msg.position, dtype=np.float32)
            self.pending_action = arr
            self._apply_action()
            # self.get_logger().debug(f'Received action of length {len(arr)}')
        except Exception as e:
            self.get_logger().error(f"Failed to parse action message: {e}")

    def _apply_action(self):
        # If pending action present, step environment
        if self.env is None:
            return
        try:
            if self.pending_action is not None:
                action = np.array(list(self.pending_action) + [0])
                self.pending_action = None
            else:
                action = self.env.action_space.sample()
                obs = self.env.get_obs()
                action = obs["agent"]["qpos"].cpu().numpy()[0][:8]

            self.action_pub.publish(Float32MultiArray(data=action))
            obs, reward, terminated, done, info = self.env.step(action)

            self.action_count += 1

            self._publish_joint_state()
        except Exception as e:
            self.get_logger().error(f"Error in _apply_action: {e}")

    def _publish_joint_state(self):
        obs = self.env.get_obs()
        # publish joint state (try to get joint positions if env provides)
        js = JointState()
        js.header.stamp = self.get_clock().now().to_msg()
        js.position = obs["agent"]["qpos"].cpu().numpy().tolist()[0]
        js.name = [f"panda_joint{i+1}" for i in range(7)]
        js.name.append("panda_finger_joint1")
        js.name.append("panda_finger_joint2")
        js.velocity = obs["agent"]["qvel"].cpu().numpy().tolist()[0]
        self.joint_pub.publish(js)

    def _timer_cb(self):
        # publish rendered image
        try:
            # many environments support render(mode='rgb_array')
            img = None
            try:
                img = self.env.render(mode="rgb_array")
            except TypeError:
                img = self.env.render()
            if img is not None:
                img_msg = numpy_to_image_msg(np.asarray(img.cpu().numpy()[0]))
                if img_msg is not None:
                    img_msg.header.stamp = self.get_clock().now().to_msg()
                    self.image_pub.publish(img_msg)
            else:
                self.get_logger().debug("No image returned from render()")

            if self.action_count == 0:
                self._publish_joint_state()
            else:
                self.action_count = 0
        except Exception as e:
            # don't spam logs
            self.get_logger().debug(f"Image publish failed: {e}")


def main(args=None):
    rclpy.init(args=args)
    node = ManiSkillBridge()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()

# Copyright 2024 mujoco_sim contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""ROS2 node wrapping a MuJoCo physics simulation."""

import threading

import mujoco
import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image, JointState


class MuJoCoSimNode(Node):
    """Run a MuJoCo simulation and interface it via ROS2 topics.

    Parameters
    ----------
    model_path : str
        Absolute path to the MuJoCo XML model file (MJCF or URDF).

    Topics
    ------
    Publishes:
        ~/joint_states  (sensor_msgs/JointState) — current joint positions and velocities.
        ~/mujoco/render (sensor_msgs/Image)       — RGB render of the scene at 10 Hz.

    Subscribes:
        ~/joint_commands (sensor_msgs/JointState) — target positions for position actuators.
            Joint names in the message must match actuator names in the model.
    """

    def __init__(self) -> None:
        """Initialise the node, load the MuJoCo model, and start timers."""
        super().__init__("mujoco_sim")

        self.declare_parameter("model_path", "")
        model_path = self.get_parameter("model_path").get_parameter_value().string_value

        if not model_path:
            self.get_logger().fatal("'model_path' parameter must be set")
            raise ValueError("'model_path' parameter is required")

        self._model = mujoco.MjModel.from_xml_path(model_path)
        self._data = mujoco.MjData(self._model)
        self._renderer = mujoco.Renderer(self._model)

        # Protects _data and _renderer from concurrent access between timer callbacks.
        self._lock = threading.Lock()

        self._joint_names: list[str] = [
            self._model.joint(i).name for i in range(self._model.njnt)
        ]
        self._joint_qpos_adr: dict[str, int] = {
            self._model.joint(i).name: int(self._model.jnt_qposadr[i])
            for i in range(self._model.njnt)
        }
        self._joint_dof_adr: dict[str, int] = {
            self._model.joint(i).name: int(self._model.jnt_dofadr[i])
            for i in range(self._model.njnt)
        }
        # Maps actuator name → ctrl array index for position control.
        self._actuator_ctrl_idx: dict[str, int] = {
            self._model.actuator(i).name: i for i in range(self._model.nu)
        }

        self._joint_state_pub = self.create_publisher(JointState, "joint_states", 10)
        self._render_pub = self.create_publisher(Image, "mujoco/render", 10)
        self.create_subscription(JointState, "joint_commands", self._cmd_cb, 10)

        sim_dt = float(self._model.opt.timestep)
        self._sim_timer = self.create_timer(sim_dt, self._sim_step_cb)
        self._render_timer = self.create_timer(0.1, self._render_cb)  # 10 Hz

        self.get_logger().info(
            f"MuJoCo sim started | model: {model_path} | "
            f"timestep: {sim_dt:.4f} s | joints: {self._joint_names} | "
            f"actuators: {list(self._actuator_ctrl_idx.keys())}"
        )

        self.render_cam = mujoco.MjvCamera()
        self.render_cam.type = mujoco.mjtCamera.mjCAMERA_FREE

        self.render_cam.lookat[:] = [0, 0, 0.5]  # point camera at this location
        self.render_cam.distance = 2.0  # distance from lookat
        self.render_cam.azimuth = 90  # rotation around vertical axis
        self.render_cam.elevation = -20  # tilt

    # ------------------------------------------------------------------
    # Subscriber callbacks
    # ------------------------------------------------------------------

    def _cmd_cb(self, msg: JointState) -> None:
        """Apply position commands to matching MuJoCo actuators."""
        with self._lock:
            for i, name in enumerate(msg.name):
                if name not in self._actuator_ctrl_idx:
                    self.get_logger().warn(
                        f"Actuator '{name}' not found in model — command ignored",
                        throttle_duration_sec=5.0,
                    )
                    continue
                if msg.position and i < len(msg.position):
                    self._data.ctrl[self._actuator_ctrl_idx[name]] = msg.position[i]

    # ------------------------------------------------------------------
    # Timer callbacks
    # ------------------------------------------------------------------

    def _sim_step_cb(self) -> None:
        """Advance the simulation by one timestep and publish joint states."""
        with self._lock:
            mujoco.mj_step(self._model, self._data)
            stamp = self.get_clock().now().to_msg()
            positions = [
                float(self._data.qpos[self._joint_qpos_adr[n]])
                for n in self._joint_names
            ]
            velocities = [
                float(self._data.qvel[self._joint_dof_adr[n]])
                for n in self._joint_names
            ]

        msg = JointState()
        msg.header.stamp = stamp
        msg.name = self._joint_names
        msg.position = positions
        msg.velocity = velocities
        self._joint_state_pub.publish(msg)

    def _render_cb(self) -> None:
        """Render the current scene and publish as an RGB image at 10 Hz."""
        with self._lock:
            self._renderer.update_scene(self._data, camera=self.render_cam)
            pixels: np.ndarray = self._renderer.render()  # (H, W, 3) uint8

        msg = Image()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.height, msg.width = int(pixels.shape[0]), int(pixels.shape[1])
        msg.encoding = "rgb8"
        msg.is_bigendian = False
        msg.step = msg.width * 3
        msg.data = pixels.tobytes()
        self._render_pub.publish(msg)


def main(args=None) -> None:
    """Entrypoint for the mujoco_sim_node executable."""
    rclpy.init(args=args)
    node = MuJoCoSimNode()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()

"""ROS2 node that toggles rosbag recording via a service call."""

import os
import shutil
import signal
import subprocess
from datetime import datetime

import rclpy
from rclpy.node import Node
from std_msgs.msg import String
from std_srvs.srv import Trigger


class RosbagRecorder(Node):
    """Node that starts/stops rosbag recording when a service is called."""

    def __init__(self):
        super().__init__("rosbag_recorder")

        self.declare_parameter("output_dir", ".")
        self.declare_parameter("topics", [""])
        self.declare_parameter("record_all", True)
        self.declare_parameter(
            "exclude_regex",
            ".*(image_raw|depth/image_rect_raw|aligned_depth_to_color)(?!/compressed).*",
        )
        self.declare_parameter("status_rate", 1.0)

        self._recording_process = None
        self._bag_path = ""

        self._srv = self.create_service(
            Trigger, "~/toggle_recording", self._toggle_recording_cb
        )
        self._delete_srv = self.create_service(
            Trigger, "~/delete_last_recording", self._delete_last_recording_cb
        )

        self._status_pub = self.create_publisher(String, "~/recording_status", 10)

        status_rate = (
            self.get_parameter("status_rate").get_parameter_value().double_value
        )
        self._timer = self.create_timer(1.0 / status_rate, self._publish_status)

        self.get_logger().info(
            "Rosbag recorder ready. Call ~/toggle_recording to start/stop."
        )

    @property
    def is_recording(self) -> bool:
        return self._recording_process is not None

    def _toggle_recording_cb(
        self, request: Trigger.Request, response: Trigger.Response
    ) -> Trigger.Response:
        if self.is_recording:
            response = self._stop_recording(response)
        else:
            response = self._start_recording(response)
        return response

    def _start_recording(self, response: Trigger.Response) -> Trigger.Response:
        output_dir = self.get_parameter("output_dir").get_parameter_value().string_value
        record_all = self.get_parameter("record_all").get_parameter_value().bool_value
        exclude_regex = (
            self.get_parameter("exclude_regex").get_parameter_value().string_value
        )
        topics = self.get_parameter("topics").get_parameter_value().string_array_value

        timestamp = datetime.now().strftime("%Y_%m_%d-%H_%M_%S")
        self._bag_path = os.path.join(output_dir, f"recording_{timestamp}")

        cmd = ["ros2", "bag", "record", "-o", self._bag_path]
        if record_all:
            cmd.append("--all")
            if exclude_regex:
                cmd.extend(["--exclude", exclude_regex])
        else:
            cmd.extend(list(topics))
        self.get_logger().info(f"Starting recording: {' '.join(cmd)}")

        try:
            self._recording_process = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                preexec_fn=os.setsid,
            )
            response.success = True
            response.message = f"Recording started: {self._bag_path}"
        except Exception as e:
            self.get_logger().error(f"Failed to start recording: {e}")
            response.success = False
            response.message = str(e)

        return response

    def _stop_recording(self, response: Trigger.Response) -> Trigger.Response:
        if self._recording_process is None:
            response.success = False
            response.message = "No active recording to stop."
            return response

        self.get_logger().info("Stopping recording...")
        try:
            os.killpg(os.getpgid(self._recording_process.pid), signal.SIGINT)
            self._recording_process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            os.killpg(os.getpgid(self._recording_process.pid), signal.SIGKILL)
            self._recording_process.wait()
        except Exception as e:
            self.get_logger().error(f"Error stopping recording: {e}")
            response.success = False
            response.message = str(e)
            self._recording_process = None
            return response

        self._recording_process = None
        response.success = True
        response.message = f"Recording stopped: {self._bag_path}"
        self.get_logger().info(f"Recording saved to {self._bag_path}")
        return response

    def _delete_last_recording_cb(
        self, request: Trigger.Request, response: Trigger.Response
    ) -> Trigger.Response:
        if self.is_recording:
            response.success = False
            response.message = "Cannot delete while recording is active."
            return response

        if not self._bag_path or not os.path.exists(self._bag_path):
            response.success = False
            response.message = "No previous recording found to delete."
            return response

        try:
            shutil.rmtree(self._bag_path)
            self.get_logger().info(f"Deleted recording: {self._bag_path}")
            response.success = True
            response.message = f"Deleted: {self._bag_path}"
            self._bag_path = ""
        except Exception as e:
            self.get_logger().error(f"Failed to delete recording: {e}")
            response.success = False
            response.message = str(e)

        return response

    def _publish_status(self):
        msg = String()
        if self.is_recording:
            msg.data = f"recording:{self._bag_path}"
        else:
            msg.data = "idle"
        self._status_pub.publish(msg)

    def destroy_node(self):
        if self.is_recording:
            self.get_logger().info("Shutting down — stopping active recording.")
            response = Trigger.Response()
            self._stop_recording(response)
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = RosbagRecorder()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()

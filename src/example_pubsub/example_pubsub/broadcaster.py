import json
import socket
import tempfile
import threading
from pathlib import Path

import rclpy
import uvicorn
from ament_index_python.packages import get_package_share_directory
from fastapi import FastAPI
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

# from example_msgs.msg import Landmark, LandmarkArray
from geometry_msgs.msg import Pose, PoseArray
from rclpy.node import Node
from std_msgs.msg import Float32
from visualization_msgs.msg import Marker, MarkerArray


class Broadcaster(Node):
    def __init__(self, http_host="0.0.0.0", http_port=8000):
        super().__init__("broadcaster")
        # Publisher for LandmarkArray messages created from incoming HTTP JSON
        self.publisher_ = self.create_publisher(PoseArray, "landmark_array", 10)

        self.marker_publisher = self.create_publisher(
            MarkerArray, "landmark_marker_array", 10
        )

        self.finger_distance_publisher = self.create_publisher(
            Float32, "finger_distance", 10
        )

        # Create a timer to publish finger_distance periodically (every 100ms)
        self._last_finger_distance = 0.0
        self.create_timer(
            0.1,
            lambda: self.finger_distance_publisher.publish(
                Float32(data=float(self._last_finger_distance))
            ),
        )

        # Simple FastAPI app served in a background thread
        self.app = FastAPI()

        @self.app.post("/finger_distance/")
        async def finger_distance_endpoint(request: dict):
            self._last_finger_distance = request.get("landmarks", [])[0].get("z", 0.0)
            return JSONResponse(
                status_code=200,
                content={"distance": self._last_finger_distance},
            )

        @self.app.post("/landmark_array/")
        async def landmark_array_endpoint(request: dict):
            # Expect request to be a dict with a 'landmarks' list
            landmarks = (
                request.get("landmarks", []) if isinstance(request, dict) else []
            )

            landmark_array_msg = PoseArray()
            ma = MarkerArray()
            landmark_array_msg.header.frame_id = "camera_frame"
            landmark_array_msg.header.stamp = self.get_clock().now().to_msg()
            for idx, lm in enumerate(landmarks):
                self.get_logger().debug(f"Processing landmark entry: {lm}")
                try:
                    p = Pose()
                    p.position.x = float(lm.get("x", 0.0))
                    p.position.y = float(lm.get("y", 0.0))
                    p.position.z = float(lm.get("z", 0.0))
                    landmark_array_msg.poses.append(p)

                    m = Marker()
                    m.header.frame_id = "camera_frame"
                    m.header.stamp = self.get_clock().now().to_msg()
                    m.ns = "landmarks"
                    m.id = idx
                    m.type = Marker.SPHERE
                    m.action = Marker.ADD
                    m.pose = p
                    m.scale.x = 0.05
                    m.scale.y = 0.05
                    m.scale.z = 0.05
                    m.color.r = 0.0
                    m.color.g = 1.0
                    m.color.b = 0.0
                    m.color.a = 0.8
                    m.lifetime = rclpy.duration.Duration(seconds=5).to_msg()
                    ma.markers.append(m)
                except Exception as e:
                    self.get_logger().warning(f"Invalid landmark entry {lm}: {e}")

            # publish the message
            self.publisher_.publish(landmark_array_msg)
            self.marker_publisher.publish(ma)
            # self.get_logger().info(
            #     f'Published PoseArray message with {len(landmark_array_msg.poses)} poses'
            # )

            return JSONResponse(
                status_code=200,
                content={
                    "message": "Landmarks processed successfully.",
                },
            )

        frontend_dir = (
            Path(get_package_share_directory("example_pubsub"))
            / "resource"
            / "frontend"
        )

        # Serve the frontend HTML
        print(f"Serving frontend from: {frontend_dir}")
        self.app.mount(
            "/frontend/",
            StaticFiles(directory=str(frontend_dir), html=True, follow_symlink=True),
            name="frontend",
        )

        hand_detection_dir = (
            Path(get_package_share_directory("example_pubsub"))
            / "resource"
            / "hand_detection"
        )
        print(f"Serving hand detection frontend from: {hand_detection_dir}")
        self.app.mount(
            "/hand_detection/",
            StaticFiles(
                directory=str(hand_detection_dir), html=True, follow_symlink=True
            ),
            name="hand_detection",
        )

        # Serve the urdf, but modified
        panda_description_dir = Path(get_package_share_directory("panda_ros2_gazebo"))
        example_pubsub_share_dir = Path(get_package_share_directory("example_pubsub"))

        @self.app.get("/robot_description/urdf/{filename}")
        async def urdf_modified(filename: str):
            if filename == "panda.urdf":
                urdf_path = (
                    panda_description_dir
                    / "description"
                    / "models"
                    / "panda"
                    / "panda.urdf"
                )
            elif filename == "fr3_robotiq.urdf":
                urdf_path = (
                    example_pubsub_share_dir / "resource" / "urdfs" / "fr3_robotiq.urdf"
                )
            else:
                return JSONResponse(
                    status_code=404, content={"error": "File not found"}
                )
            with open(urdf_path, "r") as f:
                urdf_content = f.read()

            # Modify the urdf content as needed
            resolve_list = [
                (
                    "file://$(find panda_ros2_gazebo)",
                    f"http://localhost:{http_port}/panda_description/urdf",
                ),
                (
                    "package://robotiq_2f_140_gripper_visualization/meshes",
                    f"http://localhost:{http_port}/mesh_files/robotiq_2f_140_gripper_visualization/",
                ),
                (
                    "package://franka_description/meshes/robot_arms/fr3",
                    f"http://localhost:{http_port}/mesh_files/fr3/",
                ),
                (
                    "/workspaces/phantom_ops_ros2/src/example_pubsub/resource/meshes/fr3/",
                    f"http://{socket.gethostname()}:{http_port}/mesh_files/fr3/",
                ),
                (
                    "/workspaces/phantom_ops_ros2/src/example_pubsub/resource/meshes/robotiq_2f_140_gripper_visualization/",
                    f"http://{socket.gethostname()}:{http_port}/mesh_files/robotiq_2f_140_gripper_visualization/",
                ),
            ]
            for old, new in resolve_list:
                urdf_content = urdf_content.replace(old, new)

            # Create a temporary modified file
            temp_file = tempfile.NamedTemporaryFile(delete=False, suffix=".txt")
            temp_file.write(urdf_content.encode("utf-8"))
            temp_file.close()

            # Serve the modified file
            response = FileResponse(
                path=temp_file.name, filename="panda.urdf", media_type="text/plain"
            )

            return response

        # Serve panda_description files
        self.app.mount(
            "/panda_description_files/",
            StaticFiles(directory=str(panda_description_dir), follow_symlink=True),
            name="panda_description",
        )

        # Serve mesh files
        self.app.mount(
            "/mesh_files/",
            StaticFiles(
                directory=str(example_pubsub_share_dir / "resource" / "meshes"),
                follow_symlink=True,
            ),
            name="mesh_files",
        )

        # Start HTTP server in a background thread
        self._http_thread = threading.Thread(
            target=self._run_uvicorn,
            args=(http_host, http_port),
            daemon=True,
        )
        self._http_thread.start()

    def _run_uvicorn(self, host, port):
        # uvicorn.run is blocking; run it in this thread
        try:
            uvicorn.run(self.app, host=host, port=port, log_level="info")
        except Exception as e:
            self.get_logger().error(f"HTTP server failed: {e}")


def main(args=None):
    rclpy.init(args=args)
    node = Broadcaster()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()

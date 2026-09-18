from __future__ import annotations

import json
import struct
import threading
import time
from dataclasses import dataclass
from enum import IntEnum
from typing import List, Optional, Sequence, Union

import rclpy
from geometry_msgs.msg import Pose, PoseArray
from rclpy.node import Node
from std_msgs.msg import Float64, Header
from visualization_msgs.msg import Marker, MarkerArray
from websockets.exceptions import WebSocketException
from websockets.sync.client import connect

BytesLike = Union[bytes, bytearray, memoryview]


class KeypointsParseError(ValueError):
    pass


class MessageType(IntEnum):
    KEYPOINTS_PAYLOAD_HEADER = 3
    KEYPOINTS_BLOCK_HEADER = 4
    KEYPOINTS_PAYLOAD_FOOTER = 5


class BlockKind(IntEnum):
    KEYPOINTS_3D = 0
    SKELETON_3D = 1
    SKELETON_OVERLAY_2D = 2
    CHARUCO_OVERLAY_2D = 3


class DtypeCode(IntEnum):
    FLOAT32 = 0
    FLOAT64 = 1


CAMERA_ID_BYTES = 16
TRACKER_ID_BYTES = 32

KEYPOINTS_PAYLOAD_HEADER_SIZE = 24
KEYPOINTS_PAYLOAD_FOOTER_SIZE = 24
KEYPOINTS_BLOCK_HEADER_SIZE = 60


@dataclass(frozen=True)
class KeypointBlock:
    kind: BlockKind
    tracker_id: str
    camera_id: str
    num_points: int
    dims: int
    dtype_code: DtypeCode
    interleaved: Sequence[float]
    point_names: Optional[List[str]]


@dataclass(frozen=True)
class ParsedKeypointsMessage:
    frame_number: int
    blocks: List[KeypointBlock]


def is_keypoints_message(buffer: BytesLike) -> bool:
    mv = memoryview(buffer)
    return len(mv) >= 1 and mv[0] == MessageType.KEYPOINTS_PAYLOAD_HEADER


def parse_keypoints_message(buffer: BytesLike) -> ParsedKeypointsMessage:
    mv = memoryview(buffer)
    total_len = len(mv)

    if total_len < KEYPOINTS_PAYLOAD_HEADER_SIZE + KEYPOINTS_PAYLOAD_FOOTER_SIZE:
        raise KeypointsParseError(f"Keypoints buffer too small: {total_len} bytes")

    header_type = _u8(mv, 0)
    if header_type != MessageType.KEYPOINTS_PAYLOAD_HEADER:
        raise KeypointsParseError(
            f"Unexpected payload header message_type={header_type}"
        )

    frame_number = _i64_le(mv, 8)
    num_blocks = _u32_le(mv, 16)

    blocks: List[KeypointBlock] = []
    cursor = KEYPOINTS_PAYLOAD_HEADER_SIZE

    for b in range(num_blocks):
        if cursor + KEYPOINTS_BLOCK_HEADER_SIZE > total_len:
            raise KeypointsParseError(f"Block {b} header runs past end of buffer")

        message_type = _u8(mv, cursor + 0)
        if message_type != MessageType.KEYPOINTS_BLOCK_HEADER:
            raise KeypointsParseError(
                f"Block {b} has unexpected message_type={message_type}"
            )

        kind_raw = _u8(mv, cursor + 1)
        dtype_raw = _u8(mv, cursor + 2)
        dims = _u8(mv, cursor + 3)

        if dims not in (2, 3):
            raise KeypointsParseError(f"Block {b} has unsupported dims={dims}")

        try:
            kind = BlockKind(kind_raw)
        except ValueError as e:
            raise KeypointsParseError(
                f"Block {b} has unknown block_kind={kind_raw}"
            ) from e

        try:
            dtype_code = DtypeCode(dtype_raw)
        except ValueError as e:
            raise KeypointsParseError(
                f"Block {b} has unknown dtype_code={dtype_raw}"
            ) from e

        camera_id = _read_ascii_field(mv, cursor + 4, CAMERA_ID_BYTES)
        tracker_id = _read_ascii_field(mv, cursor + 20, TRACKER_ID_BYTES)
        num_points = _u32_le(mv, cursor + 52)
        data_byte_length = _u32_le(mv, cursor + 56)

        dtype_size = _dtype_byte_size(dtype_code)
        expected_float_bytes = num_points * (dims + 1) * dtype_size

        cursor += KEYPOINTS_BLOCK_HEADER_SIZE
        block_data_start = cursor
        block_data_end = block_data_start + data_byte_length

        if block_data_end > total_len:
            raise KeypointsParseError(f"Block {b} data runs past end of buffer")

        point_names: Optional[List[str]] = None
        float_offset = block_data_start

        # Optional embedded names format:
        # [4 bytes names_len][names_len bytes of null-delimited utf-8][padding][float payload]
        if (
            data_byte_length > expected_float_bytes
            and data_byte_length >= expected_float_bytes + 4
        ):
            names_len = _u32_le(mv, block_data_start)
            names_start = block_data_start + 4
            names_end = names_start + names_len

            if (
                names_len > 0
                and names_end <= block_data_end
                and (names_end + expected_float_bytes) <= block_data_end
            ):
                names_blob = bytes(mv[names_start:names_end])
                names = [
                    chunk.decode("utf-8", errors="replace")
                    for chunk in names_blob.split(b"\x00")
                    if chunk
                ]
                if len(names) == num_points:
                    point_names = names
                    float_offset = _align_up(names_end, dtype_size)

        if float_offset + expected_float_bytes > block_data_end:
            raise KeypointsParseError(
                f"Block {b} float payload out of range "
                f"(offset={float_offset}, expected={expected_float_bytes}, block_end={block_data_end})"
            )

        element_count = num_points * (dims + 1)
        interleaved = _unpack_interleaved(mv, float_offset, element_count, dtype_code)

        blocks.append(
            KeypointBlock(
                kind=kind,
                tracker_id=tracker_id,
                camera_id=camera_id,
                num_points=num_points,
                dims=dims,
                dtype_code=dtype_code,
                interleaved=interleaved,
                point_names=point_names,
            )
        )

        cursor = float_offset + expected_float_bytes

    if cursor + KEYPOINTS_PAYLOAD_FOOTER_SIZE > total_len:
        raise KeypointsParseError(
            f"Footer runs past end of buffer (cursor={cursor}, total={total_len})"
        )

    footer_type = _u8(mv, cursor + 0)
    if footer_type != MessageType.KEYPOINTS_PAYLOAD_FOOTER:
        raise KeypointsParseError(f"Footer has unexpected message_type={footer_type}")

    return ParsedKeypointsMessage(frame_number=frame_number, blocks=blocks)


def _dtype_byte_size(code: DtypeCode) -> int:
    if code == DtypeCode.FLOAT32:
        return 4
    if code == DtypeCode.FLOAT64:
        return 8
    raise KeypointsParseError(f"Unsupported dtype code: {code}")


def _read_ascii_field(mv: memoryview, offset: int, size: int) -> str:
    raw = bytes(mv[offset : offset + size])
    zero = raw.find(b"\x00")
    if zero != -1:
        raw = raw[:zero]
    return raw.decode("ascii", errors="replace")


def _align_up(value: int, alignment: int) -> int:
    return (value + alignment - 1) & ~(alignment - 1)


def _u8(mv: memoryview, offset: int) -> int:
    return mv[offset]


def _u32_le(mv: memoryview, offset: int) -> int:
    return struct.unpack_from("<I", mv, offset)[0]


def _i64_le(mv: memoryview, offset: int) -> int:
    return struct.unpack_from("<q", mv, offset)[0]


def _unpack_interleaved(
    mv: memoryview, offset: int, element_count: int, dtype_code: DtypeCode
) -> Sequence[float]:
    if dtype_code == DtypeCode.FLOAT32:
        return struct.unpack_from(f"<{element_count}f", mv, offset)
    if dtype_code == DtypeCode.FLOAT64:
        return struct.unpack_from(f"<{element_count}d", mv, offset)
    raise KeypointsParseError(f"Unsupported dtype code: {dtype_code}")


KEYPOINT_NAME_TO_MIDEAPIPE_KEYPOINT_INDEX = {
    "left_ankle": "LEFT_ANKLE",
    "left_big_toe": "LEFT_FOOT_INDEX",
    "left_elbow": "LEFT_ELBOW",
    "left_eye": "LEFT_EYE",
    "left_hand_forefinger1": "LEFT_INDEX",
    "left_hand_root": "LEFT_WRIST",
    "left_hand_forefinger1": "LEFT_INDEX",
    "left_hand_forefinger2": "LEFT_INDEX",
    "left_hand_forefinger3": "LEFT_INDEX",
    "left_hand_forefinger4": "LEFT_INDEX",
    "left_hand_middle_finger1": "LEFT_MIDDLE",
    "left_hand_middle_finger2": "LEFT_MIDDLE",
    "left_hand_middle_finger3": "LEFT_MIDDLE",
    "left_hand_middle_finger4": "LEFT_MIDDLE",
    "left_hand_pinky_finger1": "LEFT_PINKY",
    "left_hand_pinky_finger2": "LEFT_PINKY",
    "left_hand_pinky_finger3": "LEFT_PINKY",
    "left_hand_pinky_finger4": "LEFT_PINKY",
    "left_hand_ring_finger1": "LEFT_RING",
    "left_hand_ring_finger2": "LEFT_RING",
    "left_hand_ring_finger3": "LEFT_RING",
    "left_hand_ring_finger4": "LEFT_RING",
    "left_hand_thumb1": "LEFT_THUMB",
    "left_hand_thumb2": "LEFT_THUMB",
    "left_hand_thumb3": "LEFT_THUMB",
    "left_hand_thumb4": "LEFT_THUMB",
    "left_knee": "LEFT_KNEE",
    "left_shoulder": "LEFT_SHOULDER",
    "left_hip": "LEFT_HIP",
    "right_ankle": "RIGHT_ANKLE",
    "right_ear": "RIGHT_EAR",
    "right_elbow": "RIGHT_ELBOW",
    "right_eye": "RIGHT_EYE",
    "right_hand_forefinger1": "RIGHT_INDEX",
    "right_hand_forefinger2": "RIGHT_INDEX",
    "right_hand_forefinger3": "RIGHT_INDEX",
    "right_hand_forefinger4": "RIGHT_INDEX",
    "right_hand_middle_finger1": "RIGHT_MIDDLE",
    "right_hand_middle_finger2": "RIGHT_MIDDLE",
    "right_hand_middle_finger3": "RIGHT_MIDDLE",
    "right_hand_middle_finger4": "RIGHT_MIDDLE",
    "right_hand_pinky_finger1": "RIGHT_PINKY",
    "right_hand_pinky_finger2": "RIGHT_PINKY",
    "right_hand_pinky_finger3": "RIGHT_PINKY",
    "right_hand_pinky_finger4": "RIGHT_PINKY",
    "right_hand_ring_finger1": "RIGHT_RING",
    "right_hand_ring_finger2": "RIGHT_RING",
    "right_hand_ring_finger3": "RIGHT_RING",
    "right_hand_ring_finger4": "RIGHT_RING",
    "right_hand_root": "RIGHT_WRIST",
    "right_hand_thumb1": "RIGHT_THUMB",
    "right_hand_thumb2": "RIGHT_THUMB",
    "right_hand_thumb3": "RIGHT_THUMB",
    "right_hand_thumb4": "RIGHT_THUMB",
    "right_heel": "RIGHT_HEEL",
    "right_hip": "RIGHT_HIP",
    "right_knee": "RIGHT_KNEE",
    "right_shoulder": "RIGHT_SHOULDER",
    "right_small_toe": "RIGHT_FOOT_INDEX",
    "right_wrist": "RIGHT_WRIST",
}

MEDIAPIPE_POSE_LANDMARKS = [
    "NOSE",  # 0
    "LEFT_EYE_INNER",  # 1
    "LEFT_EYE",  # 2
    "LEFT_EYE_OUTER",  # 3
    "RIGHT_EYE_INNER",  # 4
    "RIGHT_EYE",  # 5
    "RIGHT_EYE_OUTER",  # 6
    "LEFT_EAR",  # 7
    "RIGHT_EAR",  # 8
    "MOUTH_LEFT",  # 9
    "MOUTH_RIGHT",  # 10
    "LEFT_SHOULDER",  # 11
    "RIGHT_SHOULDER",  # 12
    "LEFT_ELBOW",  # 13
    "RIGHT_ELBOW",  # 14
    "LEFT_WRIST",  # 15
    "RIGHT_WRIST",  # 16
    "LEFT_PINKY",  # 17
    "RIGHT_PINKY",  # 18
    "LEFT_INDEX",  # 19
    "RIGHT_INDEX",  # 20
    "LEFT_THUMB",  # 21
    "RIGHT_THUMB",  # 22
    "LEFT_HIP",  # 23
    "RIGHT_HIP",  # 24
    "LEFT_KNEE",  # 25
    "RIGHT_KNEE",  # 26
    "LEFT_ANKLE",  # 27
    "RIGHT_ANKLE",  # 28
    "LEFT_HEEL",  # 29
    "RIGHT_HEEL",  # 30
    "LEFT_FOOT_INDEX",  # 31
    "RIGHT_FOOT_INDEX",  # 32
]

MEDIAPIPE_ESSENTIAL_POSE_LANDMARKS = [
    "LEFT_HIP",
    "LEFT_SHOULDER",
    "LEFT_ELBOW",
    "LEFT_WRIST",
    "LEFT_PINKY",
    "LEFT_INDEX",
    "LEFT_THUMB",
    "RIGHT_HIP",
    "RIGHT_SHOULDER",
    "RIGHT_ELBOW",
    "RIGHT_WRIST",
    "RIGHT_PINKY",
    "RIGHT_INDEX",
    "RIGHT_THUMB",
]


class FreeMoCapAdaptor(Node):
    def __init__(self):
        super().__init__("freemocap_adaptor")

        self.landmark_publisher = self.create_publisher(
            PoseArray, "freemocap/landmarks", 10
        )

        self.landmark_visualization_publisher = self.create_publisher(
            MarkerArray, "freemocap/landmark_visualization", 10
        )

        self._publish_interval = 1.0 / 20.0  # 20 Hz
        self._last_publish_time = 0.0

        self._ws_stop_event = threading.Event()
        self._ws_thread = threading.Thread(
            target=self._websocket_worker,
            name="freemocap_websocket_thread",
            daemon=True,
        )
        self._ws_thread.start()

        self.finger_distance_publisher = self.create_publisher(
            Float64, "hand/finger_distance", 10
        )

        self.get_logger().info("FreeMoCap Adaptor node started")

    def _websocket_worker(self):
        websocket_uri = "ws://localhost:53117/websocket/connect"
        schema_seen = False
        message_count = 0
        while not self._ws_stop_event.is_set():
            try:
                with connect(websocket_uri, open_timeout=2, close_timeout=1) as ws:
                    self.get_logger().info(
                        f"Connected to FreeMoCap websocket: {websocket_uri}"
                    )
                    while not self._ws_stop_event.is_set():
                        try:
                            message = ws.recv(timeout=1.0)
                            binary_payload = message
                        except TimeoutError:
                            continue

                        if message is None:
                            continue

                        if isinstance(message, bytes):
                            message_text = message.decode("utf-8", errors="replace")
                        else:
                            message_text = str(message)

                        try:
                            payload = json.loads(message_text)
                        except json.JSONDecodeError:
                            payload = None

                        message_count += 1
                        if isinstance(payload, dict):
                            message_type = payload.get("message_type", "unknown")
                            self.get_logger().debug(
                                f"WebSocket message #{message_count}: type={message_type}, keys={list(payload.keys())}"
                            )
                            if message_type == "frontend_payload":
                                self.get_logger().debug(
                                    f"Received frontend_payload: {payload}"
                                )
                                frame_number = int(payload.get("frame_number"))
                                reply_msg = {
                                    "frameNumber": frame_number,
                                }
                                self.get_logger().debug(
                                    f"Replying to frame {frame_number} with: {reply_msg}"
                                )
                                ws.send(json.dumps(reply_msg))
                        else:
                            self.get_logger().debug(
                                f"WebSocket message #{message_count}: non-JSON payload ({len(message_text)} chars)"
                            )
                            try:
                                parsed_message = parse_keypoints_message(binary_payload)
                                self.get_logger().debug(str(parsed_message))
                                frame_number = parsed_message.frame_number
                                self.get_logger().debug(
                                    f"Parsed frame number: {frame_number}"
                                )
                                blocks = parsed_message.blocks
                                self.get_logger().debug(f"Parsed blocks: {blocks}")
                                for block in blocks:
                                    tracker_id = block.tracker_id
                                    self.get_logger().debug(
                                        f"Parsed tracker_id: {tracker_id}"
                                    )
                                    if tracker_id == "skeleton3d":
                                        keypoints = {
                                            point_name: {
                                                "x": block.interleaved[
                                                    index * (block.dims + 1)
                                                ],
                                                "y": block.interleaved[
                                                    index * (block.dims + 1) + 1
                                                ],
                                                "z": block.interleaved[
                                                    index * (block.dims + 1) + 2
                                                ],
                                            }
                                            for index, point_name in enumerate(
                                                block.point_names or []
                                            )
                                        }
                                        self.get_logger().debug(
                                            f"Parsed keypoints for skeleton3d: {keypoints}"
                                        )
                                        point_names = block.point_names
                                        self.get_logger().debug(
                                            f"Parsed point names for skeleton3d: {point_names}"
                                        )

                                        self.publish_landmarks(keypoints, point_names)

                            except:
                                pass

                        if not schema_seen:
                            if isinstance(payload, dict) and "schemas" in payload:
                                schemas = payload.get("schemas", {})
                                if isinstance(schemas, dict):
                                    self.get_logger().info(
                                        f"Received tracker_schemas with {len(schemas)} trackers: {list(schemas.keys())}"
                                    )
                                    schema_seen = True
                                else:
                                    self.get_logger().info(
                                        "Received tracker_schemas message with non-dict schemas field"
                                    )
                                    schema_seen = True

                        self.get_logger().debug(
                            f"Received FreeMoCap websocket message ({len(message_text)} chars)"
                        )
            except (
                ConnectionRefusedError,
                OSError,
                TimeoutError,
                WebSocketException,
            ) as exc:
                self.get_logger().warn(
                    f"WebSocket connection to {websocket_uri} failed: {exc}. Retrying in 2s."
                )
                self._ws_stop_event.wait(2.0)

    def destroy_node(self):
        self._ws_stop_event.set()
        if self._ws_thread.is_alive():
            self._ws_thread.join(timeout=3.0)
        return super().destroy_node()

    def publish_landmarks(self, keypoints_raw, point_names):
        landmarks_data = []
        current_name_aliases = {
            "LEFT_WRIST": "left_hand_wrist",
            "RIGHT_WRIST": "right_hand_wrist",
        }

        for mediapipe_landmark_name in MEDIAPIPE_ESSENTIAL_POSE_LANDMARKS:
            freemocap_keypoint_name = next(
                (
                    keypoint_name
                    for keypoint_name in point_names or []
                    if keypoint_name.upper() == mediapipe_landmark_name
                ),
                None,
            )
            if freemocap_keypoint_name is None:
                freemocap_keypoint_name = current_name_aliases.get(
                    mediapipe_landmark_name
                )
            if freemocap_keypoint_name is None:
                freemocap_keypoint_name = next(
                    (
                        keypoint_name
                        for keypoint_name, mapped_name in KEYPOINT_NAME_TO_MIDEAPIPE_KEYPOINT_INDEX.items()
                        if mapped_name == mediapipe_landmark_name
                        and keypoint_name in keypoints_raw
                    ),
                    None,
                )
            if freemocap_keypoint_name is None:
                self.get_logger().warn(
                    f"No FreeMoCap keypoint found for MediaPipe landmark {mediapipe_landmark_name}"
                )
            else:
                freemocap_keypoint_data = keypoints_raw.get(freemocap_keypoint_name)
                if freemocap_keypoint_data is None:
                    self.get_logger().warn(
                        f"FreeMoCap keypoint {freemocap_keypoint_name} not found in keypoints_raw",
                        throttle_duration_sec=2.0,
                    )
                else:
                    landmarks_data.append(
                        {
                            "mediapipe_landmark": mediapipe_landmark_name,
                            "freemocap_keypoint": freemocap_keypoint_name,
                            "data": freemocap_keypoint_data,
                        }
                    )
                    self.get_logger().debug(
                        f"MediaPipe landmark {mediapipe_landmark_name} mapped to FreeMoCap keypoint {freemocap_keypoint_name} with data: {freemocap_keypoint_data}"
                    )
        if len(landmarks_data) == len(MEDIAPIPE_ESSENTIAL_POSE_LANDMARKS):
            self.get_logger().debug(
                f"Successfully mapped all {len(landmarks_data)} essential MediaPipe landmarks to FreeMoCap keypoints. Publishing data.",
                throttle_duration_sec=1.0,
            )

            # Extract left hip coordinates
            left_hip_data = next(
                (
                    landmark["data"]
                    for landmark in landmarks_data
                    if landmark["mediapipe_landmark"] == "LEFT_HIP"
                ),
                None,
            )
            right_hip_data = next(
                landmark["data"]
                for landmark in landmarks_data
                if landmark["mediapipe_landmark"] == "RIGHT_HIP"
            )
            human_centre = {
                "x": (left_hip_data.get("x", 0.0) + right_hip_data.get("x", 0.0)) / 2,
                "y": (left_hip_data.get("y", 0.0) + right_hip_data.get("y", 0.0)) / 2,
                "z": (left_hip_data.get("z", 0.0) + right_hip_data.get("z", 0.0)) / 2,
            }

            pose_array = PoseArray()
            pose_array.header.frame_id = "freemocap_frame"
            pose_array.header.stamp = self.get_clock().now().to_msg()
            marker_array = MarkerArray()
            pose_array.poses.clear()
            for _ in MEDIAPIPE_POSE_LANDMARKS:
                pose_array.poses.append(Pose())

            for landmark in landmarks_data:
                keypoint_data = landmark["data"]
                pose_msg = Pose()
                pose_msg.position.x = (
                    keypoint_data.get("x", 0.0) - human_centre["x"]
                ) / 1000.0
                pose_msg.position.y = (
                    keypoint_data.get("y", 0.0) - human_centre["y"]
                ) / 1000.0
                pose_msg.position.z = (
                    keypoint_data.get("z", 0.0) - human_centre["z"]
                ) / 1000.0
                pose_msg.orientation.x = 0.0
                pose_msg.orientation.y = 0.0
                pose_msg.orientation.z = 0.0
                pose_msg.orientation.w = 1.0

                media_id = MEDIAPIPE_POSE_LANDMARKS.index(
                    landmark["mediapipe_landmark"]
                )
                pose_array.poses[media_id] = pose_msg

                marker = Marker()
                marker.header = Header()
                marker.header.frame_id = "freemocap_frame"
                marker.header.stamp = self.get_clock().now().to_msg()
                marker.ns = "freemocap_landmarks"
                marker.id = media_id
                marker.type = Marker.SPHERE
                marker.action = Marker.ADD
                marker.pose = pose_msg
                marker.scale.x = 0.05
                marker.scale.y = 0.05
                marker.scale.z = 0.05
                marker.color.a = 1.0
                marker.color.r = 0.0
                marker.color.g = 1.0
                marker.color.b = 0.0
                marker_array.markers.append(marker)

            self.landmark_publisher.publish(pose_array)
            self.landmark_visualization_publisher.publish(marker_array)
        else:
            self.get_logger().warn(
                f"Some MediaPipe landmarks were not mapped to FreeMoCap keypoints. Received data for {len(landmarks_data)}/{len(MEDIAPIPE_ESSENTIAL_POSE_LANDMARKS)} essential landmarks."
            )

        finger_poses = []
        for finger_keypoint_name in [
            "right_hand_thumb_tip",
            "right_hand_index_finger_tip",
        ]:
            finger_keypoint_data = keypoints_raw.get(finger_keypoint_name)
            if finger_keypoint_data is not None:
                finger_poses.append(
                    [
                        finger_keypoint_data.get("x", 0.0),
                        finger_keypoint_data.get("y", 0.0),
                        finger_keypoint_data.get("z", 0.0),
                    ]
                )
        if len(finger_poses) == 2:
            finger_distance = (
                (finger_poses[0][0] - finger_poses[1][0]) ** 2
                + (finger_poses[0][1] - finger_poses[1][1]) ** 2
                + (finger_poses[0][2] - finger_poses[1][2]) ** 2
            ) ** 0.5
            finger_distance = finger_distance / 1000.0
            self.get_logger().info(
                f"Calculated finger distance: {finger_distance:.4f} meters",
                throttle_duration_sec=1.0,
            )
            self.finger_distance_publisher.publish(Float64(data=finger_distance * 4))


def main(args=None):
    rclpy.init(args=args)
    node = FreeMoCapAdaptor()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()

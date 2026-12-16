"""Unit tests for the human_pose_policy_node ROS 2 Humble inference node."""

from __future__ import annotations

import io
import tempfile
import unittest
from pathlib import Path

import numpy as np
from builtin_interfaces.msg import Time
from PIL import Image as PILImage
from visualization_msgs.msg import Marker

from human_pose_policy_node.policy_inference_node import (
    CameraFrame,
    JointStateFIFO,
    _build_robot_tether_marker_array,
    _compute_eef_tether_points,
    _decode_and_resize_frame,
    _infer_is_compressed,
    _parse_float_vec3,
    _parse_string_list,
    _qualify_frame,
    _resolve_vae_decoder_path,
    _sample_tether_points_along_chain,
    _select_proprio_mode,
)


class TestPolicyInferenceHelpers(unittest.TestCase):
    def test_joint_state_fifo_bounded_and_closest_match(self) -> None:
        fifo = JointStateFIFO(maxlen=5)
        self.assertIsNone(fifo.find_closest(50_000_000))

        for i in range(10):
            vec = np.full(21, float(i), dtype=np.float32)
            fifo.push(timestamp_ns=(i + 1) * 10_000_000, proprio=vec)  # 10ms .. 100ms

        self.assertEqual(len(fifo), 5)
        res = fifo.find_closest(78_000_000)
        self.assertIsNotNone(res)
        assert res is not None
        entry, diff_ns, fifo_len = res
        self.assertEqual(fifo_len, 5)
        self.assertEqual(entry.timestamp_ns, 80_000_000)
        self.assertEqual(diff_ns, 2_000_000)
        self.assertEqual(float(entry.proprio[0]), 7.0)

    def test_decode_and_resize_compressed_and_raw(self) -> None:
        # 1. Compressed JPEG
        arr = np.zeros((480, 640, 3), dtype=np.uint8)
        arr[:, :, 0] = 200
        buf = io.BytesIO()
        PILImage.fromarray(arr, mode="RGB").save(buf, format="JPEG", quality=95)
        cframe = CameraFrame(
            timestamp_ns=123,
            is_compressed=True,
            seq=1,
            compressed_bytes=buf.getvalue(),
        )
        t_comp = _decode_and_resize_frame(cframe, 224)
        self.assertEqual(tuple(t_comp.shape), (3, 224, 224))
        self.assertTrue(t_comp.dtype.is_floating_point)
        self.assertGreater(float(t_comp[0].mean()), 0.7)
        self.assertLess(float(t_comp[0].mean()), 0.85)

        # 2. Raw bgr8 with channel swap
        bgr = np.zeros((120, 160, 3), dtype=np.uint8)
        bgr[:, :, 2] = 255  # red channel in BGR
        rframe = CameraFrame(
            timestamp_ns=456,
            is_compressed=False,
            seq=1,
            raw_bytes=bgr.tobytes(),
            height=120,
            width=160,
            encoding="bgr8",
            step=160 * 3,
        )
        t_raw = _decode_and_resize_frame(rframe, 224)
        self.assertEqual(tuple(t_raw.shape), (3, 224, 224))
        self.assertGreater(float(t_raw[0].mean()), 0.99)
        self.assertLess(float(t_raw[2].mean()), 0.01)

    def test_infer_is_compressed_and_proprio_mode(self) -> None:
        self.assertTrue(_infer_is_compressed("/cam/image_raw/compressed", "auto"))
        self.assertFalse(_infer_is_compressed("/cam/image_raw", "auto"))
        self.assertTrue(_infer_is_compressed("/cam/image_raw", "compressed"))
        self.assertFalse(_infer_is_compressed("/cam/image_raw/compressed", "raw"))

        self.assertEqual(_select_proprio_mode(7, "auto"), "pos")
        self.assertEqual(_select_proprio_mode(14, "auto"), "pos_vel")
        self.assertEqual(_select_proprio_mode(21, "auto"), "pos_vel_eff")
        with self.assertRaises(ValueError):
            _select_proprio_mode(14, "pos")

    def test_resolve_vae_decoder_path_from_checkpoint_tree(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            policy_ckpt = (
                tmp_path
                / "checkpoints"
                / "diffusion_policy"
                / "run_a"
                / "best_ema.pt"
            )
            policy_ckpt.parent.mkdir(parents=True)
            policy_ckpt.write_bytes(b"")

            vae_decoder = tmp_path / "checkpoints" / "vae_z8" / "best" / "decoder.pt"
            vae_decoder.parent.mkdir(parents=True)
            vae_decoder.write_bytes(b"")

            found_rel = _resolve_vae_decoder_path(
                None, "checkpoints/vae_z8/best", policy_ckpt
            )
            self.assertEqual(found_rel, vae_decoder)

            found_abs = _resolve_vae_decoder_path(
                None, "/some/other/host/checkpoints/vae_z8/best", policy_ckpt
            )
            self.assertEqual(found_abs, vae_decoder)

            found_explicit = _resolve_vae_decoder_path(
                str(vae_decoder), None, policy_ckpt
            )
            self.assertEqual(found_explicit, vae_decoder)

    def test_robot_tether_sampling_and_marker_array(self) -> None:
        # 2-segment straight chain along +Z of length 1.0 m (0 -> 0.4 -> 1.0)
        chain = [
            np.array([0.0, 0.0, 0.0]),
            np.array([0.0, 0.0, 0.4]),
            np.array([0.0, 0.0, 1.0]),
        ]
        pts, seg_indices = _sample_tether_points_along_chain(chain, n_points=10)
        self.assertEqual(len(pts), 10)
        self.assertEqual(len(seg_indices), 10)
        # Uniformly spaced at z = 0.1, 0.2, ..., 1.0
        for i, p in enumerate(pts):
            np.testing.assert_allclose(p, [0.0, 0.0, 0.1 * (i + 1)], atol=1e-9)
        self.assertEqual(seg_indices[:4], [0, 0, 0, 0])
        self.assertEqual(seg_indices[4:], [1, 1, 1, 1, 1, 1])

        # EEF tether points matching phantom_ops_franka.launch.py / recorded MCAP
        eef_pts = _compute_eef_tether_points(
            eef_offset_vector=[0.0, 0.0, 0.1],
            eef_frame_y_vector=[-1.0, 0.0, 0.0],
            lever_distance=0.3,
        )
        self.assertEqual(len(eef_pts), 2)
        np.testing.assert_allclose(eef_pts[0], [-0.3, 0.0, 0.1], atol=1e-9)
        np.testing.assert_allclose(eef_pts[1], [0.3, 0.0, 0.1], atol=1e-9)

        # MarkerArray format matching phantom_ops_retarget_node
        link_names = ["fr3_link0", "fr3_link1", "fr3_link2"]
        seg_names = [link_names[idx] for idx in seg_indices] + [
            "robotiq_140_robotiq_arg2f_base_link"
        ] * 2
        all_pts = pts + eef_pts
        ma = _build_robot_tether_marker_array(
            Time(sec=1, nanosec=234),
            all_pts,
            seg_names,
            robot_namespace="robot2",
            side="right",
        )
        self.assertEqual(len(ma.markers), 12)
        m0 = ma.markers[0]
        self.assertEqual(m0.id, 0)
        self.assertEqual(m0.ns, "robot2_right_arm_tether_points")
        self.assertEqual(m0.header.frame_id, "robot2/fr3_link0")
        self.assertEqual(m0.type, Marker.CUBE)
        self.assertAlmostEqual(m0.scale.x, 0.04)
        self.assertAlmostEqual(m0.color.r, 0.0)
        self.assertAlmostEqual(m0.color.g, 0.5)
        self.assertAlmostEqual(m0.color.b, 1.0)
        self.assertAlmostEqual(m0.color.a, 1.0)

        m10 = ma.markers[10]
        self.assertEqual(m10.header.frame_id, "robot2/robotiq_140_robotiq_arg2f_base_link")
        self.assertAlmostEqual(m10.pose.position.x, -0.3)
        self.assertAlmostEqual(m10.pose.position.z, 0.1)

        m11 = ma.markers[11]
        self.assertEqual(m11.header.frame_id, "robot2/robotiq_140_robotiq_arg2f_base_link")
        self.assertAlmostEqual(m11.pose.position.x, 0.3)
        self.assertAlmostEqual(m11.pose.position.z, 0.1)

        # Helper parsers & single-body empty namespace handling
        self.assertEqual(_qualify_frame("robot2", "fr3_link0"), "robot2/fr3_link0")
        self.assertEqual(_qualify_frame("", "body_link"), "body_link")
        self.assertEqual(_parse_float_vec3("0.0, 0.0, 0.1"), [0.0, 0.0, 0.1])
        self.assertEqual(_parse_float_vec3("-1.0 0.0 0.0"), [-1.0, 0.0, 0.0])
        self.assertEqual(_parse_string_list("fr3_link0 fr3_link1"), ["fr3_link0", "fr3_link1"])


if __name__ == "__main__":
    unittest.main()

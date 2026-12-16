"""Unit tests for the human_pose_policy_node ROS 2 Humble inference node."""

from __future__ import annotations

import io
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image as PILImage

from human_pose_policy_node.policy_inference_node import (
    CameraFrame,
    JointStateFIFO,
    _decode_and_resize_frame,
    _infer_is_compressed,
    _resolve_vae_decoder_path,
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


if __name__ == "__main__":
    unittest.main()

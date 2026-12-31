"""Unit tests for potential_field_policy_node safety layer, ROS helpers, and pipeline."""

from __future__ import annotations

import io
import threading
import unittest
from unittest.mock import MagicMock

import numpy as np
import torch
from builtin_interfaces.msg import Time
from PIL import Image as PILImage
from sensor_msgs.msg import JointState
from std_srvs.srv import SetBool, Trigger
from visualization_msgs.msg import Marker

from potential_field_policy_node.fr3_kinematics import (
    forward_tether_points_and_jacobians,
    vmc_torques,
)
from potential_field_policy_node.policy_node import (
    CANONICAL_JOINT_NAMES,
    CameraFrame,
    PotentialFieldPolicyNode,
    ScalarSample,
    TimestampedFIFO,
    _build_gripper_command_msg,
    _build_tether_force_markers,
    _build_tether_forces_msg,
    _build_torque_command_msg,
    _decode_and_resize_frame,
    _extract_canonical_joint_state,
    _infer_is_compressed,
)
from potential_field_policy_node.potential_field_policy import (
    PotentialFieldPolicy,
    PotentialFieldPolicyConfig,
)
from potential_field_policy_node.safety import (
    SceneContextSlot,
    SceneContextSnapshot,
    TorqueSafetyFilter,
    check_watchdog,
    clamp_tether_forces,
)


class TestSafetyAndHelpers(unittest.TestCase):
    def test_clamp_tether_forces_preserves_direction_and_scales_eef(self) -> None:
        forces = torch.zeros(1, 12, 3)
        forces[0, 2] = torch.tensor([3.0, 4.0, 0.0])  # norm 5.0 -> cap 2.0
        forces[0, 5] = torch.tensor([0.5, 0.0, 0.0])  # norm 0.5 -> unchanged
        forces[0, 10] = torch.tensor([0.0, 6.0, 8.0])  # norm 10.0 -> cap 3.6
        forces[0, 11] = torch.tensor([float("nan"), 1.0, 0.0])  # non-finite -> zeroed

        clamped = clamp_tether_forces(forces, max_force=2.0, eef_force_scale=1.8)
        self.assertAlmostEqual(float(torch.linalg.norm(clamped[0, 2])), 2.0, places=5)
        self.assertTrue(
            torch.allclose(clamped[0, 2], torch.tensor([1.2, 1.6, 0.0]), atol=1e-5)
        )
        self.assertTrue(
            torch.allclose(clamped[0, 5], torch.tensor([0.5, 0.0, 0.0]), atol=1e-5)
        )
        self.assertAlmostEqual(float(torch.linalg.norm(clamped[0, 10])), 3.6, places=5)
        self.assertTrue(
            torch.allclose(clamped[0, 10], torch.tensor([0.0, 2.16, 2.88]), atol=1e-5)
        )
        self.assertTrue(torch.allclose(clamped[0, 11], torch.zeros(3), atol=1e-6))

    def test_torque_safety_filter_clamp_rate_and_nan_reset(self) -> None:
        filt = TorqueSafetyFilter(
            num_joints=7, max_joint_torque_nm=20.0, max_torque_rate_nm_per_s=100.0
        )
        # First step ramps from 0 by at most 100 * 0.005 = 0.5 Nm
        t0 = filt.filter(np.full(7, 50.0), now_s=1.000)
        self.assertTrue(np.allclose(t0, 0.5, atol=1e-6))

        # After 10 ms, max delta is 1.0 Nm -> 1.5 Nm
        t1 = filt.filter(np.full(7, 50.0), now_s=1.010)
        self.assertTrue(np.allclose(t1, 1.5, atol=1e-6))

        # Large dt caps at max_joint_torque_nm = 20.0 Nm
        t2 = filt.filter(np.full(7, 50.0), now_s=2.000)
        self.assertTrue(np.allclose(t2, 20.0, atol=1e-6))

        # NaN resets immediately to zero
        t_nan = filt.filter(np.array([np.nan, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0]), now_s=2.010)
        self.assertTrue(np.allclose(t_nan, 0.0))

    def test_watchdog_thresholds(self) -> None:
        now = 1_000_000_000  # 1.0 s
        ok = check_watchdog(
            now,
            joint_recv_ns=now - 10_000_000,
            has_context=True,
            cam0_recv_ns=now - 40_000_000,
            cam1_recv_ns=now - 45_000_000,
        )
        self.assertTrue(ok.ok)

        stale_j = check_watchdog(
            now,
            joint_recv_ns=now - 55_000_000,
            has_context=True,
            cam0_recv_ns=now - 40_000_000,
            cam1_recv_ns=now - 40_000_000,
        )
        self.assertFalse(stale_j.ok)
        self.assertIn("stale_joint_state", stale_j.reason)

        stale_c0 = check_watchdog(
            now,
            joint_recv_ns=now - 10_000_000,
            has_context=True,
            cam0_recv_ns=now - 260_000_000,
            cam1_recv_ns=now - 40_000_000,
        )
        self.assertFalse(stale_c0.ok)
        self.assertIn("stale_cam0", stale_c0.reason)

        no_ctx = check_watchdog(
            now,
            joint_recv_ns=now - 10_000_000,
            has_context=False,
            cam0_recv_ns=now - 40_000_000,
            cam1_recv_ns=now - 40_000_000,
        )
        self.assertFalse(no_ctx.ok)
        self.assertEqual(no_ctx.reason, "no_scene_context")

        # Slow-but-valid context (300 ms old < 500 ms) with live cameras (40 ms old) passes
        slow_ctx_ok = check_watchdog(
            now,
            joint_recv_ns=now - 10_000_000,
            has_context=True,
            cam0_recv_ns=now - 40_000_000,
            cam1_recv_ns=now - 45_000_000,
            context_recv_ns=now - 300_000_000,
            max_cam_age_ms=250.0,
            max_context_age_ms=500.0,
        )
        self.assertTrue(slow_ctx_ok.ok)
        self.assertAlmostEqual(slow_ctx_ok.context_age_ms, 300.0, places=3)

        # Hung vision thread (> 500 ms) still trips watchdog even when cameras are alive
        stale_ctx = check_watchdog(
            now,
            joint_recv_ns=now - 10_000_000,
            has_context=True,
            cam0_recv_ns=now - 40_000_000,
            cam1_recv_ns=now - 40_000_000,
            context_recv_ns=now - 550_000_000,
            max_cam_age_ms=250.0,
            max_context_age_ms=500.0,
        )
        self.assertFalse(stale_ctx.ok)
        self.assertIn("stale_context", stale_ctx.reason)

    def test_scene_context_slot_and_fifo_lag(self) -> None:
        slot = SceneContextSlot()
        self.assertIsNone(slot.get())
        ctx = torch.randn(1, 512)
        slot.set(
            SceneContextSnapshot(
                context=ctx,
                cam0_recv_ns=100,
                cam1_recv_ns=101,
                cam0_stamp_ns=200,
                cam1_stamp_ns=201,
                seq=7,
            )
        )
        snap = slot.get()
        self.assertIsNotNone(snap)
        assert snap is not None
        self.assertEqual(snap.seq, 7)
        self.assertTrue(torch.allclose(snap.context, ctx))

        fifo = TimestampedFIFO(maxlen=5)
        for i in range(5):
            fifo.push(ScalarSample(stamp_ns=(i + 1) * 50_000_000, recv_monotonic_ns=0, value=float(i)))
        # Query at 250 ms with 200 ms lag -> 50 ms -> value 0.0
        s = fifo.find_closest(250_000_000, lag_ns=200_000_000)
        self.assertIsNotNone(s)
        self.assertAlmostEqual(s.value, 0.0)

    def test_joint_reordering_and_message_builders(self) -> None:
        msg = JointState()
        rev_names = list(reversed(CANONICAL_JOINT_NAMES))
        msg.name = rev_names
        msg.position = [float(i) for i in range(7)]
        msg.velocity = [float(i) * 0.1 for i in range(7)]
        parsed = _extract_canonical_joint_state(msg, CANONICAL_JOINT_NAMES)
        self.assertIsNotNone(parsed)
        assert parsed is not None
        q, dq = parsed
        self.assertTrue(np.allclose(q, [6, 5, 4, 3, 2, 1, 0]))
        self.assertTrue(np.allclose(dq, [0.6, 0.5, 0.4, 0.3, 0.2, 0.1, 0.0]))

        f_xyz = np.ones((12, 3), dtype=np.float64)
        f_msg = _build_tether_forces_msg(f_xyz)
        self.assertEqual(len(f_msg.data), 36)

        t_msg = _build_torque_command_msg(np.arange(7, dtype=np.float64))
        self.assertEqual(list(t_msg.data), [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0])

        g_msg = _build_gripper_command_msg(0.08)
        self.assertAlmostEqual(g_msg.data, 0.08)

        stamp = Time(sec=1, nanosec=0)
        ma = _build_tether_force_markers(
            stamp, np.zeros((12, 3)), f_xyz, frame_id="robot2/base"
        )
        self.assertEqual(len(ma.markers), 12)
        self.assertEqual(ma.markers[0].type, Marker.ARROW)
        self.assertEqual(ma.markers[0].header.frame_id, "robot2/base")

    def test_decode_frame_and_transport_inference(self) -> None:
        self.assertTrue(_infer_is_compressed("/cam/image_raw/compressed", "auto"))
        self.assertFalse(_infer_is_compressed("/cam/image_raw", "auto"))
        arr = np.full((64, 64, 3), 128, dtype=np.uint8)
        buf = io.BytesIO()
        PILImage.fromarray(arr, mode="RGB").save(buf, format="JPEG", quality=95)
        frame = CameraFrame(
            stamp_ns=1,
            recv_monotonic_ns=1,
            is_compressed=True,
            seq=1,
            compressed_bytes=buf.getvalue(),
        )
        t = _decode_and_resize_frame(frame, 224)
        self.assertEqual(tuple(t.shape), (3, 224, 224))
        self.assertTrue(0.45 < float(t.mean()) < 0.55)

    def test_teleop_gate_and_toggle_callbacks(self) -> None:
        node = PotentialFieldPolicyNode.__new__(PotentialFieldPolicyNode)
        node._teleop_gate_lock = threading.Lock()
        node.teleop_gate = False
        node.torque_filter = TorqueSafetyFilter()
        node._torque_pub = MagicMock()
        node.get_logger = MagicMock()

        resp_open = node.teleop_gate_callback(
            SetBool.Request(data=True), SetBool.Response()
        )
        self.assertTrue(resp_open.success)
        self.assertTrue(node.teleop_gate)
        node._torque_pub.publish.assert_not_called()

        resp_close = node.teleop_gate_callback(
            SetBool.Request(data=False), SetBool.Response()
        )
        self.assertTrue(resp_close.success)
        self.assertFalse(node.teleop_gate)
        node._torque_pub.publish.assert_called_once()
        zero_msg = node._torque_pub.publish.call_args[0][0]
        self.assertEqual(list(zero_msg.data), [0.0] * 7)

        resp_tog = node.teleop_toggle_callback(Trigger.Request(), Trigger.Response())
        self.assertTrue(resp_tog.success)
        self.assertTrue(node.teleop_gate)

    def test_synthetic_fast_pipeline_end_to_end(self) -> None:
        cfg = PotentialFieldPolicyConfig(field_type="potential", predict_gripper=True)
        policy = PotentialFieldPolicy(cfg, load_pretrained_backbone=False).eval()
        q = torch.tensor([[0.0, 0.5, 0.2, -1.6, -0.5, 2.2, 0.8]])
        dq = torch.zeros_like(q)
        ctx = torch.randn(1, cfg.obs_cond_dim)
        p_r, jac = forward_tether_points_and_jacobians(q)
        out = policy.predict_forces(p_r, ctx, create_graph=False)
        f_clamped = clamp_tether_forces(out["forces"], max_force=2.0, eef_force_scale=1.8)
        tau = vmc_torques(q, dq, f_clamped, damping=13.0, include_joint_limits=True, J=jac)
        filt = TorqueSafetyFilter()
        tau_safe = filt.filter(tau[0].detach().numpy(), now_s=0.0)
        self.assertEqual(tau_safe.shape, (7,))
        self.assertTrue(np.all(np.isfinite(tau_safe)))


if __name__ == "__main__":
    unittest.main()

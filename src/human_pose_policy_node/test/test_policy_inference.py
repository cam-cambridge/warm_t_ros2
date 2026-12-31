"""Unit tests for the human_pose_policy_node ROS 2 Humble inference node."""

from __future__ import annotations

import io
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import torch
from builtin_interfaces.msg import Time
from PIL import Image as PILImage
from std_msgs.msg import Float64, Float64MultiArray
from std_srvs.srv import Trigger
from visualization_msgs.msg import Marker

from human_pose_policy_node.diffusion_policy import DiffusionPolicyConfig
from human_pose_policy_node.policy_inference_node import (
    CameraFrame,
    CameraFrameFIFO,
    GripperStateFIFO,
    HumanPosePolicyNode,
    JointStateFIFO,
    TrajectoryStepQueue,
    _build_arm_tether_points_msg,
    _build_arm_tether_vis_marker_array,
    _build_gripper_command_msg,
    _build_robot_tether_marker_array,
    _compute_eef_tether_points,
    _decode_and_resize_frame,
    _DecodedFrameCache,
    _extract_traj_eef_positions,
    _infer_is_compressed,
    _parse_float_vec3,
    _parse_string_list,
    _qualify_frame,
    _resolve_vae_decoder_path,
    _sample_synchronized_window,
    _sample_tether_points_along_chain,
    _select_proprio_mode,
    parse_cli_args,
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
        self.assertEqual(
            _select_proprio_mode(8, "auto", include_gripper_proprio=True), "pos"
        )
        self.assertEqual(
            _select_proprio_mode(15, "auto", include_gripper_proprio=True), "pos_vel"
        )
        self.assertEqual(
            _select_proprio_mode(22, "auto", include_gripper_proprio=True),
            "pos_vel_eff",
        )
        self.assertEqual(
            _select_proprio_mode(22, "pos_vel_eff", include_gripper_proprio=True),
            "pos_vel_eff",
        )
        with self.assertRaises(ValueError):
            _select_proprio_mode(14, "pos")
        with self.assertRaises(ValueError):
            _select_proprio_mode(22, "pos_vel", include_gripper_proprio=True)

    def test_resolve_vae_decoder_path_from_checkpoint_tree(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            policy_ckpt = (
                tmp_path / "checkpoints" / "diffusion_policy" / "run_a" / "best_ema.pt"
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
        self.assertEqual(
            m10.header.frame_id, "robot2/robotiq_140_robotiq_arg2f_base_link"
        )
        self.assertAlmostEqual(m10.pose.position.x, -0.3)
        self.assertAlmostEqual(m10.pose.position.z, 0.1)

        m11 = ma.markers[11]
        self.assertEqual(
            m11.header.frame_id, "robot2/robotiq_140_robotiq_arg2f_base_link"
        )
        self.assertAlmostEqual(m11.pose.position.x, 0.3)
        self.assertAlmostEqual(m11.pose.position.z, 0.1)

        # Helper parsers & single-body empty namespace handling
        self.assertEqual(_qualify_frame("robot2", "fr3_link0"), "robot2/fr3_link0")
        self.assertEqual(_qualify_frame("", "body_link"), "body_link")
        self.assertEqual(_parse_float_vec3("0.0, 0.0, 0.1"), [0.0, 0.0, 0.1])
        self.assertEqual(_parse_float_vec3("-1.0 0.0 0.0"), [-1.0, 0.0, 0.0])
        self.assertEqual(
            _parse_string_list("fr3_link0 fr3_link1"), ["fr3_link0", "fr3_link1"]
        )

    def test_trajectory_step_queue_and_arm_tether_msg(self) -> None:
        # Full-trajectory playback (action_horizon=0) steps one element at a time
        queue = TrajectoryStepQueue(action_horizon=0)
        self.assertIsNone(queue.pop_next_step())

        traj1 = np.arange(3 * 12 * 3, dtype=np.float32).reshape(3, 12, 3)
        traj2 = (1000.0 + np.arange(3 * 12 * 3, dtype=np.float32)).reshape(3, 12, 3)
        queue.update_trajectory(traj1)

        step0 = queue.pop_next_step()
        self.assertIsNotNone(step0)
        assert step0 is not None
        np.testing.assert_allclose(step0, traj1[0])

        # Updating while active should not interrupt current chunk until finished
        queue.update_trajectory(traj2)
        step1 = queue.pop_next_step()
        step2 = queue.pop_next_step()
        assert step1 is not None and step2 is not None
        np.testing.assert_allclose(step1, traj1[1])
        np.testing.assert_allclose(step2, traj1[2])

        # Next pop switches cleanly to the newest trajectory (traj2)
        step3 = queue.pop_next_step()
        assert step3 is not None
        np.testing.assert_allclose(step3, traj2[0])
        _ = queue.pop_next_step()
        _ = queue.pop_next_step()

        # Once exhausted with no new trajectory, returns None instead of replaying stale data
        self.assertIsNone(queue.pop_next_step())

        # Receding horizon (action_horizon=2) switches after 2 steps
        rh_queue = TrajectoryStepQueue(action_horizon=2)
        rh_queue.update_trajectory(traj1)
        np.testing.assert_allclose(rh_queue.pop_next_step(), traj1[0])
        rh_queue.update_trajectory(traj2)
        np.testing.assert_allclose(rh_queue.pop_next_step(), traj1[1])
        np.testing.assert_allclose(rh_queue.pop_next_step(), traj2[0])

        # Message structure matches phantom_ops_retarget_node (Float64MultiArray, default layout, flat xyz)
        msg_full = _build_arm_tether_points_msg(step0, eef_only_mode=False)
        self.assertIsInstance(msg_full, Float64MultiArray)
        self.assertEqual(len(msg_full.layout.dim), 0)
        self.assertEqual(len(msg_full.data), 36)
        np.testing.assert_allclose(np.asarray(msg_full.data), traj1[0].reshape(-1))

        msg_eef = _build_arm_tether_points_msg(step0, eef_only_mode=True)
        self.assertEqual(len(msg_eef.data), 9)
        np.testing.assert_allclose(np.asarray(msg_eef.data), traj1[0, -3:].reshape(-1))

        # Visualization MarkerArray matches phantom_ops_retarget_node (SPHERE markers)
        vis_full = _build_arm_tether_vis_marker_array(
            Time(sec=2, nanosec=500),
            step0,
            frame_id="robot2/world",
            side="right",
            eef_only_mode=False,
        )
        self.assertEqual(len(vis_full.markers), 12)
        vm0 = vis_full.markers[0]
        self.assertEqual(vm0.id, 0)
        self.assertEqual(vm0.ns, "right_arm_tether_points")
        self.assertEqual(vm0.header.frame_id, "robot2/world")
        self.assertEqual(vm0.type, Marker.SPHERE)
        self.assertEqual(vm0.action, Marker.ADD)
        self.assertAlmostEqual(vm0.scale.x, 0.04)
        self.assertAlmostEqual(vm0.color.r, 0.0)
        self.assertAlmostEqual(vm0.color.g, 0.5)
        self.assertAlmostEqual(vm0.color.b, 1.0)
        self.assertAlmostEqual(vm0.color.a, 1.0)
        np.testing.assert_allclose(
            [vm0.pose.position.x, vm0.pose.position.y, vm0.pose.position.z],
            traj1[0, 0],
        )

        vis_left_eef = _build_arm_tether_vis_marker_array(
            Time(sec=2, nanosec=500),
            step0,
            frame_id="robot1/world",
            side="left",
            eef_only_mode=True,
        )
        self.assertEqual(len(vis_left_eef.markers), 3)
        self.assertEqual(vis_left_eef.markers[0].ns, "left_arm_tether_points")
        self.assertAlmostEqual(vis_left_eef.markers[0].color.r, 1.0)
        self.assertAlmostEqual(vis_left_eef.markers[0].color.g, 0.5)
        self.assertAlmostEqual(vis_left_eef.markers[0].color.b, 0.0)
        np.testing.assert_allclose(
            [
                vis_left_eef.markers[0].pose.position.x,
                vis_left_eef.markers[0].pose.position.y,
                vis_left_eef.markers[0].pose.position.z,
            ],
            traj1[0, -3],
        )

    def test_teleop_toggle_gates_arm_tether_points_only(self) -> None:
        node = object.__new__(HumanPosePolicyNode)
        node._teleop_gate_lock = threading.Lock()
        node.teleop_gate = False
        node.publish_arm_tether_points = True
        node.publish_arm_tether_vis = True
        node.eef_only_mode = False
        node.arm_tether_vis_frame = "robot2/world"
        node.robot_side = "right"
        node._arm_tether_queue = TrajectoryStepQueue(action_horizon=0)
        node._arm_tether_pub = MagicMock()
        node._arm_tether_vis_pub = MagicMock()
        node.get_logger = MagicMock()
        clock_mock = MagicMock()
        clock_mock.now.return_value.to_msg.return_value = Time(sec=1, nanosec=0)
        node.get_clock = MagicMock(return_value=clock_mock)

        traj = np.arange(3 * 12 * 3, dtype=np.float64).reshape(3, 12, 3)
        node._arm_tether_queue.update_trajectory(traj)

        # Gate starts closed: tether points not published, visualization still publishes
        node._publish_next_arm_tether_step()
        node._arm_tether_pub.publish.assert_not_called()
        self.assertEqual(node._arm_tether_vis_pub.publish.call_count, 1)

        # Toggle ON -> opened
        resp_open = node.teleop_gate_callback(Trigger.Request(), Trigger.Response())
        self.assertTrue(resp_open.success)
        self.assertEqual(resp_open.message, "Teleop gate opened")
        self.assertTrue(node.teleop_gate)

        node._publish_next_arm_tether_step()
        self.assertEqual(node._arm_tether_pub.publish.call_count, 1)
        self.assertEqual(node._arm_tether_vis_pub.publish.call_count, 2)

        # Toggle OFF -> closed
        resp_close = node.teleop_gate_callback(Trigger.Request(), Trigger.Response())
        self.assertTrue(resp_close.success)
        self.assertEqual(resp_close.message, "Teleop gate closed")
        self.assertFalse(node.teleop_gate)

        node._publish_next_arm_tether_step()
        self.assertEqual(node._arm_tether_pub.publish.call_count, 1)
        self.assertEqual(node._arm_tether_vis_pub.publish.call_count, 3)

    def test_gripper_fifo_queue_decoding_and_teleop_gate(self) -> None:
        # 1. GripperStateFIFO bounded eviction + closest-timestamp lookup
        gfifo = GripperStateFIFO(maxlen=4)
        self.assertIsNone(gfifo.find_closest(10_000_000))
        for i in range(6):
            gfifo.push(timestamp_ns=(i + 1) * 10_000_000, distance=0.02 * i)
        self.assertEqual(len(gfifo), 4)
        res = gfifo.find_closest(49_000_000)
        self.assertIsNotNone(res)
        assert res is not None
        g_entry, g_diff_ns, g_len = res
        self.assertEqual(g_len, 4)
        self.assertEqual(g_entry.timestamp_ns, 50_000_000)
        self.assertEqual(g_diff_ns, 1_000_000)
        self.assertAlmostEqual(g_entry.distance, 0.08, places=6)

        # 2. TrajectoryStepQueue synchronized pose + gripper stepping
        q = TrajectoryStepQueue(action_horizon=2)
        traj = np.arange(4 * 12 * 3, dtype=np.float64).reshape(4, 12, 3)
        grip = np.array([0.01, 0.05, 0.12, 0.18], dtype=np.float64)
        q.update_trajectory(traj, grip)
        s0 = q.pop_next_step_with_gripper()
        s1 = q.pop_next_step_with_gripper()
        self.assertIsNotNone(s0)
        self.assertIsNotNone(s1)
        assert s0 is not None and s1 is not None
        np.testing.assert_allclose(s0[0], traj[0])
        self.assertAlmostEqual(s0[1], 0.01)
        np.testing.assert_allclose(s1[0], traj[1])
        self.assertAlmostEqual(s1[1], 0.05)
        self.assertIsNone(q.pop_next_step_with_gripper())

        g_msg = _build_gripper_command_msg(0.123)
        self.assertIsInstance(g_msg, Float64)
        self.assertAlmostEqual(g_msg.data, 0.123)

        # 3. _run_model_forward splits pose latents [:8] -> VAE decoder and clamps gripper [8] to [0.0, 0.2]
        node = object.__new__(HumanPosePolicyNode)
        node.device = torch.device("cpu")
        node.amp_dtype = None
        node.fixed_seed = -1
        node.num_inference_steps = 4
        node.ddim_eta = 0.0
        node.predict_gripper = True
        node.num_points = 12
        node.point_dim = 3
        node.cfg = DiffusionPolicyConfig(
            obs_horizon=2,
            pred_horizon=40,
            proprio_dim=22,
            action_dim=9,
            target_space="latent",
            predict_gripper=True,
            include_gripper_proprio=True,
            gripper_clip_min=0.0,
            gripper_clip_max=0.2,
        )

        raw_actions = torch.zeros((1, 40, 9), dtype=torch.float32)
        raw_actions[0, :, :8] = 0.5
        raw_actions[0, 0, 8] = -0.15  # below 0.0 -> clamped to 0.0
        raw_actions[0, 1, 8] = 0.085  # inside [0.0, 0.2]
        raw_actions[0, 2, 8] = 0.42  # above 0.2 -> clamped to 0.2

        policy_mock = MagicMock()
        policy_mock.predict_action.return_value = raw_actions
        node.policy = policy_mock

        decoded_pose = torch.ones((40, 12, 3), dtype=torch.float32) * 0.25
        decoder_mock = MagicMock(return_value=decoded_pose)
        node.vae_decoder = decoder_mock

        imgs = torch.zeros((1, 2, 2, 3, 224, 224), dtype=torch.float32)
        prop = torch.zeros((1, 2, 22), dtype=torch.float32)
        traj_xyz, gripper_cmd = node._run_model_forward(imgs, prop)

        decoder_in = decoder_mock.call_args[0][0]
        self.assertEqual(tuple(decoder_in.shape), (40, 8))
        self.assertEqual(traj_xyz.shape, (40, 12, 3))
        self.assertIsNotNone(gripper_cmd)
        assert gripper_cmd is not None
        self.assertEqual(gripper_cmd.shape, (40,))
        self.assertAlmostEqual(float(gripper_cmd[0]), 0.0, places=6)
        self.assertAlmostEqual(float(gripper_cmd[1]), 0.085, places=6)
        self.assertAlmostEqual(float(gripper_cmd[2]), 0.2, places=6)

        # 4. Teleop toggle gates both arm tether points and gripper command
        node._teleop_gate_lock = threading.Lock()
        node.teleop_gate = False
        node.publish_arm_tether_points = True
        node.publish_arm_tether_vis = True
        node.publish_gripper_command = True
        node.eef_only_mode = False
        node.arm_tether_vis_frame = "robot2/world"
        node.robot_side = "right"
        node._arm_tether_queue = TrajectoryStepQueue(action_horizon=0)
        node._arm_tether_pub = MagicMock()
        node._arm_tether_vis_pub = MagicMock()
        node._gripper_cmd_pub = MagicMock()
        node.get_logger = MagicMock()
        clock_mock = MagicMock()
        clock_mock.now.return_value.to_msg.return_value = Time(sec=1, nanosec=0)
        node.get_clock = MagicMock(return_value=clock_mock)

        node._arm_tether_queue.update_trajectory(traj_xyz[:3], gripper_cmd[:3])

        # Closed gate: no tether points and no gripper command published
        node._publish_next_arm_tether_step()
        node._arm_tether_pub.publish.assert_not_called()
        node._gripper_cmd_pub.publish.assert_not_called()
        self.assertEqual(node._arm_tether_vis_pub.publish.call_count, 1)

        # Open gate: both tether points and gripper command publish synchronized step 1 (0.085m)
        node.teleop_gate_callback(Trigger.Request(), Trigger.Response())
        node._publish_next_arm_tether_step()
        self.assertEqual(node._arm_tether_pub.publish.call_count, 1)
        self.assertEqual(node._gripper_cmd_pub.publish.call_count, 1)
        published_g = node._gripper_cmd_pub.publish.call_args[0][0]
        self.assertIsInstance(published_g, Float64)
        self.assertAlmostEqual(published_g.data, 0.085, places=6)

    def test_compile_model_cli_flag_defaults_true(self) -> None:
        args_default = parse_cli_args([])
        self.assertFalse(args_default.no_compile_model)

        args_disabled = parse_cli_args(["--no-compile-model"])
        self.assertTrue(args_disabled.no_compile_model)

    def test_lookahead_mode_no_snapback_and_clamp(self) -> None:
        q = TrajectoryStepQueue(
            tracking_mode="lookahead",
            lookahead_steps=4,
            ema_alpha=1.0,
            chunk_control_hz=20.0,
        )
        self.assertIsNone(q.pop_next_step(now_sec=0.0))

        traj1 = np.arange(10 * 12 * 3, dtype=np.float64).reshape(10, 12, 3)
        traj2 = (1000.0 + np.arange(10 * 12 * 3, dtype=np.float64)).reshape(10, 12, 3)
        q.update_trajectory(traj1)

        # Starts immediately at k_star=0 + lookahead=4 -> index 4
        s0 = q.pop_next_step(now_sec=1.00)
        np.testing.assert_allclose(s0, traj1[4])
        self.assertEqual(q.get_tracking_status(), (0, 4, False))

        # Advances via elapsed wall time at 20 Hz (0.15s = 3 steps -> k_star=3, target=7)
        s1 = q.pop_next_step(now_sec=1.15)
        np.testing.assert_allclose(s1, traj1[7])
        self.assertEqual(q.get_tracking_status(), (3, 7, False))

        # Clamps target index to T - 1 = 9
        s2 = q.pop_next_step(now_sec=1.50)
        np.testing.assert_allclose(s2, traj1[9])
        self.assertEqual(q.get_tracking_status(), (9, 9, False))

        # New chunk is adopted immediately at new_traj[lookahead], never snapping back to 0
        q.update_trajectory(traj2)
        s3 = q.pop_next_step(now_sec=1.55)
        np.testing.assert_allclose(s3, traj2[4])
        self.assertEqual(q.get_tracking_status(), (0, 4, False))

    def test_ema_blending_and_slew_rate_cap(self) -> None:
        # 1. Pure EMA blending on pose and gripper
        q_ema = TrajectoryStepQueue(
            tracking_mode="lookahead",
            lookahead_steps=0,
            ema_alpha=0.25,
            chunk_control_hz=20.0,
        )
        p0 = np.zeros((2, 12, 3), dtype=np.float64)
        g0 = np.array([0.04, 0.04], dtype=np.float64)
        q_ema.update_trajectory(p0, g0)
        step0 = q_ema.pop_next_step_with_gripper(now_sec=0.0)
        assert step0 is not None
        # First step equals raw pose/gripper (no blending from zero)
        np.testing.assert_allclose(step0[0], 0.0)
        self.assertAlmostEqual(step0[1], 0.04, places=9)

        p1 = np.full((2, 12, 3), 1.0, dtype=np.float64)
        g1 = np.array([0.12, 0.12], dtype=np.float64)
        q_ema.update_trajectory(p1, g1)
        step1 = q_ema.pop_next_step_with_gripper(now_sec=0.05)
        assert step1 is not None
        np.testing.assert_allclose(step1[0], 0.25)
        self.assertAlmostEqual(step1[1], 0.06, places=9)

        # 2. Slew-rate velocity cap per point
        q_cap = TrajectoryStepQueue(
            tracking_mode="lookahead",
            lookahead_steps=0,
            ema_alpha=1.0,
            max_speed_mps=0.5,
            chunk_control_hz=20.0,
        )
        q_cap.update_trajectory(p0)
        np.testing.assert_allclose(q_cap.pop_next_step(now_sec=0.0), 0.0)

        p_jump = np.zeros((2, 12, 3), dtype=np.float64)
        p_jump[:, :, 0] = 1.0  # 1.0 m jump along X
        q_cap.update_trajectory(p_jump)
        # dt = 0.10 s, max_speed = 0.5 m/s -> max per-point displacement = 0.05 m
        step_cap = q_cap.pop_next_step(now_sec=0.10)
        assert step_cap is not None
        norms = np.linalg.norm(step_cap, axis=1)
        np.testing.assert_allclose(norms, 0.05, atol=1e-9)
        np.testing.assert_allclose(step_cap[:, 0], 0.05, atol=1e-9)

    def test_pure_pursuit_indexing_uturn_and_fallback(self) -> None:
        # 1. _extract_traj_eef_positions uses midpoint of last two lever points (and N==1)
        t_full = np.zeros((3, 12, 3), dtype=np.float64)
        t_full[:, -2, :] = [0.2, 0.0, 0.5]
        t_full[:, -1, :] = [0.4, 0.2, 0.5]
        np.testing.assert_allclose(
            _extract_traj_eef_positions(t_full),
            np.tile([0.3, 0.1, 0.5], (3, 1)),
        )
        t_single = np.array([[[0.7, -0.1, 0.2]]], dtype=np.float64)
        np.testing.assert_allclose(
            _extract_traj_eef_positions(t_single), [[0.7, -0.1, 0.2]]
        )

        # 2. Straight motion: tracks moving EEF and compensates latency on chunk update
        traj = np.zeros((20, 12, 3), dtype=np.float64)
        xs = np.linspace(0.0, 0.19, 20)
        traj[:, -2, 0] = xs - 0.1
        traj[:, -1, 0] = xs + 0.1  # midpoint equals xs[k]

        q = TrajectoryStepQueue(
            tracking_mode="pure_pursuit",
            lookahead_steps=5,
            ema_alpha=1.0,
            pursuit_search_window=12,
        )
        q.update_trajectory(traj)

        # Live EEF at x=0.06 -> k*=6, target=11
        s0 = q.pop_next_step(current_eef_pos=np.array([0.06, 0.0, 0.0]), now_sec=0.0)
        np.testing.assert_allclose(s0, traj[11])
        self.assertEqual(q.get_tracking_status(), (6, 11, True))

        # Monotone within chunk: EEF slightly behind x=0.06 stays at k*=6
        s1 = q.pop_next_step(current_eef_pos=np.array([0.02, 0.0, 0.0]), now_sec=0.05)
        np.testing.assert_allclose(s1, traj[11])
        self.assertEqual(q.get_tracking_status(), (6, 11, True))

        # Fast physical motion to x=0.12 -> k*=12, target=17
        s2 = q.pop_next_step(current_eef_pos=np.array([0.12, 0.0, 0.0]), now_sec=0.10)
        np.testing.assert_allclose(s2, traj[17])
        self.assertEqual(q.get_tracking_status(), (12, 17, True))

        # New chunk whose k=0 is stale behind live EEF at x=0.08 -> jumps to k*=8, target=13
        traj_new = traj.copy()
        traj_new[:, 0, 2] = 0.99
        q.update_trajectory(traj_new)
        s3 = q.pop_next_step(current_eef_pos=np.array([0.08, 0.0, 0.0]), now_sec=0.15)
        np.testing.assert_allclose(s3, traj_new[13])
        self.assertEqual(q.get_tracking_status(), (8, 13, True))

        # 3. U-turn / backtracking self-intersection guarded by pursuit_search_window
        uturn = np.zeros((40, 12, 3), dtype=np.float64)
        out_x = np.linspace(0.0, -0.15, 16)
        back_x = np.linspace(-0.14, 0.05, 24)
        ux = np.concatenate([out_x, back_x])
        uturn[:, -2, 0] = ux - 0.1
        uturn[:, -1, 0] = ux + 0.1
        q_uturn = TrajectoryStepQueue(
            tracking_mode="pure_pursuit",
            lookahead_steps=6,
            ema_alpha=1.0,
            pursuit_search_window=10,
        )
        q_uturn.update_trajectory(uturn)
        # EEF is near start x=0.0 (exact match at k=0 and near k=34 on return leg)
        _ = q_uturn.pop_next_step(
            current_eef_pos=np.array([0.0, 0.0, 0.0]), now_sec=0.0
        )
        k_star, target_idx, used_eef = q_uturn.get_tracking_status()
        self.assertTrue(used_eef)
        self.assertLessEqual(k_star, 2)
        self.assertEqual(target_idx, k_star + 6)

        # 4. Graceful fallback when current_eef_pos is None
        q_fb = TrajectoryStepQueue(
            tracking_mode="pure_pursuit",
            lookahead_steps=4,
            ema_alpha=1.0,
            chunk_control_hz=20.0,
        )
        q_fb.update_trajectory(traj)
        sf0 = q_fb.pop_next_step(current_eef_pos=None, now_sec=1.0)
        np.testing.assert_allclose(sf0, traj[4])
        self.assertEqual(q_fb.get_tracking_status(), (0, 4, False))
        sf1 = q_fb.pop_next_step(current_eef_pos=None, now_sec=1.10)
        np.testing.assert_allclose(sf1, traj[6])
        self.assertEqual(q_fb.get_tracking_status(), (2, 6, False))

    def test_node_pure_pursuit_integration_and_cli_defaults(self) -> None:
        args_default = parse_cli_args([])
        self.assertEqual(args_default.arm_tether_tracking_mode, "pure_pursuit")
        self.assertEqual(args_default.arm_tether_lookahead_steps, 8)
        self.assertAlmostEqual(args_default.arm_tether_ema_alpha, 0.35)
        self.assertEqual(args_default.arm_tether_pursuit_window, 16)
        self.assertAlmostEqual(args_default.arm_tether_max_speed_mps, 0.0)
        self.assertAlmostEqual(args_default.arm_tether_chunk_hz, 20.0)

        args_custom = parse_cli_args(
            [
                "--arm-tether-tracking-mode",
                "lookahead",
                "--arm-tether-lookahead-steps",
                "6",
                "--arm-tether-ema-alpha",
                "0.5",
                "--arm-tether-pursuit-window",
                "12",
                "--arm-tether-max-speed-mps",
                "0.4",
                "--arm-tether-chunk-hz",
                "15.0",
            ]
        )
        self.assertEqual(args_custom.arm_tether_tracking_mode, "lookahead")
        self.assertEqual(args_custom.arm_tether_lookahead_steps, 6)
        self.assertAlmostEqual(args_custom.arm_tether_ema_alpha, 0.5)
        self.assertEqual(args_custom.arm_tether_pursuit_window, 12)
        self.assertAlmostEqual(args_custom.arm_tether_max_speed_mps, 0.4)
        self.assertAlmostEqual(args_custom.arm_tether_chunk_hz, 15.0)

        node = object.__new__(HumanPosePolicyNode)
        node._teleop_gate_lock = threading.Lock()
        node.teleop_gate = True
        node.publish_arm_tether_points = True
        node.publish_arm_tether_vis = False
        node.publish_gripper_command = False
        node.eef_only_mode = False
        node.arm_tether_tracking_mode = "pure_pursuit"
        node._arm_tether_queue = TrajectoryStepQueue(
            tracking_mode="pure_pursuit",
            lookahead_steps=3,
            ema_alpha=0.5,
            pursuit_search_window=10,
        )
        node._arm_tether_pub = MagicMock()
        node._arm_tether_vis_pub = None
        node._get_current_eef_position = MagicMock(
            return_value=np.array([0.04, 0.0, 0.0], dtype=np.float64)
        )

        traj = np.zeros((10, 12, 3), dtype=np.float64)
        xs = np.linspace(0.0, 0.09, 10)
        traj[:, -2, 0] = xs - 0.1
        traj[:, -1, 0] = xs + 0.1
        node._arm_tether_queue.update_trajectory(traj)

        node._publish_next_arm_tether_step()
        node._get_current_eef_position.assert_called_once()
        self.assertEqual(node._arm_tether_pub.publish.call_count, 1)
        pub_msg = node._arm_tether_pub.publish.call_args[0][0]
        # EEF at x=0.04 -> k*=4, target=7
        np.testing.assert_allclose(np.asarray(pub_msg.data), traj[7].reshape(-1))
        self.assertEqual(node._arm_tether_queue.get_tracking_status(), (4, 7, True))

        # Second update blends with EMA alpha=0.5
        traj2 = traj.copy()
        traj2[:, -2, 0] += 0.1
        traj2[:, -1, 0] += 0.1
        node._get_current_eef_position.return_value = np.array(
            [0.10, 0.0, 0.0], dtype=np.float64
        )
        node._arm_tether_queue.update_trajectory(traj2)
        node._publish_next_arm_tether_step()
        pub_msg2 = node._arm_tether_pub.publish.call_args[0][0]
        expected = 0.5 * traj[7] + 0.5 * traj2[3]
        np.testing.assert_allclose(np.asarray(pub_msg2.data), expected.reshape(-1))

    def test_camera_frame_fifo_and_decoded_cache(self) -> None:
        # 1. CameraFrameFIFO empty, bounded eviction, latest(), find_closest()
        fifo = CameraFrameFIFO(maxlen=4)
        self.assertIsNone(fifo.latest())
        self.assertIsNone(fifo.find_closest(50_000_000))

        for i in range(6):
            fifo.push(
                CameraFrame(
                    timestamp_ns=(i + 1) * 10_000_000,
                    is_compressed=True,
                    seq=i + 1,
                    compressed_bytes=b"",
                )
            )
        self.assertEqual(len(fifo), 4)
        latest = fifo.latest()
        assert latest is not None
        self.assertEqual(latest.seq, 6)
        self.assertEqual(latest.timestamp_ns, 60_000_000)

        res = fifo.find_closest(38_000_000)
        assert res is not None
        frame, diff_ns, fifo_len = res
        self.assertEqual(fifo_len, 4)
        self.assertEqual(frame.seq, 4)
        self.assertEqual(frame.timestamp_ns, 40_000_000)
        self.assertEqual(diff_ns, 2_000_000)

        # 2. _DecodedFrameCache hits without re-decoding and evicts LRU
        cache = _DecodedFrameCache(maxlen=2)
        f1 = CameraFrame(timestamp_ns=1, is_compressed=True, seq=1)
        f2 = CameraFrame(timestamp_ns=2, is_compressed=True, seq=2)
        f3 = CameraFrame(timestamp_ns=3, is_compressed=True, seq=3)

        def _fake_decode(frame: CameraFrame, img_size: int) -> torch.Tensor:
            return torch.full((3, img_size, img_size), float(frame.seq))

        with patch(
            "human_pose_policy_node.policy_inference_node._decode_and_resize_frame",
            side_effect=_fake_decode,
        ) as mock_dec:
            t1a = cache.get_or_decode(0, f1, 4)
            t2 = cache.get_or_decode(0, f2, 4)
            # Hit on f1 refreshes LRU order so f2 becomes oldest
            t1b = cache.get_or_decode(0, f1, 4)
            self.assertEqual(mock_dec.call_count, 2)
            self.assertIs(t1a, t1b)
            self.assertAlmostEqual(float(t2[0, 0, 0]), 2.0)

            # Inserting f3 evicts f2, keeping f1 and f3
            _ = cache.get_or_decode(0, f3, 4)
            self.assertEqual(mock_dec.call_count, 3)
            _ = cache.get_or_decode(0, f1, 4)
            self.assertEqual(mock_dec.call_count, 3)
            _ = cache.get_or_decode(0, f2, 4)
            self.assertEqual(mock_dec.call_count, 4)

    def test_sample_synchronized_window_reference_indexing(self) -> None:
        cam0_fifo = CameraFrameFIFO(maxlen=20)
        cam1_fifo = CameraFrameFIFO(maxlen=20)
        joint_fifo = JointStateFIFO(maxlen=50)
        grip_fifo = GripperStateFIFO(maxlen=50)

        # Missing buffers return None
        self.assertIsNone(
            _sample_synchronized_window(
                cam0_fifo,
                cam1_fifo,
                joint_fifo,
                grip_fifo,
                obs_horizon=2,
                obs_step_ms=50.0,
                timestamp_match_mode="cam0",
                include_gripper_proprio=True,
                default_gripper_distance=-1.0,
            )
        )

        # Populate cam0 at [900, 934, 968, 1000] ms (30 Hz-ish; closest to 950 ms is 934 ms, NOT 950 ms)
        for seq, ts_ms in enumerate([900, 934, 968, 1000], start=1):
            cam0_fifo.push(
                CameraFrame(timestamp_ns=ts_ms * 1_000_000, is_compressed=True, seq=seq)
            )
        # Populate cam1 with frames at [935, 955, 999] ms:
        # 934 ms matches 935 ms (skew 1 ms), whereas naive 950 ms would wrongly pick 955 ms!
        for seq, ts_ms in enumerate([935, 955, 999], start=1):
            cam1_fifo.push(
                CameraFrame(timestamp_ns=ts_ms * 1_000_000, is_compressed=True, seq=seq)
            )
        # Joint and gripper states around 934 ms, 950 ms, and 1000 ms
        for ts_ms, val in [(934, 1.0), (950, 2.0), (1000, 3.0)]:
            joint_fifo.push(
                timestamp_ns=ts_ms * 1_000_000,
                proprio=np.full(7, val, dtype=np.float32),
            )
            grip_fifo.push(timestamp_ns=ts_ms * 1_000_000, distance=val * 0.01)

        # 1. cam0 mode indexes both cam1 and joint/gripper off actual cam0 frame ts (934 ms and 1000 ms)
        win = _sample_synchronized_window(
            cam0_fifo,
            cam1_fifo,
            joint_fifo,
            grip_fifo,
            obs_horizon=2,
            obs_step_ms=50.0,
            timestamp_match_mode="cam0",
            include_gripper_proprio=True,
            default_gripper_distance=-1.0,
        )
        assert win is not None
        self.assertEqual(win.ref_timestamp_ns, 1000_000_000)
        self.assertEqual(win.index_timestamps_ns, [934_000_000, 1000_000_000])
        self.assertEqual([f.seq for f in win.cam0_frames], [2, 4])
        self.assertEqual([f.seq for f in win.cam1_frames], [1, 3])
        self.assertAlmostEqual(float(win.proprios[0][0]), 1.0)
        self.assertAlmostEqual(float(win.proprios[0][-1]), 0.01)
        self.assertAlmostEqual(float(win.proprios[1][0]), 3.0)
        self.assertAlmostEqual(float(win.proprios[1][-1]), 0.03)
        self.assertAlmostEqual(win.hist_span_ms, 66.0, places=6)
        self.assertAlmostEqual(win.max_joint_diff_ms, 0.0, places=6)
        self.assertAlmostEqual(win.max_cam_skew_ms, 1.0, places=6)

        # Repeated sampling without new camera ticks still returns the exact same 66 ms window
        win_repeat = _sample_synchronized_window(
            cam0_fifo,
            cam1_fifo,
            joint_fifo,
            grip_fifo,
            obs_horizon=2,
            obs_step_ms=50.0,
            timestamp_match_mode="cam0",
            include_gripper_proprio=True,
            default_gripper_distance=-1.0,
        )
        assert win_repeat is not None
        self.assertEqual(win_repeat.index_timestamps_ns, win.index_timestamps_ns)
        self.assertEqual([f.seq for f in win_repeat.cam0_frames], [2, 4])

        # 2. cam1 mode anchors off cam1 timestamps (latest 999 ms; desired 949 ms -> 955 ms)
        win_c1 = _sample_synchronized_window(
            cam0_fifo,
            cam1_fifo,
            joint_fifo,
            grip_fifo,
            obs_horizon=2,
            obs_step_ms=50.0,
            timestamp_match_mode="cam1",
            include_gripper_proprio=True,
            default_gripper_distance=-1.0,
        )
        assert win_c1 is not None
        self.assertEqual(win_c1.index_timestamps_ns, [955_000_000, 999_000_000])
        self.assertEqual([f.seq for f in win_c1.cam1_frames], [2, 3])
        self.assertEqual([f.seq for f in win_c1.cam0_frames], [3, 4])  # 968, 1000
        self.assertAlmostEqual(float(win_c1.proprios[0][0]), 2.0)  # closest to 955 ms

        # 3. midpoint and latest modes
        win_mid = _sample_synchronized_window(
            cam0_fifo,
            cam1_fifo,
            joint_fifo,
            grip_fifo,
            obs_horizon=2,
            obs_step_ms=50.0,
            timestamp_match_mode="midpoint",
            include_gripper_proprio=False,
            default_gripper_distance=-1.0,
        )
        assert win_mid is not None
        self.assertEqual(win_mid.ref_timestamp_ns, 999_500_000)
        self.assertEqual(win_mid.proprios[0].shape, (7,))

        win_lat = _sample_synchronized_window(
            cam0_fifo,
            cam1_fifo,
            joint_fifo,
            grip_fifo,
            obs_horizon=2,
            obs_step_ms=50.0,
            timestamp_match_mode="latest",
            include_gripper_proprio=False,
            default_gripper_distance=-1.0,
        )
        assert win_lat is not None
        self.assertEqual(win_lat.ref_timestamp_ns, 1000_000_000)

        # 4. Startup clamping (single frame in each FIFO) + default_gripper_distance fallback
        c0_one = CameraFrameFIFO(maxlen=5)
        c1_one = CameraFrameFIFO(maxlen=5)
        j_one = JointStateFIFO(maxlen=5)
        g_empty = GripperStateFIFO(maxlen=5)
        c0_one.push(CameraFrame(timestamp_ns=500_000_000, is_compressed=True, seq=1))
        c1_one.push(CameraFrame(timestamp_ns=502_000_000, is_compressed=True, seq=1))
        j_one.push(timestamp_ns=501_000_000, proprio=np.ones(7, dtype=np.float32))

        self.assertIsNone(
            _sample_synchronized_window(
                c0_one,
                c1_one,
                j_one,
                g_empty,
                obs_horizon=2,
                obs_step_ms=50.0,
                timestamp_match_mode="cam0",
                include_gripper_proprio=True,
                default_gripper_distance=-1.0,
            )
        )
        win_one = _sample_synchronized_window(
            c0_one,
            c1_one,
            j_one,
            g_empty,
            obs_horizon=2,
            obs_step_ms=50.0,
            timestamp_match_mode="cam0",
            include_gripper_proprio=True,
            default_gripper_distance=0.05,
        )
        assert win_one is not None
        self.assertEqual([f.seq for f in win_one.cam0_frames], [1, 1])
        self.assertAlmostEqual(win_one.hist_span_ms, 0.0, places=6)
        self.assertAlmostEqual(float(win_one.proprios[0][-1]), 0.05, places=6)

    def test_obs_sync_cli_defaults_and_overrides(self) -> None:
        args_default = parse_cli_args([])
        self.assertEqual(args_default.timestamp_match_mode, "cam0")
        self.assertEqual(args_default.cam_fifo_size, 60)
        self.assertAlmostEqual(args_default.obs_step_ms, 50.0)

        args_custom = parse_cli_args(
            [
                "--timestamp-match-mode",
                "cam1",
                "--cam-fifo-size",
                "120",
                "--obs-step-ms",
                "66.7",
            ]
        )
        self.assertEqual(args_custom.timestamp_match_mode, "cam1")
        self.assertEqual(args_custom.cam_fifo_size, 120)
        self.assertAlmostEqual(args_custom.obs_step_ms, 66.7)

    def test_anti_stall_detection_ramp_jitter_hysteresis_and_decay(self) -> None:
        traj = np.zeros((40, 12, 3), dtype=np.float64)
        xs = np.linspace(0.0, 0.39, 40)  # 1 cm/step along +X
        traj[:, -2, 0] = xs - 0.1
        traj[:, -1, 0] = xs + 0.1

        q = TrajectoryStepQueue(
            tracking_mode="pure_pursuit",
            lookahead_steps=8,
            ema_alpha=1.0,
            pursuit_search_window=16,
            anti_stall_max_boost_steps=16,
            anti_stall_vel_thresh_mps=0.015,
            anti_stall_move_thresh_mps=0.030,
            anti_stall_delay_sec=0.25,
            anti_stall_ramp_steps_per_sec=12.0,
            anti_stall_decay_steps_per_sec=20.0,
            anti_stall_intent_min_m=0.015,
            anti_stall_vel_window_sec=0.15,
        )
        q.update_trajectory(traj)

        # Oscillate +/-1 mm at 20 Hz (high instantaneous speed, tiny net displacement)
        eef_base = np.array([0.0, 0.0, 0.0], dtype=np.float64)
        dt = 0.05
        # Before delay_sec completes (t = 0.00..0.25): no stall, no boost.
        # (At t=0.05 the window only spans 50 ms, so +/-1 mm looks like 4 cm/s; once the
        # 150 ms window fills, net displacement drops to 1.33 cm/s < 1.5 cm/s.)
        for i in range(6):
            jitter_x = 0.001 if (i % 2 == 0) else -0.001
            _ = q.pop_next_step(
                current_eef_pos=eef_base + np.array([jitter_x, 0.0, 0.0]),
                now_sec=i * dt,
            )
            is_stalled, boost_steps, _ = q.get_anti_stall_status()
            self.assertFalse(is_stalled)
            self.assertAlmostEqual(boost_steps, 0.0, places=6)
            _, target_idx, used_eef = q.get_tracking_status()
            self.assertTrue(used_eef)
            self.assertEqual(target_idx, 8)

        # At t = 0.30 s (low-speed accum reaches 0.25 s): enters stalled and begins ramping
        _ = q.pop_next_step(
            current_eef_pos=eef_base + np.array([0.001, 0.0, 0.0]),
            now_sec=0.30,
        )
        is_stalled, boost_steps, speed = q.get_anti_stall_status()
        self.assertTrue(is_stalled)
        self.assertAlmostEqual(boost_steps, 0.6, places=6)
        self.assertLess(speed, 0.015)

        # Keep stalled for 0.5 s more (t = 0.35 .. 0.80): ramps +6.0 steps -> 6.6
        for i in range(7, 17):
            jitter_x = 0.001 if (i % 2 == 0) else -0.001
            _ = q.pop_next_step(
                current_eef_pos=eef_base + np.array([jitter_x, 0.0, 0.0]),
                now_sec=i * dt,
            )
        is_stalled, boost_steps, _ = q.get_anti_stall_status()
        self.assertTrue(is_stalled)
        self.assertAlmostEqual(boost_steps, 6.6, places=5)
        k_star, target_idx, _ = q.get_tracking_status()
        self.assertEqual(target_idx, k_star + 8 + 6)

        # Mid-band speed (~0.020 m/s, between 0.015 and 0.030): stays stalled (hysteresis)
        t_mid = 17 * dt
        eef_x = 0.001
        for _ in range(4):
            eef_x += 0.020 * dt
            _ = q.pop_next_step(
                current_eef_pos=np.array([eef_x, 0.0, 0.0]),
                now_sec=t_mid,
            )
            t_mid += dt
        is_stalled, boost_after_mid, speed_mid = q.get_anti_stall_status()
        self.assertGreater(speed_mid, 0.015)
        self.assertLess(speed_mid, 0.030)
        self.assertTrue(is_stalled)
        self.assertGreater(boost_after_mid, boost_steps)

        # Ramp until saturated at max_boost_steps = 16
        for _ in range(20):
            _ = q.pop_next_step(
                current_eef_pos=np.array([eef_x, 0.0, 0.0]),
                now_sec=t_mid,
            )
            t_mid += dt
        is_stalled, boost_sat, _ = q.get_anti_stall_status()
        self.assertTrue(is_stalled)
        self.assertAlmostEqual(boost_sat, 16.0, places=6)

        # Breakaway at 0.08 m/s (> 0.030 m/s): clears stall and decays smoothly (not instant 0)
        decayed_seen = False
        prev_boost = boost_sat
        for _ in range(8):
            eef_x += 0.08 * dt
            _ = q.pop_next_step(
                current_eef_pos=np.array([eef_x, 0.0, 0.0]),
                now_sec=t_mid,
            )
            t_mid += dt
            st, b, spd = q.get_anti_stall_status()
            if not st and spd > 0.030:
                if 0.0 < b < prev_boost:
                    decayed_seen = True
                prev_boost = b
        self.assertTrue(decayed_seen)
        st_end, b_end, _ = q.get_anti_stall_status()
        self.assertFalse(st_end)
        self.assertLess(b_end, boost_sat)

    def test_anti_stall_intent_guard_and_uturn_safeguard(self) -> None:
        # 1. Static / hover trajectory (< intent_min_m) never triggers stall or boost
        static_traj = np.zeros((40, 12, 3), dtype=np.float64)
        static_traj[:, -2, 0] = -0.1
        static_traj[:, -1, 0] = 0.1
        static_traj[:, -2:, 0] += np.linspace(0.0, 0.005, 40)[:, None]  # 5 mm total

        q = TrajectoryStepQueue(
            tracking_mode="pure_pursuit",
            lookahead_steps=8,
            ema_alpha=1.0,
            anti_stall_max_boost_steps=16,
            anti_stall_delay_sec=0.10,
            anti_stall_ramp_steps_per_sec=20.0,
            anti_stall_decay_steps_per_sec=20.0,
            anti_stall_intent_min_m=0.015,
        )
        q.update_trajectory(static_traj)
        for i in range(15):
            _ = q.pop_next_step(
                current_eef_pos=np.array([0.0, 0.0, 0.0]),
                now_sec=i * 0.05,
            )
        self.assertEqual(q.get_anti_stall_status()[:2], (False, 0.0))

        # Switching to a moving chunk triggers stall, then back to static clears & decays smoothly
        moving_traj = np.zeros((40, 12, 3), dtype=np.float64)
        xs = np.linspace(0.0, 0.39, 40)
        moving_traj[:, -2, 0] = xs - 0.1
        moving_traj[:, -1, 0] = xs + 0.1
        q.update_trajectory(moving_traj)
        for i in range(15, 25):
            _ = q.pop_next_step(
                current_eef_pos=np.array([0.0, 0.0, 0.0]),
                now_sec=i * 0.05,
            )
        st_mov, boost_mov, _ = q.get_anti_stall_status()
        self.assertTrue(st_mov)
        self.assertGreater(boost_mov, 4.0)

        q.update_trajectory(static_traj)
        _ = q.pop_next_step(
            current_eef_pos=np.array([0.0, 0.0, 0.0]),
            now_sec=25 * 0.05,
        )
        st_after, boost_after, _ = q.get_anti_stall_status()
        self.assertFalse(st_after)
        self.assertGreater(boost_after, 0.0)
        self.assertAlmostEqual(boost_after, boost_mov - 1.0, places=5)

        # 2. U-turn / reversal safeguard stops boosting at horizontal peak (k = 16)
        out_x = np.linspace(0.0, 0.16, 17)  # indices 0..16, peak at k=16 (0.16 m)
        back_x = np.linspace(0.15, -0.07, 23)  # indices 17..39 returning toward EEF
        ux = np.concatenate([out_x, back_x])
        uturn = np.zeros((40, 12, 3), dtype=np.float64)
        uturn[:, -2, 0] = ux - 0.1
        uturn[:, -1, 0] = ux + 0.1

        q_uturn = TrajectoryStepQueue(
            tracking_mode="pure_pursuit",
            lookahead_steps=8,
            ema_alpha=1.0,
            pursuit_search_window=10,
            anti_stall_max_boost_steps=16,
            anti_stall_delay_sec=0.10,
            anti_stall_ramp_steps_per_sec=40.0,
        )
        q_uturn.update_trajectory(uturn)
        for i in range(20):
            _ = q_uturn.pop_next_step(
                current_eef_pos=np.array([0.0, 0.0, 0.0]),
                now_sec=i * 0.05,
            )
        st_u, boost_u, _ = q_uturn.get_anti_stall_status()
        k_star_u, target_idx_u, used_eef_u = q_uturn.get_tracking_status()
        self.assertTrue(used_eef_u)
        self.assertTrue(st_u)
        self.assertAlmostEqual(boost_u, 16.0, places=6)
        self.assertEqual(k_star_u, 0)
        self.assertEqual(target_idx_u, 16)

    def test_anti_stall_teleop_gate_and_cli_options(self) -> None:
        args_default = parse_cli_args([])
        self.assertEqual(args_default.arm_tether_anti_stall_max_boost, 16)
        self.assertAlmostEqual(args_default.arm_tether_anti_stall_vel_thresh_mps, 0.015)
        self.assertAlmostEqual(
            args_default.arm_tether_anti_stall_move_thresh_mps, 0.030
        )
        self.assertAlmostEqual(args_default.arm_tether_anti_stall_delay_sec, 0.25)
        self.assertAlmostEqual(
            args_default.arm_tether_anti_stall_ramp_steps_per_sec, 12.0
        )
        self.assertAlmostEqual(
            args_default.arm_tether_anti_stall_decay_steps_per_sec, 20.0
        )
        self.assertAlmostEqual(args_default.arm_tether_anti_stall_intent_min_m, 0.015)
        self.assertAlmostEqual(args_default.arm_tether_anti_stall_vel_window_sec, 0.15)

        args_custom = parse_cli_args(
            [
                "--arm-tether-anti-stall-max-boost",
                "10",
                "--arm-tether-anti-stall-vel-thresh-mps",
                "0.02",
                "--arm-tether-anti-stall-move-thresh-mps",
                "0.04",
                "--arm-tether-anti-stall-delay-sec",
                "0.3",
                "--arm-tether-anti-stall-ramp-steps-per-sec",
                "8.0",
                "--arm-tether-anti-stall-decay-steps-per-sec",
                "15.0",
                "--arm-tether-anti-stall-intent-min-m",
                "0.02",
                "--arm-tether-anti-stall-vel-window-sec",
                "0.2",
            ]
        )
        self.assertEqual(args_custom.arm_tether_anti_stall_max_boost, 10)
        self.assertAlmostEqual(args_custom.arm_tether_anti_stall_vel_thresh_mps, 0.02)
        self.assertAlmostEqual(args_custom.arm_tether_anti_stall_move_thresh_mps, 0.04)
        self.assertAlmostEqual(args_custom.arm_tether_anti_stall_delay_sec, 0.3)
        self.assertAlmostEqual(
            args_custom.arm_tether_anti_stall_ramp_steps_per_sec, 8.0
        )
        self.assertAlmostEqual(
            args_custom.arm_tether_anti_stall_decay_steps_per_sec, 15.0
        )
        self.assertAlmostEqual(args_custom.arm_tether_anti_stall_intent_min_m, 0.02)
        self.assertAlmostEqual(args_custom.arm_tether_anti_stall_vel_window_sec, 0.2)

        # Direct anti_stall_active=False guard
        traj = np.zeros((40, 12, 3), dtype=np.float64)
        xs = np.linspace(0.0, 0.39, 40)
        traj[:, -2, 0] = xs - 0.1
        traj[:, -1, 0] = xs + 0.1
        q = TrajectoryStepQueue(
            tracking_mode="pure_pursuit",
            lookahead_steps=8,
            ema_alpha=1.0,
            anti_stall_max_boost_steps=16,
            anti_stall_delay_sec=0.05,
            anti_stall_ramp_steps_per_sec=40.0,
        )
        q.update_trajectory(traj)
        for i in range(10):
            _ = q.pop_next_step(
                current_eef_pos=np.array([0.0, 0.0, 0.0]),
                now_sec=i * 0.05,
                anti_stall_active=False,
            )
        self.assertEqual(q.get_anti_stall_status(), (False, 0.0, 0.0))

        # Node integration: closed gate prevents wind-up, open gate winds up, toggle OFF resets
        node = object.__new__(HumanPosePolicyNode)
        node._teleop_gate_lock = threading.Lock()
        node.teleop_gate = False
        node.publish_arm_tether_points = True
        node.publish_arm_tether_vis = False
        node.publish_gripper_command = False
        node.eef_only_mode = False
        node.arm_tether_tracking_mode = "pure_pursuit"
        node._arm_tether_queue = q
        node._arm_tether_pub = MagicMock()
        node._arm_tether_vis_pub = None
        node.get_logger = MagicMock()
        node._get_current_eef_position = MagicMock(
            return_value=np.array([0.0, 0.0, 0.0], dtype=np.float64)
        )

        with patch(
            "human_pose_policy_node.policy_inference_node.time.monotonic",
            side_effect=[i * 0.05 for i in range(30)],
        ):
            # Gate closed: 6 ticks -> still zero boost
            for _ in range(6):
                node._publish_next_arm_tether_step()
            self.assertEqual(q.get_anti_stall_status(), (False, 0.0, 0.0))
            node._arm_tether_pub.publish.assert_not_called()

            # Open gate: 6 ticks -> stalled with positive boost
            node.teleop_gate_callback(Trigger.Request(), Trigger.Response())
            self.assertTrue(node.teleop_gate)
            for _ in range(6):
                node._publish_next_arm_tether_step()
            st_open, boost_open, _ = q.get_anti_stall_status()
            self.assertTrue(st_open)
            self.assertGreater(boost_open, 0.0)

            # Toggle gate OFF -> immediately resets anti-stall state
            node.teleop_gate_callback(Trigger.Request(), Trigger.Response())
            self.assertFalse(node.teleop_gate)
            self.assertEqual(q.get_anti_stall_status(), (False, 0.0, 0.0))


if __name__ == "__main__":
    unittest.main()

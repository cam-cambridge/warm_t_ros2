"""Unit tests for the human_pose_policy_node ROS 2 Humble inference node."""

from __future__ import annotations

import io
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import MagicMock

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
    _infer_is_compressed,
    _parse_float_vec3,
    _parse_string_list,
    _qualify_frame,
    _resolve_vae_decoder_path,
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


if __name__ == "__main__":
    unittest.main()

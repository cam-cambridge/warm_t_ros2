"""Unit tests for multi-backbone vision encoder support (DINOv3, INVAR, EUPE)."""

from __future__ import annotations

import unittest

from human_pose_policy_node.diffusion_policy import resolve_vision_backbone_name


class TestVisionEncoderAliases(unittest.TestCase):
    def test_backbone_alias_resolution(self) -> None:
        self.assertEqual(
            resolve_vision_backbone_name("dinov3"),
            "vit_small_patch16_dinov3.lvd1689m",
        )
        self.assertEqual(
            resolve_vision_backbone_name("dinov3_vits16"),
            "vit_small_patch16_dinov3.lvd1689m",
        )
        self.assertEqual(resolve_vision_backbone_name("invar"), "invar")
        self.assertEqual(resolve_vision_backbone_name("INVAR"), "invar")
        self.assertEqual(resolve_vision_backbone_name("eupe"), "eupe_vits16")
        self.assertEqual(resolve_vision_backbone_name("eupe_vits16"), "eupe_vits16")
        self.assertEqual(resolve_vision_backbone_name("EUPE-ViT-S/16"), "eupe_vits16")
        self.assertEqual(resolve_vision_backbone_name("eupe-vit-s16"), "eupe_vits16")
        self.assertEqual(
            resolve_vision_backbone_name("vit_base_patch16_dinov3.lvd1689m"),
            "vit_base_patch16_dinov3.lvd1689m",
        )


if __name__ == "__main__":
    unittest.main()

"""Vision-conditioned Tether Potential Field (and Vector Field ablation) policy.

Two-rate architecture:
1. Slow Scene Context encoder (~20-30 Hz):
   Frozen `facebook/EUPE-ViT-S` backbone with 4-query cross-attention spatial pooling,
   fused with gripper opening (and optional external joint torques / +200 ms visual history)
   into `c` (strictly NO joint positions `q` inside `c`).
2. Fast force field head (up to 1 kHz+):
   4-layer FiLM-conditioned smooth (`SiLU`) Residual MLP over isotropically normalized
   Robot Tether Points `p^r(q) in R^{N x 3}`.
   - `field_type="potential"`: scalar energy `U_theta(p^r | c)` (+ optional smooth pseudo-Huber
     coercive bowl); raw unclamped Tether Spring Forces `f = -grad_{p^r} U_theta` (ADR 0002).
   - `field_type="vector_field"`: direct raw force prediction ablation.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any, Literal

import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import hf_hub_download

EUPE_HUB_REPO = "facebookresearch/EUPE"
EUPE_HUB_ENTRY = "eupe_vits16"
EUPE_HF_REPO = "facebook/EUPE-ViT-S"
EUPE_HF_FILENAME = "EUPE-ViT-S.pt"


@dataclass
class PotentialFieldPolicyConfig:
    field_type: Literal["potential", "vector_field"] = "potential"
    num_points: int = 12
    point_dim: int = 3
    num_cameras: int = 2
    img_size: int = 224
    vis_history_steps: int = 1  # 1 = Markov baseline; 2 = [t_hist, t]

    # Frozen vision backbone
    vision_backbone: str = EUPE_HF_REPO
    vision_hub_repo: str = EUPE_HUB_REPO
    vision_hub_entry: str = EUPE_HUB_ENTRY
    vision_weights_file: str = EUPE_HF_FILENAME
    vision_proj_dim: int = 256
    num_spatial_queries: int = 4

    # Scene context inputs (strictly NO q inside c)
    include_gripper_proprio: bool = True
    predict_gripper: bool = True
    gripper_clip_min: float = 0.0
    gripper_clip_max: float = 0.2
    include_external_torques: bool = False
    contact_input_mode: Literal["none", "wrench_scalar", "ext_torque"] = "none"
    contact_lag_frames: int = 0
    aux_contact_dim: int = 0
    external_torque_dim: int = 7
    proprio_proj_dim: int = 64
    obs_cond_dim: int = 512

    # Fast field head
    field_hidden_dim: int = 256
    field_num_layers: int = 4
    coercive_prior: bool = False
    coercive_delta: float = 0.1

    # Training target spring gains metadata (NOT used to clamp outputs — ADR 0002)
    f_max: float = 3.0
    eef_force_scale: float = 1.8
    stiffness: float = 500.0

    def __post_init__(self) -> None:
        if self.contact_input_mode == "none" and self.include_external_torques:
            self.contact_input_mode = "ext_torque"
        if self.contact_input_mode == "ext_torque":
            self.include_external_torques = True
        elif self.contact_input_mode in ("none", "wrench_scalar"):
            self.include_external_torques = False
        else:
            raise ValueError(f"Unsupported contact_input_mode: {self.contact_input_mode!r}")

    @property
    def contact_input_dim(self) -> int:
        if self.contact_input_mode == "none":
            return 0
        if self.contact_input_mode == "wrench_scalar":
            return 2
        return self.external_torque_dim

    @property
    def tether_flat_dim(self) -> int:
        return self.num_points * self.point_dim


class EUPEVisionEncoder(nn.Module):
    """Frozen EUPE-ViT-S/16 backbone with trainable 4-query spatial cross-attention pooling."""

    def __init__(
        self,
        *,
        hf_repo: str = EUPE_HF_REPO,
        weights_file: str = EUPE_HF_FILENAME,
        hub_repo: str = EUPE_HUB_REPO,
        hub_entry: str = EUPE_HUB_ENTRY,
        pretrained: bool = True,
        proj_dim: int = 256,
        num_cameras: int = 2,
        vis_history_steps: int = 1,
        num_spatial_queries: int = 4,
    ) -> None:
        super().__init__()
        self.proj_dim = proj_dim
        self.num_cameras = num_cameras
        self.vis_history_steps = vis_history_steps
        self.num_spatial_queries = num_spatial_queries

        if pretrained:
            ckpt_path = hf_hub_download(hf_repo, weights_file)
            self.backbone = torch.hub.load(
                hub_repo,
                hub_entry,
                pretrained=True,
                weights=ckpt_path,
                trust_repo=True,
            )
        else:
            self.backbone = torch.hub.load(
                hub_repo,
                hub_entry,
                pretrained=False,
                trust_repo=True,
            )

        self.embed_dim: int = int(self.backbone.embed_dim)
        for p in self.backbone.parameters():
            p.requires_grad = False
        self.backbone.eval()

        # Standard ImageNet normalization per EUPE README
        mean = torch.tensor((0.485, 0.456, 0.406), dtype=torch.float32).view(1, 3, 1, 1)
        std = torch.tensor((0.229, 0.224, 0.225), dtype=torch.float32).view(1, 3, 1, 1)
        self.register_buffer("img_mean", mean)
        self.register_buffer("img_std", std)

        # Trainable spatial cross-attention pooling over patch tokens (mirrors DINOv3VisionEncoder)
        self.spatial_queries = nn.Parameter(
            torch.randn(1, num_spatial_queries, self.embed_dim) * 0.02
        )
        self.pool_attn = nn.MultiheadAttention(
            embed_dim=self.embed_dim,
            num_heads=max(1, self.embed_dim // 64),
            batch_first=True,
        )
        self.pool_norm = nn.LayerNorm(self.embed_dim)

        self.cam_embed = nn.Embedding(num_cameras, proj_dim)
        self.time_embed = (
            nn.Embedding(vis_history_steps, proj_dim) if vis_history_steps > 1 else None
        )
        self.proj = nn.Sequential(
            nn.Linear(self.embed_dim * (num_spatial_queries + 1), proj_dim),
            nn.LayerNorm(proj_dim),
            nn.SiLU(),
            nn.Linear(proj_dim, proj_dim),
            nn.LayerNorm(proj_dim),
        )

    def train(self, mode: bool = True) -> EUPEVisionEncoder:
        super().train(mode)
        # Keep frozen backbone strictly in eval mode
        self.backbone.eval()
        return self

    @torch.no_grad()
    def extract_frozen_tokens(self, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Extract frozen CLS and patch tokens from images `(N, 3, H, W)` in `[0, 1]`."""
        norm_imgs = (images - self.img_mean.to(images.dtype)) / self.img_std.to(images.dtype)
        feats = self.backbone.forward_features(norm_imgs)
        cls_tok = feats["x_norm_clstoken"]  # (N, 384)
        patch_toks = feats["x_norm_patchtokens"]  # (N, 196, 384)
        return cls_tok, patch_toks

    def forward_from_tokens(
        self, cls_tokens: torch.Tensor, patch_tokens: torch.Tensor
    ) -> torch.Tensor:
        """Pool pre-extracted or live tokens into flattened visual feature `(B, T_vis * C * proj_dim)`.

        Args:
            cls_tokens: `(B, T_vis, num_cameras, D)`
            patch_tokens: `(B, T_vis, num_cameras, P, D)`
        """
        b, t_vis, n_cam, d = cls_tokens.shape
        n_flat = b * t_vis * n_cam
        cls_flat = cls_tokens.reshape(n_flat, 1, d)
        patch_flat = patch_tokens.reshape(n_flat, patch_tokens.shape[-2], d)

        queries = self.spatial_queries.expand(n_flat, -1, -1)
        pooled, _ = self.pool_attn(queries, patch_flat, patch_flat, need_weights=False)
        pooled = self.pool_norm(pooled + queries)

        combined = torch.cat([cls_flat, pooled], dim=1).reshape(n_flat, -1)
        cam_feats = self.proj(combined).reshape(b, t_vis, n_cam, self.proj_dim)

        cam_ids = torch.arange(n_cam, device=cls_tokens.device)
        cam_feats = cam_feats + self.cam_embed(cam_ids).view(1, 1, n_cam, -1)
        if self.time_embed is not None:
            t_ids = torch.arange(t_vis, device=cls_tokens.device)
            cam_feats = cam_feats + self.time_embed(t_ids).view(1, t_vis, 1, -1)
        return cam_feats.reshape(b, t_vis * n_cam * self.proj_dim)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """Encode images `(B, T_vis, num_cameras, 3, H, W)` in `[0, 1]`."""
        b, t_vis, n_cam, c, h, w = images.shape
        flat = images.reshape(b * t_vis * n_cam, c, h, w)
        cls_tok, patch_toks = self.extract_frozen_tokens(flat)
        cls_tok = cls_tok.reshape(b, t_vis, n_cam, -1)
        patch_toks = patch_toks.reshape(b, t_vis, n_cam, patch_toks.shape[-2], -1)
        return self.forward_from_tokens(cls_tok, patch_toks)


class FiLMResidualMLPBlock(nn.Module):
    """Smooth C^2 Residual MLP block with FiLM (scale & shift) conditioning."""

    def __init__(self, hidden_dim: int, cond_dim: int) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.fc1 = nn.Linear(hidden_dim, hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.film = nn.Sequential(
            nn.SiLU(),
            nn.Linear(cond_dim, hidden_dim * 2),
        )

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.norm1(x))
        h = self.fc1(h)
        scale, shift = self.film(cond).chunk(2, dim=-1)
        h = self.norm2(h) * (1.0 + scale) + shift
        h = F.silu(h)
        h = self.fc2(h)
        return x + h


def _smooth_pseudo_huber(diff: torch.Tensor, delta: float) -> torch.Tensor:
    """C^inf smooth pseudo-Huber penalty: delta^2 * (sqrt(1 + (r / delta)^2) - 1)."""
    d2 = delta * delta
    return d2 * (torch.sqrt(1.0 + (diff * diff) / d2) - 1.0)


class _FieldHeadBase(nn.Module):
    """Shared FiLM-conditioned SiLU ResMLP trunk and isotropic workspace normalization."""

    def __init__(self, config: PotentialFieldPolicyConfig) -> None:
        super().__init__()
        self.config = config
        in_dim = config.tether_flat_dim
        h_dim = config.field_hidden_dim
        c_dim = config.obs_cond_dim

        # Isotropic workspace normalization (single 3D center + scalar scale in meters)
        self.register_buffer("workspace_center", torch.zeros(config.point_dim, dtype=torch.float32))
        self.register_buffer("workspace_scale", torch.tensor(1.0, dtype=torch.float32))

        self.in_proj = nn.Linear(in_dim, h_dim)
        self.blocks = nn.ModuleList(
            [FiLMResidualMLPBlock(h_dim, c_dim) for _ in range(config.field_num_layers)]
        )
        self.out_norm = nn.LayerNorm(h_dim)

    def set_workspace_norm(self, center: torch.Tensor, scale: torch.Tensor | float) -> None:
        self.workspace_center.copy_(center.to(dtype=torch.float32))
        scale_val = scale if isinstance(scale, torch.Tensor) else torch.tensor(float(scale))
        self.workspace_scale.copy_(scale_val.to(device=self.workspace_scale.device, dtype=torch.float32).clamp_min(1e-6))

    def normalize_points(self, p_robot: torch.Tensor) -> torch.Tensor:
        return (p_robot - self.workspace_center.view(1, 1, -1)) / self.workspace_scale.clamp_min(1e-6)

    def _run_trunk(self, p_norm: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        h = self.in_proj(p_norm.reshape(p_norm.shape[0], -1))
        for blk in self.blocks:
            h = blk(h, cond)
        return F.silu(self.out_norm(h))


class TetherPotentialField(_FieldHeadBase):
    """Conservative scalar potential field U_theta(p^r | c); forces = -grad_{p^r} U_theta."""

    def __init__(self, config: PotentialFieldPolicyConfig) -> None:
        super().__init__(config)
        self.energy_out = nn.Linear(config.field_hidden_dim, 1, bias=False)
        self.coercive_prior = bool(config.coercive_prior)
        self.coercive_delta = float(config.coercive_delta)
        if self.coercive_prior:
            self.coercive_anchor = nn.Linear(config.obs_cond_dim, config.tether_flat_dim)
            # Initialize gentle confining bowl weight (softplus(-2.0) ≈ 0.127)
            self.coercive_log_alpha = nn.Sequential(
                nn.Linear(config.obs_cond_dim, 1),
            )
            nn.init.constant_(self.coercive_log_alpha[0].bias, -2.0)
        else:
            self.coercive_anchor = None
            self.coercive_log_alpha = None

    def energy(self, p_robot: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        """Compute scalar potential energy `(B,)` in fp32."""
        p_norm = self.normalize_points(p_robot)
        h = self._run_trunk(p_norm, cond)
        u = self.energy_out(h).squeeze(-1)
        if self.coercive_prior and self.coercive_anchor is not None and self.coercive_log_alpha is not None:
            mu_norm = self.coercive_anchor(cond)
            alpha = F.softplus(self.coercive_log_alpha(cond)).squeeze(-1)
            diff = p_norm.reshape(p_norm.shape[0], -1) - mu_norm
            bowl = _smooth_pseudo_huber(diff, self.coercive_delta).sum(dim=-1)
            u = u + alpha * bowl
        return u

    def forward(
        self,
        p_robot: torch.Tensor,
        cond: torch.Tensor,
        *,
        create_graph: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute raw unclamped forces `(B, N, 3)` and energy `(B,)` in fp32."""
        with torch.amp.autocast(device_type=p_robot.device.type, enabled=False):
            cond_f32 = cond.float()
            with torch.enable_grad():
                p_in = p_robot.detach().float().requires_grad_(True)
                u = self.energy(p_in, cond_f32)
                forces = -torch.autograd.grad(
                    u.sum(),
                    p_in,
                    create_graph=create_graph,
                    retain_graph=create_graph,
                )[0]
        return forces, u


class TetherVectorField(_FieldHeadBase):
    """Non-conservative direct vector field ablation F_theta(p^r, c) -> (B, N, 3)."""

    def __init__(self, config: PotentialFieldPolicyConfig) -> None:
        super().__init__(config)
        self.force_out = nn.Linear(config.field_hidden_dim, config.tether_flat_dim)

    def forward(
        self,
        p_robot: torch.Tensor,
        cond: torch.Tensor,
        *,
        create_graph: bool = False,
    ) -> tuple[torch.Tensor, None]:
        del create_graph
        with torch.amp.autocast(device_type=p_robot.device.type, enabled=False):
            p_norm = self.normalize_points(p_robot.float())
            h = self._run_trunk(p_norm, cond.float())
            forces = self.force_out(h).reshape(
                p_robot.shape[0], self.config.num_points, self.config.point_dim
            )
        return forces, None


class PotentialFieldPolicy(nn.Module):
    """Two-rate vision-conditioned Tether Potential Field (or Vector Field) policy."""

    def __init__(
        self,
        config: PotentialFieldPolicyConfig,
        *,
        load_pretrained_backbone: bool = True,
    ) -> None:
        super().__init__()
        self.config = config

        # Normalization buffers for auxiliary Scene Context inputs
        self.register_buffer("gripper_mean", torch.zeros(1, dtype=torch.float32))
        self.register_buffer("gripper_std", torch.ones(1, dtype=torch.float32))
        self.register_buffer(
            "ext_torque_mean", torch.zeros(config.external_torque_dim, dtype=torch.float32)
        )
        self.register_buffer(
            "ext_torque_std", torch.ones(config.external_torque_dim, dtype=torch.float32)
        )

        self.vision_encoder = EUPEVisionEncoder(
            hf_repo=config.vision_backbone,
            weights_file=config.vision_weights_file,
            hub_repo=config.vision_hub_repo,
            hub_entry=config.vision_hub_entry,
            pretrained=load_pretrained_backbone,
            proj_dim=config.vision_proj_dim,
            num_cameras=config.num_cameras,
            vis_history_steps=config.vis_history_steps,
            num_spatial_queries=config.num_spatial_queries,
        )

        ctx_in_dim = config.vis_history_steps * config.num_cameras * config.vision_proj_dim
        if config.include_gripper_proprio:
            self.gripper_encoder: nn.Module | None = nn.Sequential(
                nn.Linear(1, config.proprio_proj_dim),
                nn.LayerNorm(config.proprio_proj_dim),
                nn.SiLU(),
            )
            ctx_in_dim += config.proprio_proj_dim
        else:
            self.gripper_encoder = None

        if config.include_external_torques:
            self.ext_torque_encoder: nn.Module | None = nn.Sequential(
                nn.Linear(config.external_torque_dim, config.proprio_proj_dim),
                nn.LayerNorm(config.proprio_proj_dim),
                nn.SiLU(),
            )
            ctx_in_dim += config.proprio_proj_dim
        else:
            self.ext_torque_encoder = None

        if config.contact_input_mode == "wrench_scalar":
            self.register_buffer("contact_mean", torch.zeros(2, dtype=torch.float32))
            self.register_buffer("contact_std", torch.ones(2, dtype=torch.float32))
            self.contact_encoder: nn.Module | None = nn.Sequential(
                nn.Linear(2, config.proprio_proj_dim),
                nn.LayerNorm(config.proprio_proj_dim),
                nn.SiLU(),
            )
            ctx_in_dim += config.proprio_proj_dim
        else:
            self.contact_encoder = None

        self.context_proj = nn.Sequential(
            nn.Linear(ctx_in_dim, config.obs_cond_dim),
            nn.LayerNorm(config.obs_cond_dim),
            nn.SiLU(),
            nn.Linear(config.obs_cond_dim, config.obs_cond_dim),
            nn.LayerNorm(config.obs_cond_dim),
        )

        if config.field_type == "potential":
            self.field_head: _FieldHeadBase = TetherPotentialField(config)
        elif config.field_type == "vector_field":
            self.field_head = TetherVectorField(config)
        else:
            raise ValueError(f"Unsupported field_type: {config.field_type!r}")

        if config.predict_gripper:
            self.gripper_head: nn.Module | None = nn.Sequential(
                nn.Linear(config.obs_cond_dim + config.tether_flat_dim, 128),
                nn.LayerNorm(128),
                nn.SiLU(),
                nn.Linear(128, 1),
            )
        else:
            self.gripper_head = None

        if config.aux_contact_dim > 0:
            self.register_buffer(
                "aux_contact_mean", torch.zeros(config.aux_contact_dim, dtype=torch.float32)
            )
            self.register_buffer(
                "aux_contact_std", torch.ones(config.aux_contact_dim, dtype=torch.float32)
            )
            self.aux_contact_head: nn.Module | None = nn.Sequential(
                nn.Linear(config.obs_cond_dim + config.tether_flat_dim, 128),
                nn.LayerNorm(128),
                nn.SiLU(),
                nn.Linear(128, config.aux_contact_dim),
            )
        else:
            self.aux_contact_head = None

    def set_normalization(
        self,
        *,
        workspace_center: torch.Tensor,
        workspace_scale: torch.Tensor | float,
        gripper_mean: torch.Tensor | None = None,
        gripper_std: torch.Tensor | None = None,
        ext_torque_mean: torch.Tensor | None = None,
        ext_torque_std: torch.Tensor | None = None,
        contact_mean: torch.Tensor | None = None,
        contact_std: torch.Tensor | None = None,
        aux_contact_mean: torch.Tensor | None = None,
        aux_contact_std: torch.Tensor | None = None,
    ) -> None:
        self.field_head.set_workspace_norm(workspace_center, workspace_scale)
        if gripper_mean is not None and gripper_std is not None:
            self.gripper_mean.copy_(gripper_mean.reshape(1).to(dtype=torch.float32))
            self.gripper_std.copy_(gripper_std.reshape(1).to(dtype=torch.float32).clamp_min(1e-6))
        if ext_torque_mean is not None and ext_torque_std is not None:
            self.ext_torque_mean.copy_(ext_torque_mean.to(dtype=torch.float32))
            self.ext_torque_std.copy_(ext_torque_std.to(dtype=torch.float32).clamp_min(1e-6))
        if hasattr(self, "contact_mean") and contact_mean is not None and contact_std is not None:
            self.contact_mean.copy_(contact_mean.to(dtype=torch.float32))
            self.contact_std.copy_(contact_std.to(dtype=torch.float32).clamp_min(1e-6))
        if (
            hasattr(self, "aux_contact_mean")
            and aux_contact_mean is not None
            and aux_contact_std is not None
        ):
            self.aux_contact_mean.copy_(aux_contact_mean.to(dtype=torch.float32))
            self.aux_contact_std.copy_(aux_contact_std.to(dtype=torch.float32).clamp_min(1e-6))

    def encode_context(
        self,
        images: torch.Tensor | None = None,
        *,
        cached_tokens: tuple[torch.Tensor, torch.Tensor] | None = None,
        gripper_distance: torch.Tensor | None = None,
        external_torques: torch.Tensor | None = None,
        contact_features: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Slow camera-rate Scene Context encoder (`c in R^{B x obs_cond_dim}`).

        Strictly excludes robot joint positions `q` so forces cannot bypass `p^r(q)` gradients.
        """
        if cached_tokens is not None:
            cls_tok, patch_toks = cached_tokens
            vis_feat = self.vision_encoder.forward_from_tokens(cls_tok, patch_toks)
        elif images is not None:
            vis_feat = self.vision_encoder(images)
        else:
            raise ValueError("Provide either `images` or `cached_tokens` to encode_context().")

        parts = [vis_feat]
        if self.gripper_encoder is not None:
            if gripper_distance is None:
                raise ValueError("gripper_distance is required when include_gripper_proprio=True")
            g = gripper_distance.reshape(vis_feat.shape[0], 1).float()
            g_norm = (g - self.gripper_mean) / self.gripper_std.clamp_min(1e-6)
            parts.append(self.gripper_encoder(g_norm.to(vis_feat.dtype)))

        if self.ext_torque_encoder is not None:
            et_raw = external_torques if external_torques is not None else contact_features
            if et_raw is None:
                raise ValueError("external_torques is required when contact_input_mode='ext_torque'")
            et = et_raw.reshape(vis_feat.shape[0], self.config.external_torque_dim).float()
            et_norm = (et - self.ext_torque_mean) / self.ext_torque_std.clamp_min(1e-6)
            parts.append(self.ext_torque_encoder(et_norm.to(vis_feat.dtype)))

        if self.contact_encoder is not None:
            if contact_features is None:
                raise ValueError("contact_features is required when contact_input_mode='wrench_scalar'")
            cf = contact_features.reshape(vis_feat.shape[0], 2).float()
            cf_norm = (cf - self.contact_mean) / self.contact_std.clamp_min(1e-6)
            parts.append(self.contact_encoder(cf_norm.to(vis_feat.dtype)))

        return self.context_proj(torch.cat(parts, dim=-1))

    def predict_forces(
        self,
        p_robot: torch.Tensor,
        context: torch.Tensor,
        *,
        create_graph: bool = False,
        predict_aux: bool = False,
    ) -> dict[str, torch.Tensor | None]:
        """Fast robot-state force evaluation at Robot Tether Points `p_robot (B, N, 3)`."""
        forces, energy = self.field_head(p_robot, context, create_graph=create_graph)
        gripper_out: torch.Tensor | None = None
        aux_out: torch.Tensor | None = None
        need_aux = bool(predict_aux and self.aux_contact_head is not None)
        if self.gripper_head is not None or need_aux:
            with torch.amp.autocast(device_type=p_robot.device.type, enabled=False):
                p_norm = self.field_head.normalize_points(p_robot.float()).reshape(p_robot.shape[0], -1)
                head_in = torch.cat([context.float(), p_norm], dim=-1)
                if self.gripper_head is not None:
                    lo = self.config.gripper_clip_min
                    hi = self.config.gripper_clip_max
                    gripper_out = lo + (hi - lo) * torch.sigmoid(self.gripper_head(head_in))
                if need_aux and self.aux_contact_head is not None:
                    aux_out = self.aux_contact_head(head_in)
        return {"forces": forces, "energy": energy, "gripper": gripper_out, "aux_contact": aux_out}

    def checkpoint_payload(self, extra: dict[str, Any] | None = None) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "config": asdict(self.config),
            "state_dict": self.state_dict(),
        }
        if extra:
            payload.update(extra)
        return payload

    @classmethod
    def from_checkpoint(
        cls,
        path: str,
        *,
        map_location: str | torch.device = "cpu",
        load_pretrained_backbone: bool = False,
    ) -> PotentialFieldPolicy:
        ckpt = torch.load(path, map_location=map_location, weights_only=True)
        cfg = PotentialFieldPolicyConfig(**ckpt["config"])
        policy = cls(cfg, load_pretrained_backbone=load_pretrained_backbone).to(map_location)
        policy.load_state_dict(ckpt["state_dict"])
        return policy


def count_parameters(module: nn.Module) -> tuple[int, int]:
    """Return `(total_params, trainable_params)`."""
    total = sum(p.numel() for p in module.parameters())
    trainable = sum(p.numel() for p in module.parameters() if p.requires_grad)
    return total, trainable

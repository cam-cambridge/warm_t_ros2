"""Diffusion Policy predicting 40 future human pose VAE latents from 2 cameras + Franka joint states.

Architecture (Chi et al., RSS 2023):
- Vision encoder: Pretrained ViT backbone (DINOv3 / INVAR / EUPE-ViT-S/16 / timm ViT)
  with multi-query spatial attention pooling over patch + CLS tokens, shared across
  2 cameras with learned camera embeddings.
- Proprioception encoder: Normalized Franka joint_states MLP.
- Policy head: 1D Conditional UNet with FiLM conditioning on [diffusion_timestep, obs_cond].
- Diffusion schedule: Squared-cosine DDPM training + fast DDIM sampling + EMA weights.
"""

from __future__ import annotations

import copy
import math
from dataclasses import asdict, dataclass
from typing import Any, Literal

import torch
import torch.nn as nn
import torch.nn.functional as F

INVAR_HF_REPO = "xinyunsunshine/uni-dino-invar-distilled"
INVAR_HF_FILENAME = "invar_backbone_distilled_step20000.pth"
EUPE_VITS16_HF_REPO = "facebook/EUPE-ViT-S"
EUPE_VITS16_HF_FILENAME = "EUPE-ViT-S.pt"

VISION_BACKBONE_ALIASES = {
    "dinov3": "vit_small_patch16_dinov3.lvd1689m",
    "dinov3_vits16": "vit_small_patch16_dinov3.lvd1689m",
    "invar": "invar",
    "eupe": "eupe_vits16",
    "eupe_vits16": "eupe_vits16",
    "eupe-vit-s/16": "eupe_vits16",
    "eupe-vit-s16": "eupe_vits16",
}


def resolve_vision_backbone_name(name: str) -> str:
    return VISION_BACKBONE_ALIASES.get(name.strip().lower(), name.strip())


@dataclass
class DiffusionPolicyConfig:
    # Horizon & I/O dimensions
    obs_horizon: int = 2
    pred_horizon: int = 40
    num_cameras: int = 2
    img_size: int = 224
    proprio_dim: int = (
        14  # e.g., 7 joint positions + 7 joint velocities (+ optional gripper)
    )
    action_dim: int = (
        8  # VAE latent_dim (8) or flattened Cartesian tether points (36), +1 if predict_gripper
    )
    target_space: Literal["latent", "cartesian"] = "latent"
    predict_gripper: bool = False
    include_gripper_proprio: bool = False
    gripper_clip_min: float = 0.0
    gripper_clip_max: float = 0.2

    # Vision encoder (DINOv3)
    vision_backbone: str = "vit_small_patch16_dinov3.lvd1689m"
    pretrained_vision: bool = True
    freeze_vision: bool = True
    unfreeze_last_blocks: int = 0
    vision_proj_dim: int = 256
    num_spatial_queries: int = 4

    # Proprioception & conditioning
    proprio_proj_dim: int = 128
    obs_cond_dim: int = 512

    # 1D Conditional UNet
    down_dims: tuple[int, ...] = (256, 512, 1024)
    kernel_size: int = 5
    n_groups: int = 8
    diffusion_step_embed_dim: int = 128

    # Diffusion process
    num_train_timesteps: int = 100
    num_inference_steps: int = 16
    prediction_type: Literal["epsilon", "sample"] = "epsilon"
    clip_sample_range: float = 1.5


class SinusoidalPosEmb(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.dim = dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        half_dim = self.dim // 2
        scale = math.log(10000.0) / max(1, half_dim - 1)
        freqs = torch.exp(
            torch.arange(half_dim, device=x.device, dtype=torch.float32) * -scale
        )
        args = x.float().unsqueeze(-1) * freqs.unsqueeze(0)
        return torch.cat([args.sin(), args.cos()], dim=-1)


class Conv1dBlock(nn.Module):
    def __init__(
        self, in_ch: int, out_ch: int, kernel_size: int, n_groups: int = 8
    ) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv1d(in_ch, out_ch, kernel_size, padding=kernel_size // 2),
            nn.GroupNorm(min(n_groups, out_ch), out_ch),
            nn.Mish(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class ConditionalResidualBlock1D(nn.Module):
    """1D Residual block with FiLM (scale & bias) conditioning."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        cond_dim: int,
        kernel_size: int = 5,
        n_groups: int = 8,
    ) -> None:
        super().__init__()
        self.conv1 = Conv1dBlock(
            in_channels, out_channels, kernel_size, n_groups=n_groups
        )
        self.conv2 = Conv1dBlock(
            out_channels, out_channels, kernel_size, n_groups=n_groups
        )
        self.cond_encoder = nn.Sequential(
            nn.Mish(),
            nn.Linear(cond_dim, out_channels * 2),
        )
        self.residual_conv = (
            nn.Conv1d(in_channels, out_channels, 1)
            if in_channels != out_channels
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        h = self.conv1(x)
        scale, bias = self.cond_encoder(cond).chunk(2, dim=-1)
        h = h * (1.0 + scale.unsqueeze(-1)) + bias.unsqueeze(-1)
        h = self.conv2(h)
        return h + self.residual_conv(x)


class ConditionalUnet1D(nn.Module):
    """1D Conditional UNet for trajectory denoising over length T_p (e.g. 40)."""

    def __init__(
        self,
        input_dim: int,
        global_cond_dim: int,
        diffusion_step_embed_dim: int = 128,
        down_dims: tuple[int, ...] = (256, 512, 1024),
        kernel_size: int = 5,
        n_groups: int = 8,
    ) -> None:
        super().__init__()
        all_dims = [input_dim, *down_dims]
        cond_dim = diffusion_step_embed_dim + global_cond_dim

        self.diffusion_step_encoder = nn.Sequential(
            SinusoidalPosEmb(diffusion_step_embed_dim),
            nn.Linear(diffusion_step_embed_dim, diffusion_step_embed_dim * 4),
            nn.Mish(),
            nn.Linear(diffusion_step_embed_dim * 4, diffusion_step_embed_dim),
        )

        in_out = list(zip(all_dims[:-1], all_dims[1:]))
        self.down_modules = nn.ModuleList()
        for idx, (dim_in, dim_out) in enumerate(in_out):
            is_last = idx == len(in_out) - 1
            self.down_modules.append(
                nn.ModuleList(
                    [
                        ConditionalResidualBlock1D(
                            dim_in, dim_out, cond_dim, kernel_size, n_groups
                        ),
                        ConditionalResidualBlock1D(
                            dim_out, dim_out, cond_dim, kernel_size, n_groups
                        ),
                        (
                            nn.Conv1d(dim_out, dim_out, 3, stride=2, padding=1)
                            if not is_last
                            else nn.Identity()
                        ),
                    ]
                )
            )

        mid_dim = down_dims[-1]
        self.mid_modules = nn.ModuleList(
            [
                ConditionalResidualBlock1D(
                    mid_dim, mid_dim, cond_dim, kernel_size, n_groups
                ),
                ConditionalResidualBlock1D(
                    mid_dim, mid_dim, cond_dim, kernel_size, n_groups
                ),
            ]
        )

        self.up_modules = nn.ModuleList()
        for dim_high, dim_low in zip(reversed(down_dims[1:]), reversed(down_dims[:-1])):
            self.up_modules.append(
                nn.ModuleList(
                    [
                        nn.ConvTranspose1d(dim_high, dim_low, 4, stride=2, padding=1),
                        ConditionalResidualBlock1D(
                            dim_low * 2, dim_low, cond_dim, kernel_size, n_groups
                        ),
                        ConditionalResidualBlock1D(
                            dim_low, dim_low, cond_dim, kernel_size, n_groups
                        ),
                    ]
                )
            )

        self.final_conv = nn.Sequential(
            Conv1dBlock(down_dims[0], down_dims[0], kernel_size, n_groups=n_groups),
            nn.Conv1d(down_dims[0], input_dim, 1),
        )

    def forward(
        self,
        sample: torch.Tensor,
        timestep: torch.Tensor,
        global_cond: torch.Tensor,
    ) -> torch.Tensor:
        """Denoise trajectory sample (B, T_p, action_dim) conditioned on timestep and global_cond."""
        x = sample.transpose(1, 2)  # (B, action_dim, T_p)
        t_emb = self.diffusion_step_encoder(timestep)
        cond = torch.cat([t_emb, global_cond], dim=-1)

        skips: list[torch.Tensor] = []
        last_down = len(self.down_modules) - 1
        for idx, (resnet1, resnet2, downsample) in enumerate(self.down_modules):
            x = resnet1(x, cond)
            x = resnet2(x, cond)
            if idx != last_down:
                skips.append(x)
            x = downsample(x)

        for mid_block in self.mid_modules:
            x = mid_block(x, cond)

        for upsample, resnet1, resnet2 in self.up_modules:
            x = upsample(x)
            skip = skips.pop()
            if x.shape[-1] != skip.shape[-1]:
                x = F.interpolate(
                    x, size=skip.shape[-1], mode="linear", align_corners=False
                )
            x = torch.cat([x, skip], dim=1)
            x = resnet1(x, cond)
            x = resnet2(x, cond)

        x = self.final_conv(x)
        return x.transpose(1, 2)


class DINOv3VisionEncoder(nn.Module):
    """Multi-backbone ViT vision encoder (DINOv3 / INVAR / EUPE-ViT-S/16 / any timm ViT)
    with multi-query spatial attention pooling over patch tokens + CLS token."""

    def __init__(
        self,
        model_name: str = "vit_small_patch16_dinov3.lvd1689m",
        *,
        pretrained: bool = True,
        freeze: bool = True,
        unfreeze_last_blocks: int = 0,
        proj_dim: int = 256,
        num_cameras: int = 2,
        num_spatial_queries: int = 4,
    ) -> None:
        super().__init__()
        resolved = resolve_vision_backbone_name(model_name)
        self.model_name = resolved
        self.freeze = freeze
        self.unfreeze_last_blocks = unfreeze_last_blocks
        self._is_eupe = resolved == "eupe_vits16"

        if resolved == "eupe_vits16":
            if pretrained:
                try:
                    from huggingface_hub import hf_hub_download
                except ImportError as exc:
                    raise ImportError(
                        "huggingface_hub is required to download pretrained "
                        "EUPE-ViT-S/16 weights."
                    ) from exc
                weights_path = hf_hub_download(
                    EUPE_VITS16_HF_REPO, EUPE_VITS16_HF_FILENAME
                )
                self.backbone = torch.hub.load(
                    "facebookresearch/eupe",
                    "eupe_vits16",
                    weights=weights_path,
                    trust_repo=True,
                )
            else:
                self.backbone = torch.hub.load(
                    "facebookresearch/eupe",
                    "eupe_vits16",
                    pretrained=False,
                    trust_repo=True,
                )
            self.embed_dim: int = int(self.backbone.embed_dim)
            self.num_prefix_tokens: int = 1 + int(
                getattr(self.backbone, "n_storage_tokens", 4)
            )
            img_mean = (0.485, 0.456, 0.406)
            img_std = (0.229, 0.224, 0.225)
        else:
            try:
                import timm
            except ImportError as exc:
                raise ImportError(
                    "timm>=1.0.20 is required for DINOv3VisionEncoder. "
                    "Install it with: pip3 install 'timm>=1.0.20'"
                ) from exc

            if resolved == "invar":
                self.backbone = timm.create_model(
                    "vit_small_plus_patch16_dinov3",
                    pretrained=False,
                    num_classes=0,
                    dynamic_img_size=True,
                )
                if pretrained:
                    try:
                        from huggingface_hub import hf_hub_download
                    except ImportError as exc:
                        raise ImportError(
                            "huggingface_hub is required to download pretrained "
                            "INVAR weights."
                        ) from exc
                    ckpt_path = hf_hub_download(INVAR_HF_REPO, INVAR_HF_FILENAME)
                    sd = torch.load(ckpt_path, map_location="cpu", weights_only=False)
                    self.backbone.load_state_dict(sd["backbone"])
                self.embed_dim = self.backbone.num_features
                self.num_prefix_tokens = getattr(self.backbone, "num_prefix_tokens", 5)
                img_mean = (0.485, 0.456, 0.406)
                img_std = (0.229, 0.224, 0.225)
            else:
                self.backbone = timm.create_model(
                    resolved,
                    pretrained=pretrained,
                    num_classes=0,
                    dynamic_img_size=True,
                )
                self.embed_dim = self.backbone.num_features
                self.num_prefix_tokens = getattr(self.backbone, "num_prefix_tokens", 1)
                data_cfg = timm.data.resolve_model_data_config(self.backbone)
                img_mean = data_cfg["mean"]
                img_std = data_cfg["std"]

        mean = torch.tensor(img_mean, dtype=torch.float32).view(1, 3, 1, 1)
        std = torch.tensor(img_std, dtype=torch.float32).view(1, 3, 1, 1)
        self.register_buffer("img_mean", mean)
        self.register_buffer("img_std", std)

        if freeze:
            for p in self.backbone.parameters():
                p.requires_grad = False
            if unfreeze_last_blocks > 0 and hasattr(self.backbone, "blocks"):
                for block in self.backbone.blocks[-unfreeze_last_blocks:]:
                    for p in block.parameters():
                        p.requires_grad = True
                if hasattr(self.backbone, "norm"):
                    for p in self.backbone.norm.parameters():
                        p.requires_grad = True

        # Multi-query cross-attention pooling over spatial patch tokens preserves 2D geometry
        self.spatial_queries = nn.Parameter(
            torch.randn(1, num_spatial_queries, self.embed_dim) * 0.02
        )
        self.pool_attn = nn.MultiheadAttention(
            embed_dim=self.embed_dim,
            num_heads=max(1, self.embed_dim // 64),
            batch_first=True,
        )
        self.pool_norm = nn.LayerNorm(self.embed_dim)

        # Combine CLS token + spatial query tokens -> proj_dim
        self.cam_embed = nn.Embedding(num_cameras, proj_dim)
        self.proj = nn.Sequential(
            nn.Linear(self.embed_dim * (num_spatial_queries + 1), proj_dim),
            nn.LayerNorm(proj_dim),
            nn.Mish(),
            nn.Linear(proj_dim, proj_dim),
            nn.LayerNorm(proj_dim),
        )

    def train(self, mode: bool = True) -> DINOv3VisionEncoder:
        super().train(mode)
        if self.freeze and self.unfreeze_last_blocks == 0:
            self.backbone.eval()
        return self

    def _extract_cls_and_patches(
        self, flat: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self._is_eupe:
            feats = self.backbone.forward_features(flat)
            cls_tok = feats["x_norm_clstoken"].unsqueeze(1)  # (N, 1, D)
            patch_toks = feats["x_norm_patchtokens"]  # (N, P, D)
            return cls_tok, patch_toks
        tokens = self.backbone.forward_features(flat)
        return tokens[:, 0:1, :], tokens[:, self.num_prefix_tokens :, :]

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """Encode (B, T_o, num_cameras, 3, H, W) images in [0, 1] -> (B, T_o, num_cameras * proj_dim)."""
        b, t_o, n_cam, c, h, w = images.shape
        flat = images.reshape(b * t_o * n_cam, c, h, w)
        flat = (flat - self.img_mean) / self.img_std

        if self.freeze and self.unfreeze_last_blocks == 0:
            with torch.no_grad():
                cls_tok, patch_toks = self._extract_cls_and_patches(flat)
        else:
            cls_tok, patch_toks = self._extract_cls_and_patches(flat)

        queries = self.spatial_queries.expand(flat.shape[0], -1, -1)
        pooled, _ = self.pool_attn(queries, patch_toks, patch_toks, need_weights=False)
        pooled = self.pool_norm(pooled + queries)

        combined = torch.cat([cls_tok, pooled], dim=1).reshape(flat.shape[0], -1)
        cam_feats = self.proj(combined).reshape(b, t_o, n_cam, -1)

        cam_ids = torch.arange(n_cam, device=images.device)
        cam_feats = cam_feats + self.cam_embed(cam_ids).view(1, 1, n_cam, -1)
        return cam_feats.reshape(b, t_o, -1)


class CosineDiffusionScheduler:
    """Squared-cosine DDPM noise schedule with DDPM training & DDIM sampling."""

    def __init__(
        self,
        num_train_timesteps: int = 100,
        prediction_type: Literal["epsilon", "sample"] = "epsilon",
        clip_sample_range: float = 1.5,
        s: float = 0.008,
    ) -> None:
        self.num_train_timesteps = num_train_timesteps
        self.prediction_type = prediction_type
        self.clip_sample_range = clip_sample_range

        steps = num_train_timesteps + 1
        t = (
            torch.linspace(0, num_train_timesteps, steps, dtype=torch.float64)
            / num_train_timesteps
        )
        alphas_cumprod = torch.cos(((t + s) / (1.0 + s)) * math.pi * 0.5) ** 2
        alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
        betas = 1.0 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
        betas = betas.clamp(1e-4, 0.999)

        self.betas = betas.float()
        self.alphas = 1.0 - self.betas
        self.alphas_cumprod = torch.cumprod(self.alphas, dim=0)
        self.sqrt_alphas_cumprod = torch.sqrt(self.alphas_cumprod)
        self.sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - self.alphas_cumprod)

    def add_noise(
        self,
        original_samples: torch.Tensor,
        noise: torch.Tensor,
        timesteps: torch.Tensor,
    ) -> torch.Tensor:
        device = original_samples.device
        sqrt_a = self.sqrt_alphas_cumprod.to(device)[timesteps].view(-1, 1, 1)
        sqrt_oma = self.sqrt_one_minus_alphas_cumprod.to(device)[timesteps].view(
            -1, 1, 1
        )
        return sqrt_a * original_samples + sqrt_oma * noise

    @torch.no_grad()
    def ddim_sample(
        self,
        model_fn: Any,
        shape: tuple[int, ...],
        device: torch.device,
        *,
        num_inference_steps: int = 16,
        eta: float = 0.0,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Deterministic (eta=0) or stochastic DDIM reverse diffusion."""
        sample = torch.randn(shape, device=device, generator=generator)
        step_indices = torch.linspace(
            self.num_train_timesteps - 1,
            0,
            num_inference_steps,
            dtype=torch.long,
            device=device,
        )
        alphas_cumprod = self.alphas_cumprod.to(device)

        for i, t in enumerate(step_indices):
            t_batch = t.expand(shape[0])
            model_out = model_fn(sample, t_batch)

            alpha_bar_t = alphas_cumprod[t]
            sqrt_alpha_bar_t = torch.sqrt(alpha_bar_t)
            sqrt_one_minus_t = torch.sqrt(1.0 - alpha_bar_t)

            if self.prediction_type == "epsilon":
                pred_x0 = (sample - sqrt_one_minus_t * model_out) / sqrt_alpha_bar_t
                pred_eps = model_out
            else:
                pred_x0 = model_out
                pred_eps = (sample - sqrt_alpha_bar_t * pred_x0) / sqrt_one_minus_t

            if self.clip_sample_range > 0:
                pred_x0 = pred_x0.clamp(-self.clip_sample_range, self.clip_sample_range)

            if i == len(step_indices) - 1:
                sample = pred_x0
                break

            t_prev = step_indices[i + 1]
            alpha_bar_prev = alphas_cumprod[t_prev]
            sigma = eta * torch.sqrt(
                ((1.0 - alpha_bar_prev) / (1.0 - alpha_bar_t))
                * (1.0 - alpha_bar_t / alpha_bar_prev)
            )
            dir_xt = (
                torch.sqrt((1.0 - alpha_bar_prev - sigma**2).clamp_min(0.0)) * pred_eps
            )
            if eta > 0:
                noise = torch.randn(shape, device=device, generator=generator)
            else:
                noise = 0.0
            sample = torch.sqrt(alpha_bar_prev) * pred_x0 + dir_xt + sigma * noise

        return sample


class EMAModel:
    """Exponential Moving Average of model parameters (Diffusion Policy power-law warmup)."""

    def __init__(
        self,
        model: nn.Module,
        *,
        inv_gamma: float = 1.0,
        power: float = 0.75,
        max_decay: float = 0.9999,
    ) -> None:
        self.averaged_model = copy.deepcopy(model).eval()
        for p in self.averaged_model.parameters():
            p.requires_grad = False
        self.inv_gamma = inv_gamma
        self.power = power
        self.max_decay = max_decay
        self.step_count = 0

    def get_decay(self) -> float:
        step = self.step_count + 1
        value = 1.0 - (1.0 + step / self.inv_gamma) ** (-self.power)
        return max(0.0, min(self.max_decay, value))

    @torch.no_grad()
    def step(self, model: nn.Module) -> None:
        decay = self.get_decay()
        self.step_count += 1
        for ema_p, p in zip(self.averaged_model.parameters(), model.parameters()):
            if p.requires_grad:
                ema_p.data.mul_(decay).add_(p.data, alpha=1.0 - decay)
            else:
                ema_p.data.copy_(p.data)
        for ema_b, b in zip(self.averaged_model.buffers(), model.buffers()):
            ema_b.data.copy_(b.data)


class HumanPoseDiffusionPolicy(nn.Module):
    """End-to-end Diffusion Policy: (2 cameras, Franka joint states) -> 40 future VAE latents."""

    def __init__(self, config: DiffusionPolicyConfig) -> None:
        super().__init__()
        self.config = config

        # Normalization buffers (fit on train split)
        self.register_buffer("proprio_mean", torch.zeros(config.proprio_dim))
        self.register_buffer("proprio_std", torch.ones(config.proprio_dim))
        self.register_buffer("action_mean", torch.zeros(config.action_dim))
        self.register_buffer("action_std", torch.ones(config.action_dim))

        self.vision_encoder = DINOv3VisionEncoder(
            config.vision_backbone,
            pretrained=config.pretrained_vision,
            freeze=config.freeze_vision,
            unfreeze_last_blocks=config.unfreeze_last_blocks,
            proj_dim=config.vision_proj_dim,
            num_cameras=config.num_cameras,
            num_spatial_queries=config.num_spatial_queries,
        )

        self.proprio_encoder = nn.Sequential(
            nn.Linear(config.proprio_dim, config.proprio_proj_dim),
            nn.LayerNorm(config.proprio_proj_dim),
            nn.Mish(),
            nn.Linear(config.proprio_proj_dim, config.proprio_proj_dim),
            nn.LayerNorm(config.proprio_proj_dim),
        )

        per_step_dim = (
            config.num_cameras * config.vision_proj_dim + config.proprio_proj_dim
        )
        self.obs_proj = nn.Sequential(
            nn.Linear(config.obs_horizon * per_step_dim, config.obs_cond_dim),
            nn.LayerNorm(config.obs_cond_dim),
            nn.Mish(),
            nn.Linear(config.obs_cond_dim, config.obs_cond_dim),
            nn.LayerNorm(config.obs_cond_dim),
        )

        self.unet = ConditionalUnet1D(
            input_dim=config.action_dim,
            global_cond_dim=config.obs_cond_dim,
            diffusion_step_embed_dim=config.diffusion_step_embed_dim,
            down_dims=config.down_dims,
            kernel_size=config.kernel_size,
            n_groups=config.n_groups,
        )

        self.scheduler = CosineDiffusionScheduler(
            num_train_timesteps=config.num_train_timesteps,
            prediction_type=config.prediction_type,
            clip_sample_range=config.clip_sample_range,
        )

    def set_normalization(
        self,
        proprio_mean: torch.Tensor,
        proprio_std: torch.Tensor,
        action_mean: torch.Tensor,
        action_std: torch.Tensor,
    ) -> None:
        self.proprio_mean.copy_(proprio_mean)
        self.proprio_std.copy_(proprio_std.clamp_min(1e-6))
        self.action_mean.copy_(action_mean)
        self.action_std.copy_(action_std.clamp_min(1e-6))

    def normalize_action(self, action: torch.Tensor) -> torch.Tensor:
        # Scale z-scored latents by 1/3 so ~99.7% lie inside [-1, 1] for cosine diffusion
        return (action - self.action_mean) / (self.action_std.clamp_min(1e-6) * 3.0)

    def unnormalize_action(self, norm_action: torch.Tensor) -> torch.Tensor:
        return norm_action * (self.action_std * 3.0) + self.action_mean

    def encode_obs(self, images: torch.Tensor, proprio: torch.Tensor) -> torch.Tensor:
        """Encode images (B, T_o, 2, 3, H, W) and proprio (B, T_o, proprio_dim) -> (B, obs_cond_dim)."""
        vis_feat = self.vision_encoder(images)  # (B, T_o, 2 * vision_proj_dim)
        prop_norm = (proprio - self.proprio_mean) / self.proprio_std.clamp_min(1e-6)
        prop_feat = self.proprio_encoder(prop_norm)  # (B, T_o, proprio_proj_dim)
        step_feat = torch.cat([vis_feat, prop_feat], dim=-1)  # (B, T_o, per_step_dim)
        return self.obs_proj(step_feat.reshape(images.shape[0], -1))

    def compute_loss(
        self,
        images: torch.Tensor,
        proprio: torch.Tensor,
        future_latents: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """DDPM training step."""
        b = images.shape[0]
        device = images.device
        global_cond = self.encode_obs(images, proprio)
        target_norm = self.normalize_action(future_latents)

        noise = torch.randn_like(target_norm)
        timesteps = torch.randint(
            0, self.config.num_train_timesteps, (b,), device=device, dtype=torch.long
        )
        noisy_actions = self.scheduler.add_noise(target_norm, noise, timesteps)
        pred = self.unet(noisy_actions, timesteps, global_cond)

        target = noise if self.config.prediction_type == "epsilon" else target_norm
        loss = F.mse_loss(pred, target)
        with torch.no_grad():
            l1 = F.l1_loss(pred, target)
        return {"loss": loss, "noise_mse": loss, "noise_l1": l1}

    @torch.no_grad()
    def predict_action(
        self,
        images: torch.Tensor,
        proprio: torch.Tensor,
        *,
        num_inference_steps: int | None = None,
        eta: float = 0.0,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Sample (B, pred_horizon=40, action_dim) future human pose VAE latents via DDIM."""
        b = images.shape[0]
        global_cond = self.encode_obs(images, proprio)
        steps = num_inference_steps or self.config.num_inference_steps
        mark_cg = (
            images.is_cuda
            and hasattr(torch, "compiler")
            and hasattr(torch.compiler, "cudagraph_mark_step_begin")
        )

        def _unet_step(x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
            if mark_cg:
                torch.compiler.cudagraph_mark_step_begin()
            return self.unet(x, t, global_cond)

        norm_pred = self.scheduler.ddim_sample(
            _unet_step,
            shape=(b, self.config.pred_horizon, self.config.action_dim),
            device=images.device,
            num_inference_steps=steps,
            eta=eta,
            generator=generator,
        )
        return self.unnormalize_action(norm_pred)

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
        pretrained_vision: bool = False,
    ) -> HumanPoseDiffusionPolicy:
        ckpt = torch.load(path, map_location=map_location, weights_only=True)
        cfg_dict = dict(ckpt["config"])
        cfg_dict["down_dims"] = tuple(cfg_dict["down_dims"])
        cfg_dict["pretrained_vision"] = pretrained_vision
        policy = cls(DiffusionPolicyConfig(**cfg_dict)).to(map_location)
        policy.load_state_dict(ckpt["state_dict"])
        return policy

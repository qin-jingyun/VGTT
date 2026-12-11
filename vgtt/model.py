"""VGTT multi-view token transmission and geometry prediction."""

from collections.abc import Mapping
from pathlib import Path
from zipfile import is_zipfile

import torch
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint
from vggt.heads.camera_head import CameraHead
from vggt.heads.dpt_head import DPTHead
from vggt.models.aggregator import Aggregator

from .codec import VGTTCodec

FEATURE_LAYERS = (4, 11, 17, 23)


class VGTT(nn.Module):
    """Transmit two VGGT anchors and predict geometry from four recovered layers."""

    def __init__(
        self,
        bottleneck_dim: int = 512,
        num_layers: int = 4,
        num_heads: int = 8,
        channel_type: str = "awgn",
    ):
        super().__init__()
        self.aggregator = Aggregator(cached_layer_indices=FEATURE_LAYERS)
        self.camera_head = CameraHead(dim_in=2048)
        self.depth_head = DPTHead(
            dim_in=2048, output_dim=2, activation="exp", conf_activation="expp1"
        )
        self.point_head = DPTHead(
            dim_in=2048, output_dim=4, activation="inv_log", conf_activation="expp1"
        )
        self.codec = VGTTCodec(
            feature_dim=2048,
            bottleneck_dim=bottleneck_dim,
            patch_size=14,
            num_layers=num_layers,
            num_heads=num_heads,
            channel_type=channel_type,
        )
        self.set_stage(1)

    def load_vggt_pretrained(self, path: str | Path, *, assign: bool = False) -> None:
        """Load the inherited weights. Use assign=True on CPU before building the optimizer."""
        path = Path(path)
        if path.suffix == ".safetensors":
            from safetensors.torch import load_file

            state = load_file(str(path), device="cpu")
        else:
            state = torch.load(path, map_location="cpu", weights_only=True, mmap=is_zipfile(path))
        if not isinstance(state, Mapping):
            raise ValueError("Expected a VGGT state dictionary.")
        for key in ("model", "state_dict"):
            if isinstance(state.get(key), Mapping):
                state = state[key]
                break

        pretrained = nn.ModuleDict({
            "aggregator": self.aggregator,
            "camera_head": self.camera_head,
            "depth_head": self.depth_head,
            "point_head": self.point_head,
        })
        # The official VGGT checkpoint additionally contains a point-tracking head.
        weights = {k: v for k, v in state.items() if not k.startswith("track_head.")}
        pretrained.load_state_dict(weights, strict=True, assign=assign)

    def set_stage(self, stage: int) -> None:
        """Select the trainable modules before constructing the stage optimizer."""
        if stage not in (1, 2):
            raise ValueError("stage must be 1 or 2")
        self.stage = stage
        self.aggregator.requires_grad_(False)
        if stage == 2:
            for blocks in (self.aggregator.frame_blocks, self.aggregator.global_blocks):
                blocks[18:].requires_grad_(True)
        for head in (self.camera_head, self.depth_head, self.point_head):
            head.requires_grad_(stage == 2)
        self.codec.requires_grad_(True)
        self.train(self.training)

    def train(self, mode: bool = True):
        super().train(mode)
        if mode:
            if self.stage == 1:
                self.aggregator.eval()
                for head in (self.camera_head, self.depth_head, self.point_head):
                    head.eval()
            else:
                self.aggregator.patch_embed.eval()
                for blocks in (self.aggregator.frame_blocks, self.aggregator.global_blocks):
                    blocks[:18].eval()
        return self

    def forward(
        self,
        images: Tensor,
        snr_db: float,
        cbr: float,
        sampled_alpha: float | None = None,
    ) -> dict:
        """Process RGB views in [0, 1] with shape [batch, views, 3, height, width]."""
        if images.ndim != 5 or images.shape[2] != 3:
            raise ValueError("images must have shape [B, S, 3, H, W]")
        if min(images.shape[:2]) < 1 or not images.is_floating_point():
            raise ValueError("images must contain at least one scene and view in floating point")
        height, width = images.shape[-2:]
        patch = self.aggregator.patch_size
        if min(height, width) < patch or height % patch or width % patch:
            raise ValueError(f"Image height and width must be positive multiples of {patch}.")

        clean, patch_start = self.aggregator(images)
        recovered, channel = self.codec(
            clean[23], clean[11], snr_db, cbr, sampled_alpha, patch_start_idx=patch_start
        )
        # VGGT indexes its heads by absolute AA layer, including the camera token at layer 23.
        head_tokens = [None] * len(clean)
        for layer in FEATURE_LAYERS:
            head_tokens[layer] = recovered[layer].float()

        # DPT uses the RGB tensor's shape only. The receiver needs just the dimensions.
        image_layout = head_tokens[23].new_zeros(()).expand(images.shape)
        with torch.autocast(device_type=images.device.type, enabled=False):
            pose = self.camera_head(head_tokens)[-1]
            if self.training and torch.is_grad_enabled():
                depth, depth_conf = checkpoint(
                    self.depth_head, head_tokens, image_layout, patch_start, use_reentrant=False
                )
                points, points_conf = checkpoint(
                    self.point_head, head_tokens, image_layout, patch_start, use_reentrant=False
                )
            else:
                depth, depth_conf = self.depth_head(head_tokens, image_layout, patch_start)
                points, points_conf = self.point_head(head_tokens, image_layout, patch_start)

        return {
            "target_tokens": {layer: clean[layer].detach() for layer in FEATURE_LAYERS},
            "recovered_tokens": recovered,
            "pose_enc": pose,
            "depth": depth,
            "depth_conf": depth_conf,
            "world_points": points,
            "world_points_conf": points_conf,
            "channel": channel,
        }

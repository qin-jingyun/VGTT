"""The VGTT two-anchor joint source-channel codec."""

import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .channel import WirelessChannel


class TransformerBlock(nn.Module):
    """Pre-norm self-attention and feed-forward layers over the tokens of one view."""

    def __init__(self, dim: int, num_heads: int):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, num_heads, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, 2 * dim), nn.GELU(), nn.Linear(2 * dim, dim))

    def forward(self, tokens: Tensor) -> Tensor:
        normalized = self.norm1(tokens)
        attended, _ = self.attn(normalized, normalized, normalized, need_weights=False)
        tokens = tokens + attended
        return tokens + self.mlp(self.norm2(tokens))


def transformer_body(dim: int, num_heads: int, num_layers: int) -> nn.Sequential:
    return nn.Sequential(
        *(TransformerBlock(dim, num_heads) for _ in range(num_layers)),
        nn.LayerNorm(dim),
    )


class LARA(nn.Module):
    """Predict the deep anchor's share of the aggregate real-symbol budget."""

    alpha_min = 0.25
    alpha_max = 0.9375

    def __init__(self):
        super().__init__()
        self.policy = nn.Sequential(
            nn.Linear(2, 64), nn.ReLU(), nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 1),
            nn.Sigmoid(),
        )

    def forward(self, snr_db: float, cbr: float) -> Tensor:
        weight = self.policy[0].weight
        with torch.autocast(device_type=weight.device.type, enabled=False):
            condition = weight.new_tensor([[snr_db / 20.0, cbr]])
            ratio = self.policy(condition).reshape(())
            return self.alpha_min + (self.alpha_max - self.alpha_min) * ratio


class ChannelModNet(nn.Module):
    """A seven-stage SNR-conditioned gate for a single anchor at one end of the link."""

    def __init__(self, dim: int):
        super().__init__()
        hidden = math.ceil(1.5 * dim)
        self.input = nn.Linear(dim, hidden)
        self.gates = nn.ModuleList(
            nn.Sequential(
                nn.Linear(1, hidden), nn.ReLU(), nn.Linear(hidden, hidden),
                nn.ReLU(), nn.Linear(hidden, hidden), nn.Sigmoid(),
            )
            for _ in range(7)
        )
        self.layers = nn.ModuleList(nn.Linear(hidden, hidden) for _ in range(6))
        self.layers.append(nn.Linear(hidden, dim))

    def forward(self, tokens: Tensor, snr: Tensor) -> Tensor:
        hidden = self.input(tokens.detach())
        for gate, layer in zip(self.gates, self.layers):
            hidden = layer(hidden * gate(snr))
        return tokens * hidden.sigmoid()


class CLIS(nn.Module):
    """Infer the auxiliary features at layers 17 and 4 from their respective anchors."""

    def __init__(self, dim: int):
        super().__init__()
        self.deep = self._solver(dim)
        self.shallow = self._solver(dim)

    @staticmethod
    def _solver(dim: int) -> nn.Sequential:
        return nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, dim))

    def forward(self, z23: Tensor, z11: Tensor) -> dict[int, Tensor]:
        return {4: self.shallow(z11), 11: z11, 17: self.deep(z23), 23: z23}


class VGTTCodec(nn.Module):
    """Communicate AA layers 23 and 11 and recover the four layers read by the VGGT heads."""

    def __init__(
        self,
        feature_dim: int = 2048,
        bottleneck_dim: int = 512,
        patch_size: int = 14,
        num_layers: int = 4,
        num_heads: int = 8,
        channel_type: str = "awgn",
    ):
        super().__init__()
        if min(feature_dim, patch_size, num_layers, num_heads) <= 0:
            raise ValueError("feature_dim, patch_size, num_layers and num_heads must be positive")
        if bottleneck_dim < 2 or bottleneck_dim % num_heads:
            raise ValueError("bottleneck_dim must be at least two and divisible by num_heads")
        self.feature_dim = feature_dim
        self.bottleneck_dim = bottleneck_dim
        self.patch_size = patch_size
        self.lara = LARA()
        self.encoders = nn.ModuleDict({
            key: nn.Sequential(
                nn.Linear(feature_dim, bottleneck_dim),
                transformer_body(bottleneck_dim, num_heads, num_layers),
            )
            for key in ("deep", "shallow")
        })
        self.dlcm = nn.ModuleDict({key: ChannelModNet(bottleneck_dim) for key in self.encoders})
        self.channel = WirelessChannel(channel_type)
        self.dlcd = nn.ModuleDict({key: ChannelModNet(bottleneck_dim) for key in self.encoders})
        self.decoder = transformer_body(bottleneck_dim, num_heads, num_layers)
        self.output = nn.ModuleDict({
            key: nn.Linear(bottleneck_dim, feature_dim) for key in self.encoders
        })
        self.clis = CLIS(feature_dim)

    def _encode(self, anchor: Tensor, key: str, snr: Tensor) -> Tensor:
        tokens = self.encoders[key](anchor.flatten(0, 1))
        return self.dlcm[key](tokens, snr)

    def _decode(self, received: Tensor, key: str, snr: Tensor) -> Tensor:
        padded = F.pad(received, (0, self.bottleneck_dim - received.shape[-1]))
        hidden = self.dlcd[key](padded.flatten(0, 1), snr)
        return self.output[key](self.decoder(hidden)).unflatten(0, received.shape[:2])

    @staticmethod
    def _ramp(tokens: Tensor, boundary: Tensor, width: float) -> Tensor:
        # Equations (7) and (8) use the one-based coordinate k. At the paper's
        # rates every nonzero gain fits inside the rounded, transmitted prefix.
        positions = torch.arange(1, tokens.shape[-1] + 1, device=tokens.device, dtype=torch.float32)
        gains = ((boundary - positions) / width).clamp(0.0, 1.0)
        return tokens * gains.to(tokens.dtype)

    def forward(
        self,
        z23: Tensor,
        z11: Tensor,
        snr_db: float,
        cbr: float,
        sampled_alpha: float | None = None,
        patch_start_idx: int = 5,
    ) -> tuple[dict[int, Tensor], dict]:
        """Transmit two [B,S,P,2C] anchors at a patch-only complex-use/RGB-value ratio.

        A supplied sampled_alpha selects hard sampling mode. Otherwise LARA
        chooses the split, using its differentiable ramp during training.
        """
        if z23.shape != z11.shape or z23.ndim != 4 or z23.shape[-1] != self.feature_dim:
            raise ValueError("both anchors must have matching [B,S,P,feature_dim] shapes")
        batch, views, positions, _ = z23.shape
        if not 0 <= patch_start_idx < positions:
            raise ValueError("patch_start_idx must identify the first patch token")
        if not math.isfinite(cbr) or not math.isfinite(snr_db):
            raise ValueError("cbr and snr_db must be finite")
        rgb_per_patch = 3 * self.patch_size ** 2
        budget = round(2 * rgb_per_patch * cbr)
        if not 2 <= budget <= self.bottleneck_dim:
            raise ValueError(f"CBR {cbr} gives {budget} real symbols, expected 2..{self.bottleneck_dim}")

        if sampled_alpha is None:
            alpha = self.lara(snr_db, cbr)
        else:
            if not self.lara.alpha_min <= sampled_alpha <= self.lara.alpha_max:
                raise ValueError("sampled_alpha must fall in [0.25, 0.9375]")
            alpha = torch.tensor(sampled_alpha, dtype=torch.float32, device=z23.device)
        boundary = alpha * budget
        # Reserve one slot per anchor even for budgets below the paper's range.
        d23 = min(budget - 1, max(1, round(boundary.detach().item())))
        d11 = budget - d23

        snr = z23.new_tensor([[snr_db]])
        deep = self._encode(z23, "deep", snr)[..., :d23]
        shallow = self._encode(z11, "shallow", snr)[..., :d11]
        if self.training and sampled_alpha is None:
            deep = self._ramp(deep, boundary, 0.08 * budget)
            shallow = self._ramp(shallow, budget - boundary, 0.08 * budget)

        payload = torch.cat((deep, shallow), dim=-1).unflatten(0, (batch, views))
        received = self.channel(payload, snr_db)
        deep_rx, shallow_rx = received.split((d23, d11), dim=-1)
        deep_hat = self._decode(deep_rx, "deep", snr)
        shallow_hat = self._decode(shallow_rx, "shallow", snr)

        real_symbols = views * positions * (d23 + d11)
        uses = (real_symbols + 1) // 2
        source_values = views * (positions - patch_start_idx) * rgb_per_patch
        diagnostics = {
            "alpha": alpha.detach(),
            "lara_active": sampled_alpha is None,
            "d23": d23,
            "d11": d11,
            "budget": budget,
            "target_cbr": cbr,
            "patch_cbr": budget / (2 * rgb_per_patch),
            "complex_uses_per_scene": uses,
            "actual_cbr": uses / source_values,
        }
        return self.clis(deep_hat, shallow_hat), diagnostics

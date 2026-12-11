"""Power-normalized wireless transmission of packed real-valued symbols."""

import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F


class WirelessChannel(nn.Module):
    """An AWGN or phase-compensated Rayleigh link, normalized per scene.

    The transmitter and receiver share the power-normalization scale. Each row
    of the batch is a separate codeword containing both anchors and all views.
    """

    def __init__(self, channel_type: str = "awgn"):
        super().__init__()
        if channel_type not in {"awgn", "rayleigh"}:
            raise ValueError("channel_type must be 'awgn' or 'rayleigh'")
        self.channel_type = channel_type

    def _propagate(self, iq: Tensor, snr_db: float) -> Tensor:
        """Apply the physical link to unit-power I/Q pairs with an identity backward pass."""
        sigma = 10.0 ** (-snr_db / 20.0) / math.sqrt(2.0)
        with torch.no_grad():
            distortion = torch.randn_like(iq) * sigma
            if self.channel_type == "rayleigh":
                # One amplitude gain per complex use, shared by its I and Q parts.
                quadratures = torch.randn_like(iq)
                gain = torch.linalg.vector_norm(quadratures, dim=-1, keepdim=True) / math.sqrt(2.0)
                distortion.add_(iq * (gain - 1.0))
        return iq + distortion

    def forward(self, symbols: Tensor, snr_db: float) -> Tensor:
        """Transmit [batch, ...] active symbols and return them in their original layout."""
        if not math.isfinite(snr_db):
            raise ValueError("snr_db must be finite")
        if symbols.ndim < 2 or symbols.numel() == 0:
            raise ValueError("symbols must contain at least one real symbol per scene")
        with torch.autocast(device_type=symbols.device.type, enabled=False):
            flat = symbols.float().flatten(start_dim=1)
            if flat.shape[1] % 2:
                flat = F.pad(flat, (0, 1))
            i, q = flat.chunk(2, dim=1)
            iq = torch.stack((i, q), dim=-1)
            power = iq.square().sum(dim=-1, keepdim=True).mean(dim=1, keepdim=True)
            scale = power.clamp_min(1e-12).sqrt()
            received = self._propagate(iq / scale, snr_db) * scale
            flat_rx = torch.cat(received.unbind(dim=-1), dim=1)
            return flat_rx[:, :symbols[0].numel()].reshape_as(symbols).to(symbols.dtype)

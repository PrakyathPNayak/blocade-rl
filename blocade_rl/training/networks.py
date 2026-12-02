"""Actor-critic networks with static action masking."""

from __future__ import annotations

from typing import Optional

import torch
from torch import nn
from torch.nn import functional as F

from ..core.constants import BOARD_SIZE, NUM_ACTIONS


class ResidualBlock(nn.Module):
    def __init__(self, channels: int, groups: int = 8):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.norm1 = nn.GroupNorm(groups, channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.norm2 = nn.GroupNorm(groups, channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.norm1(self.conv1(x)))
        h = self.norm2(self.conv2(h))
        return F.silu(x + h)


class PolicyValueNet(nn.Module):
    """Residual convolutional policy/value network.

    Input is ``(B, 11, 9, 9)``; output is unmasked policy logits
    ``(B, 140)`` and a value in ``[-1, 1]``.  Callers pass the boolean action
    mask to :meth:`forward` (or use :meth:`masked_logits`) so illegal actions
    never receive probability mass.
    """

    def __init__(
        self,
        in_channels: int = 11,
        channels: int = 64,
        blocks: int = 4,
        action_dim: int = NUM_ACTIONS,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.channels = channels
        self.blocks = blocks
        self.action_dim = action_dim

        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, channels, 3, padding=1, bias=False),
            nn.GroupNorm(8, channels),
            nn.SiLU(),
        )
        self.trunk = nn.Sequential(*(ResidualBlock(channels) for _ in range(blocks)))

        self.policy_conv = nn.Conv2d(channels, 32, 1)
        self.policy_fc = nn.Linear(32 * BOARD_SIZE * BOARD_SIZE, action_dim)
        self.value_conv = nn.Conv2d(channels, 32, 1)
        self.value_fc1 = nn.Linear(32 * BOARD_SIZE * BOARD_SIZE, 128)
        self.value_fc2 = nn.Linear(128, 1)

        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, nonlinearity="relu")
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Linear):
                nn.init.orthogonal_(module.weight, gain=0.01 if module.out_features == 1 else 1.0)
                nn.init.zeros_(module.bias)

    def forward(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.trunk(self.stem(x))

        p = F.silu(self.policy_conv(h)).flatten(1)
        logits = self.policy_fc(p)
        if mask is not None:
            if mask.dtype != torch.bool:
                mask = mask.bool()
            logits = logits.masked_fill(~mask, -1.0e9)

        v = F.silu(self.value_conv(h)).flatten(1)
        value = torch.tanh(self.value_fc2(F.silu(self.value_fc1(v)))).squeeze(-1)
        return logits, value

    def masked_logits(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        logits, _ = self.forward(x, mask)
        return logits

    def initial_state_dict(self) -> dict:  # pragma: no cover - convenience
        return self.state_dict()


__all__ = ["PolicyValueNet", "ResidualBlock"]

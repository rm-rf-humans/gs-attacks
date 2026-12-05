from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


class WatermarkDecoder(nn.Module):
    name = "base"

    def __init__(self, bits: int = 32, input_size: int = 128):
        super().__init__()
        self.bits, self.input_size = bits, input_size

    def prepare(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[-1] != self.input_size or x.shape[-2] != self.input_size:
            x = F.interpolate(x, size=(self.input_size, self.input_size), mode="bilinear",
                              antialias=True, align_corners=False)
        return x * 2 - 1

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self._logits(self.prepare(x))

    def probs(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self(x))

    def _logits(self, x: torch.Tensor) -> torch.Tensor:  # pragma: no cover - abstract
        raise NotImplementedError

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

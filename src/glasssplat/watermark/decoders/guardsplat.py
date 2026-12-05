from __future__ import annotations

from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from glasssplat.watermark.decoders.base import WatermarkDecoder

CLIP_VERSION = "ViT-B/32"
CLIP_IMAGE_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_IMAGE_STD = (0.26862954, 0.26130258, 0.27577711)


class GuardSplatDecoder(WatermarkDecoder):
    name = "guardsplat"
    learned_prefix = "msg_decoder."

    def __init__(self, bits: int = 32, input_size: int = 224, **_):
        super().__init__(bits, input_size)
        import clip   # openai/CLIP; only needed for this decoder
        model = clip.load(CLIP_VERSION, device="cpu")[0].float().eval()
        self.clip_visual = model.visual
        for p in self.clip_visual.parameters():
            p.requires_grad_(False)
        self.msg_decoder = nn.Sequential(nn.Linear(512, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(),
                                         nn.Linear(256, bits))
        self.register_buffer("mean", torch.tensor(CLIP_IMAGE_MEAN)[None, :, None, None], persistent=False)
        self.register_buffer("std", torch.tensor(CLIP_IMAGE_STD)[None, :, None, None], persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[-2:] != (224, 224):
            x = F.interpolate(x, size=(224, 224), mode="bilinear", align_corners=True, antialias=True)
        x = (x - self.mean) / self.std
        f = self.clip_visual(x).float()
        return self.msg_decoder(f / f.norm(dim=1, keepdim=True))

    def train(self, mode: bool = True):
        super().train(mode)
        self.clip_visual.eval()
        return self

    def learned_state_dict(self) -> dict[str, torch.Tensor]:
        return {k: v for k, v in self.state_dict().items() if k.startswith(self.learned_prefix)}

    @classmethod
    def from_official(cls, pkl: str | Path) -> tuple["GuardSplatDecoder", dict]:
        sd = torch.load(pkl, map_location="cpu", weights_only=True)
        weights = {k: v for k, v in sd.pop("model").items() if k.startswith(cls.learned_prefix)}
        dec = cls(bits=weights["msg_decoder.4.weight"].shape[0])
        dec.load_state_dict(weights, strict=False)
        return dec.eval(), sd

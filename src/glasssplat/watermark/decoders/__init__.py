from __future__ import annotations

from glasssplat.watermark.decoders.base import WatermarkDecoder
from glasssplat.watermark.decoders.cnn import CNNDecoder
from glasssplat.watermark.decoders.guardsplat import GuardSplatDecoder
from glasssplat.watermark.decoders.spread_spectrum import SpreadSpectrumDecoder
from glasssplat.watermark.decoders.vit import ViTDecoder

DECODERS: dict[str, type[WatermarkDecoder]] = {
    "spread_spectrum": SpreadSpectrumDecoder,
    "cnn": CNNDecoder,
    "vit": ViTDecoder,
    "guardsplat": GuardSplatDecoder,
}


def build_decoder(name: str, **kwargs) -> WatermarkDecoder:
    if name not in DECODERS:
        raise KeyError(f"unknown decoder {name!r}; choose from {sorted(DECODERS)}")
    return DECODERS[name](**kwargs)


__all__ = ["DECODERS", "build_decoder", "WatermarkDecoder"]

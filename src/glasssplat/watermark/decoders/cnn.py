from __future__ import annotations

from torch import nn

from glasssplat.watermark.decoders.base import WatermarkDecoder


def conv_bn_relu(cin: int, cout: int, stride: int = 1) -> nn.Sequential:
    return nn.Sequential(nn.Conv2d(cin, cout, 3, stride, 1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class CNNDecoder(WatermarkDecoder):
    name = "cnn"

    def __init__(self, bits: int = 32, input_size: int = 128, channels: int = 80, blocks: int = 7,
                 strides: tuple[int, ...] = (1, 2, 1, 2, 1, 2, 1)):
        super().__init__(bits, input_size)
        assert len(strides) == blocks
        cins = [3] + [channels] * (blocks - 1)
        couts = [channels] * (blocks - 1) + [bits]
        layers = [conv_bn_relu(ci, co, st) for ci, co, st in zip(cins, couts, strides)]
        self.features = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Linear(bits, bits)

    def _logits(self, x):
        return self.head(self.pool(self.features(x)).flatten(1))

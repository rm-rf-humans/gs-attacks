import pytest
import torch

from glasssplat.attacks.image_edits import IMAGE_EDITS
from glasssplat.metrics.image import psnr
from glasssplat.watermark.dct import block_dct, block_idct
from glasssplat.watermark.decoders import DECODERS, build_decoder
from glasssplat.watermark.decoders.spread_spectrum import SpreadSpectrumDecoder, SpreadSpectrumEmbedder
from glasssplat.watermark.distortions import DistortionLayer
from glasssplat.watermark.encoder import HiDDeNEncoder
from glasssplat.watermark.jpeg import jpeg


def test_dct_is_orthonormal_roundtrip():
    x = torch.rand(2, 1, 32, 32)
    assert torch.allclose(block_idct(block_dct(x)), x, atol=1e-5)


def test_jpeg_quality_ordering_and_gradient():
    torch.manual_seed(0)
    x = torch.nn.functional.avg_pool2d(torch.rand(2, 3, 64, 64), 4).repeat_interleave(4, -1).repeat_interleave(4, -2)
    p50 = float(psnr(jpeg(x, 50, False), x).mean())
    p90 = float(psnr(jpeg(x, 90, False), x).mean())
    assert p90 > p50 > 20
    x.requires_grad_()
    jpeg(x, 50, True).sum().backward()
    assert x.grad.abs().sum() > 0


def test_decoders_shapes_and_sizes():
    x = torch.rand(2, 3, 200, 200)
    sizes = {}
    for name in ("spread_spectrum", "cnn", "vit"):
        d = build_decoder(name)
        assert d(x).shape == (2, 32)
        sizes[name] = d.num_parameters()
    assert sizes["spread_spectrum"] < 2_000
    assert 0.2e6 < sizes["cnn"] < 0.4e6
    assert 2.5e6 < sizes["vit"] < 3.0e6


def test_spread_spectrum_roundtrip_without_training():
    dec = SpreadSpectrumDecoder()
    emb = SpreadSpectrumEmbedder(dec, alpha=0.05)
    x = torch.rand(8, 3, 128, 128) * 0.5 + 0.25
    m = torch.randint(0, 2, (8, 32)).float()
    acc = ((dec(emb(x, m)) > 0).float() == m).float().mean()
    assert acc > 0.95


def test_encoder_and_distortions_keep_shape_and_range():
    enc = HiDDeNEncoder()
    x = torch.rand(4, 3, 128, 128)
    xw = enc(x, torch.ones(4, 32))
    layer = DistortionLayer(seed=0).train()
    for _ in range(20):
        y = layer(xw)
        assert y.shape == x.shape and y.min() >= 0 and y.max() <= 1 + 1e-6
    for name, f in IMAGE_EDITS.items():
        assert f(x).shape == x.shape, name


def test_pattern_encoder_bounded_and_message_dependent():
    from glasssplat.watermark.encoder import PatternEncoder
    enc = PatternEncoder(strength=0.05)
    x = torch.full((2, 3, 128, 128), 0.5)
    m = torch.tensor([[0.0] * 32, [1.0] * 32])
    y = enc(x, m)
    assert (y - x).abs().max() <= 0.05 + 1e-6
    assert not torch.allclose(y[0], y[1])


def test_distortion_curriculum_zero_is_identity_for_geometric_ops():
    layer = DistortionLayer(seed=0).train()
    layer.strength = 0.0
    layer.cfg.p_identity = 0.0
    x = torch.rand(1, 3, 64, 64)
    for op in ["noise", "blur", "crop", "resize", "rotate", "jitter"]:
        layer.cfg.ops = [op]
        assert torch.allclose(layer(x), x, atol=1e-4), op


def test_stage1_ramp():
    from glasssplat.watermark.stage1 import ramp
    assert ramp(0, 100, 100) == 0.0 and ramp(150, 100, 100) == 0.5 and ramp(500, 100, 100) == 1.0


def test_guardsplat_decoder_matches_official_layout(tmp_path):
    pytest.importorskip("clip")
    from glasssplat.watermark.decoders.guardsplat import GuardSplatDecoder
    from glasssplat.watermark.stage1 import load_decoder, write_decoder
    mlp = torch.nn.Sequential(torch.nn.Linear(512, 256), torch.nn.GELU(), torch.nn.Linear(256, 256),
                              torch.nn.GELU(), torch.nn.Linear(256, 32))
    pkl = tmp_path / "CLIP-MsgDecoder-32.pkl"
    torch.save({"model": {f"msg_decoder.{k}": v for k, v in mlp.state_dict().items()}, "data": [], "b2t_maps": None}, pkl)
    dec, extra = GuardSplatDecoder.from_official(pkl)
    assert torch.equal(dec.msg_decoder[4].weight, mlp[4].weight) and "data" in extra
    write_decoder(dec, "guardsplat", {"bits": 32}, tmp_path / "decoder.pt")
    dec2 = load_decoder(tmp_path / "decoder.pt")
    x = torch.rand(2, 3, 100, 150)
    assert torch.allclose(dec(x), dec2(x), atol=1e-5)

"""``glasssplat train-decoder``: Stage-1 encoder-decoder training for approaches A/B/C."""

from __future__ import annotations

import time

from glasssplat.cli.common import base_parser, make_context
from glasssplat.utils.config import deep_merge
from glasssplat.utils.logging import RunLogger
from glasssplat.watermark.distortions import DistortionLayer, DistortionConfig
from glasssplat.watermark.stage1 import Stage1Config, evaluate_pair, save_decoder, train_stage1
from glasssplat.data.photos import CropDataset, scene_image_paths

import torch


def main(argv: list[str] | None = None) -> None:
    ap = base_parser(__doc__)
    ap.add_argument("--decoders", nargs="*", help="default: experiments.decoders")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args(argv)
    ctx = make_context(args)
    s1 = ctx.cfg.get("stage1", {})
    names = args.decoders or ctx.cfg["experiments"]["decoders"]
    for name in names:
        if ctx.decoder_path(name).exists() and not args.force:
            print(f"[train-decoder] {name}: exists, skipping")
            continue
        if name == "guardsplat":
            print("[train-decoder] guardsplat: import it with `glasssplat import-official --decoder-pkl ...`")
            continue
        merged = deep_merge(s1.get("common", {}), s1.get(name, {}) or {})
        cfg = Stage1Config.from_dict({**merged, "decoder": merged.get("decoder", name)})
        log = RunLogger(ctx.decoder_dir(name), {"stage1": cfg.__dict__, "scenes": ctx.splits.decoder_train})
        t0 = time.time()
        enc, dec = train_stage1(cfg, ctx.data_root, list(ctx.splits.decoder_train), ctx.device, log,
                                val_scenes=list(ctx.splits.validation))
        seconds = time.time() - t0
        save_decoder(dec, cfg, ctx.decoder_path(name))
        torch.save(enc.state_dict(), ctx.decoder_dir(name) / "encoder.pt")
        paths = [p for s in ctx.splits.validation for p in scene_image_paths(ctx.data_root, s)[::4]]
        crops = CropDataset(paths, crop=cfg.crop, length=1, seed=7)
        imgs = torch.stack([crops[0] for _ in range(512)])
        clean = evaluate_pair(enc, dec, imgs, ctx.device)
        dl = DistortionLayer(DistortionConfig.from_dict(cfg.distortions), seed=1).train()
        distorted = evaluate_pair(enc, dec, imgs, ctx.device, distort=dl)
        log.save_json("metrics.json", {"decoder": name, "params": dec.num_parameters(), "seconds": seconds,
                                       **{f"clean_{k}": v for k, v in clean.items()},
                                       **{f"distorted_{k}": v for k, v in distorted.items()}})
        print(f"[train-decoder] {name}: clean={clean} distorted={distorted}")


if __name__ == "__main__":
    main()

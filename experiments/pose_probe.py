"""How far can the camera move before a mark disappears? (final run, message 0, seed 0)

Decodes marked scenes from embedding views after (a) a random camera rotation and shift and
(b) a pure 2D shift of the rendered image. Writes outputs_final/pose_probe.json.
"""

import torch

from glasssplat.cli.common import Context
from glasssplat.eval.poses import jittered_poses
from glasssplat.eval.verify import decode_cameras
from glasssplat.gaussians.model import GaussianModel
from glasssplat.metrics.bits import bit_accuracy
from glasssplat.utils.config import load_config
from glasssplat.utils.device import get_device
from glasssplat.utils.logging import write_json
from glasssplat.watermark.stage1 import load_decoder

JITTER = [(0.0, 0.0), (0.25, 0.0025), (0.5, 0.005), (1.0, 0.01), (2.0, 0.015), (3.0, 0.02), (6.0, 0.03), (10.0, 0.05)]
SHIFTS = [0, 1, 2, 4, 8, 16]


def shifted(px: int):
    return lambda x: torch.roll(x, (px, px), dims=(-2, -1))


def main() -> None:
    cfg = load_config("configs/final.yaml")
    ctx = Context(cfg, get_device(None))
    rows = []
    for dec_name in cfg["experiments"]["decoders"]:
        dec = load_decoder(ctx.decoder_path(dec_name), ctx.device)
        for scene in ctx.splits.test:
            data = ctx.load_scene(scene)
            run = ctx.run_dir(dec_name, scene, 0, 0)
            model = GaussianModel.load(run / "marked.pt", ctx.device)
            msg = torch.load(run / "message.pt", weights_only=True)
            seen = [data.cameras[i] for i in data.train_idx]
            for deg, shift in JITTER:
                cams = jittered_poses(seen, 200, data.extent, 0, deg, shift)
                acc = bit_accuracy(decode_cameras(model, cams, dec, ctx.device, data.background), msg)
                rows.append({"decoder": dec_name, "scene": scene, "probe": "pose", "deg": deg, "shift": shift, "bit_acc": acc})
            for px in SHIFTS:
                p = decode_cameras(model, seen[::2], dec, ctx.device, data.background, edit=shifted(px))
                rows.append({"decoder": dec_name, "scene": scene, "probe": "pixel", "px": px, "bit_acc": bit_accuracy(p, msg)})
            print(dec_name, scene, [round(r["bit_acc"], 3) for r in rows[-14:]], flush=True)
    write_json(ctx.out / "pose_probe.json", rows)


if __name__ == "__main__":
    main()

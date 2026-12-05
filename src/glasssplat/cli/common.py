from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from pathlib import Path

import torch

from glasssplat.data.mipnerf360 import load_mipnerf360
from glasssplat.data.nerf_synthetic import SceneData, load_nerf_synthetic
from glasssplat.data.splits import DATASET_OF, SPLITS, SceneSplits
from glasssplat.utils.config import load_config
from glasssplat.utils.device import get_device


def base_parser(description: str) -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=description)
    ap.add_argument("--config", default="configs/initial.yaml")
    ap.add_argument("-s", "--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE",
                    help="dotted config override, repeatable, e.g. -s embed.steps=200")
    return ap


@dataclass
class Context:
    cfg: dict
    device: torch.device
    _scenes: dict = field(default_factory=dict, repr=False)

    @property
    def data_root(self) -> Path:
        return Path(self.cfg.get("data_root", "data"))

    @property
    def out(self) -> Path:
        return Path(self.cfg.get("out_root", "outputs"))

    @property
    def splits(self) -> SceneSplits:
        return SPLITS[self.cfg.get("splits", "initial")]

    def scene_dir(self, scene: str) -> Path:
        return self.out / "scenes" / scene

    def clean_path(self, scene: str) -> Path:
        return self.scene_dir(scene) / "clean.pt"

    def decoder_dir(self, decoder: str) -> Path:
        return self.out / "decoders" / decoder

    def decoder_path(self, decoder: str) -> Path:
        return self.decoder_dir(decoder) / "decoder.pt"

    def null_dir(self, decoder: str) -> Path:
        return self.out / "null" / decoder

    def run_dir(self, decoder: str, scene: str, message: int, seed: int) -> Path:
        return self.out / "runs" / decoder / scene / f"m{message}_s{seed}"

    def load_scene(self, scene: str) -> SceneData:
        if scene not in self._scenes:   # several steps of one command reuse the same scene
            if DATASET_OF[scene] == "nerf_synthetic":
                self._scenes[scene] = load_nerf_synthetic(self.data_root / "nerf_synthetic", scene,
                                                          size=self.cfg.get("image_size", 256))
            else:
                self._scenes[scene] = load_mipnerf360(self.data_root / "mipnerf360", scene,
                                                      downscale=self.cfg.get("mip_downscale", 2))
        return self._scenes[scene]


def make_context(args: argparse.Namespace) -> Context:
    cfg = load_config(args.config, args.overrides)
    return Context(cfg, get_device(cfg.get("device")))

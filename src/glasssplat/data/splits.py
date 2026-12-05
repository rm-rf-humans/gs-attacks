from __future__ import annotations

from dataclasses import dataclass

ALL_NERF_SYNTHETIC = ["chair", "drums", "ficus", "hotdog", "lego", "materials", "mic", "ship"]
ALL_MIPNERF360 = ["bicycle", "bonsai", "counter", "flowers", "garden", "kitchen", "room", "stump", "treehill"]

DATASET_OF = {**{s: "nerf_synthetic" for s in ALL_NERF_SYNTHETIC},
              **{s: "mipnerf360" for s in ALL_MIPNERF360}}


@dataclass(frozen=True)
class SceneSplits:
    decoder_train: tuple[str, ...]
    validation: tuple[str, ...]
    test: tuple[str, ...]

    def __post_init__(self) -> None:
        a, b, c = set(self.decoder_train), set(self.validation), set(self.test)
        if a & b or a & c or b & c:
            raise ValueError("scene splits overlap")


PROPOSAL_SPLITS = SceneSplits(
    decoder_train=("drums", "ficus", "materials", "mic", "flowers", "stump", "treehill", "kitchen"),
    validation=("hotdog", "bonsai"),
    test=("lego", "ship", "garden", "room"),
)

INITIAL_SPLITS = SceneSplits(
    decoder_train=("drums", "ficus", "materials", "mic"),
    validation=("hotdog",),
    test=("lego", "ship"),
)

SPLITS = {"proposal": PROPOSAL_SPLITS, "initial": INITIAL_SPLITS}

HELDOUT_EVERY = 8


def heldout_mask(num_cameras: int, every: int = HELDOUT_EVERY) -> list[bool]:
    return [i % every == 0 for i in range(num_cameras)]

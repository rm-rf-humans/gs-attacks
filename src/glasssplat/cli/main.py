"""Single entry point: ``glasssplat <command> [options]``.

Pipeline order:  download -> reconstruct -> train-decoder -> calibrate -> tune-lambda -> embed ->
attack -> ablate -> camerapath -> paths -> report
(import-official brings in scenes trained by the original 3DGS code and GuardSplat's decoder and
watermarked scenes, in place of reconstruct / train-decoder / embed for those.)
"""

from __future__ import annotations

import importlib
import sys

COMMANDS = {
    "download": "glasssplat.data.download",
    "reconstruct": "glasssplat.cli.reconstruct",
    "train-decoder": "glasssplat.cli.train_decoder",
    "calibrate": "glasssplat.cli.calibrate",
    "tune-lambda": "glasssplat.cli.tune_lambda",
    "embed": "glasssplat.cli.embed",
    "attack": "glasssplat.cli.attack",
    "ablate": "glasssplat.cli.ablate",
    "camerapath": "glasssplat.cli.camerapath",
    "paths": "glasssplat.cli.paths",
    "report": "glasssplat.cli.report",
    "import-official": "glasssplat.cli.import_official",
}


def main(argv: list[str] | None = None) -> None:
    argv = sys.argv[1:] if argv is None else argv
    if not argv or argv[0] in ("-h", "--help") or argv[0] not in COMMANDS:
        print(__doc__)
        print("commands:", ", ".join(COMMANDS))
        sys.exit(0 if argv and argv[0] in ("-h", "--help") else 1)
    importlib.import_module(COMMANDS[argv[0]]).main(argv[1:])


if __name__ == "__main__":
    main()

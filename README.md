# GlassSplat

Hiding a 32-bit message in a 3D Gaussian Splatting scene, reading it back from rendered views, and erasing it with a white-box attack. Three decoders are compared, all trained from scratch: spread spectrum, a CNN and a Vision Transformer. A GRU trained on real camera paths generates extra viewpoints for checking the marks.

## Setup

Linux with an NVIDIA GPU, or an Apple Silicon Mac. Python 3.10 or newer; dependencies are in `pyproject.toml`.

```bash
tools/setup_env.sh
```

This creates `.venv`, installs the renderer and runs the tests.

## Reproduce the final run

Needs Linux with two CUDA GPUs. Paths default to `/workspace`.

```bash
tools/setup_3dgs.sh
.venv/bin/glasssplat download --what nerf_synthetic mipnerf360 re10k_cap
.venv/bin/glasssplat camerapath
experiments/fit_scenes.sh
experiments/run_final.sh
```

Settings are in `configs/final.yaml`. Raw results go to `outputs_final/`, the summary tables to `results/final_results.md`. Finished steps are skipped when a script is restarted.

The tests with fewer embedding or attack cameras, and then the figures and tables of the report, are made with:

```bash
.venv/bin/python experiments/extras.py --config configs/final.yaml --study density
.venv/bin/python experiments/extras.py --config configs/final.yaml --study budget
.venv/bin/python experiments/figures_render.py --config configs/final.yaml
.venv/bin/python experiments/figures_analysis.py --config configs/final.yaml
.venv/bin/python experiments/figures_charts.py
.venv/bin/python experiments/report_numbers.py
```

The report is in `report/report.pdf` and the slides are in `presentation/slides.pdf`.

## Saved results

`results/raw/` holds the raw outputs of the final run: metrics, configs, messages and the trained decoders. `results/logs/` holds the run logs, and `results/experiment_log.md` what went wrong on the way. Exact package versions are in `requirements-lock.txt`. The charts and tables can be rebuilt from them without a GPU:

```bash
mkdir -p figures && cp results/analysis/* figures/
.venv/bin/python experiments/figures_charts.py --root results/raw
.venv/bin/python experiments/report_numbers.py --root results/raw
```

Scene files are not stored (47 GB); the scripts above recreate them.

## Results

Share of message bits read from held-out cameras, as the mean over 2 scenes, 2 messages and 2 seeds. Guessing gives 50%.

| Decoder | Objects (lego, ship) | Real scenes (garden, room) |
|---|---|---|
| Spread spectrum | 54% | 50% |
| CNN | 66% | 52% |
| ViT | 77% | 52% |

The white-box attack removed all 8 marks that could be detected, for 0.1 to 0.7 dB of PSNR. It has to cover the scene from many cameras: attacks from 64 of 350 cameras leave the ViT mark detectable.

## Layout

- `src/glasssplat/`: the code; `glasssplat <command>` runs one step
- `configs/`, `experiments/`: settings and run scripts
- `tests/`: run with `.venv/bin/python -m pytest`
- `report/`, `presentation/`: report and slides

# GlassSplat

Hiding a 32-bit message in a 3D Gaussian Splatting scene, reading it back from rendered views, and erasing it with a white-box attack. Three decoders are trained from scratch: spread spectrum, a CNN and a Vision Transformer.

## Setup

```bash
tools/setup_env.sh
```

Needs Python 3.10 or newer, on Linux with an NVIDIA GPU or an Apple Silicon Mac. Exact versions used are in `requirements-lock.txt`.

## Reproduce

The full run needs Linux with two CUDA GPUs:

```bash
tools/setup_3dgs.sh
.venv/bin/glasssplat download --what nerf_synthetic mipnerf360 re10k_cap
.venv/bin/glasssplat camerapath
experiments/fit_scenes.sh
experiments/run_final.sh
```

Then run the fewer-camera tests and draw the figures and tables:

```bash
.venv/bin/python experiments/extras.py --config configs/final.yaml --study density
.venv/bin/python experiments/extras.py --config configs/final.yaml --study budget
.venv/bin/python experiments/figures_render.py --config configs/final.yaml
.venv/bin/python experiments/figures_analysis.py --config configs/final.yaml
.venv/bin/python experiments/figures_charts.py
.venv/bin/python experiments/report_numbers.py
```

To rebuild the report's charts and tables from the saved results, without a GPU:

```bash
mkdir -p figures && cp results/analysis/* figures/
.venv/bin/python experiments/figures_charts.py --root results/raw
.venv/bin/python experiments/report_numbers.py --root results/raw
```

## Results

Message bits read correctly from held-out cameras (guessing gives 50%):

| Decoder | Objects | Real scenes |
|---|---|---|
| Spread spectrum | 54% | 50% |
| CNN | 66% | 52% |
| ViT | 77% | 52% |

The white-box attack removed all 8 detectable marks, losing 0.1 to 0.7 dB of PSNR.

The [report](report/report.pdf) and [slides](presentation/slides.pdf) have the details.

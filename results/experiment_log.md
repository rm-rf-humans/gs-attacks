# Experiment log: obstacles, literature, fixes

Chronological record of what broke during the initial experiments, what the literature
suggested, and what changed in the code. Numbers are from validation crops/scenes unless
stated otherwise.

## O1. gsplat does not run on macOS

* **Problem.** gsplat needs CUDA; the project runs on an Apple M4 Max.
* **Search.** GitHub candidates: `zacsmms/mpsplat` (gsplat fork with Metal kernels, same API),
  `nandometzger/metal-gauss`, `tchauffi/metalsplat` (own APIs).
* **Choice.** mpsplat at commit `5a6bf1b05f`. The same code runs with upstream gsplat on CUDA.

## O2. Reconstruction stalled at ~10 dB (renderer gradients)

* **Symptom.** Held-out PSNR 9–12 dB after 1k steps on lego; colour gradients collapse to 0.
* **Diagnosis.**
  1. *Our bug.* Clamping renders to [0, 1] zeroes gradients of over-bright pixels (gsplat SH
     colours are unbounded above). Fixed with three clamp modes: none for reconstruction,
     straight-through for embedding and attacks, hard for evaluation.
  2. *Upstream bug.* The forward output of the Metal backward matched gsplat's CPU path, but
     the gradients did not. At 50k Gaussians:

     | | Metal | CPU reference |
     |---|---|---|
     | cosine similarity | 0.54 | – |
     | Gaussians with non-zero gradient | 66% | 98% |

     The forward kernel had no early termination, so pixel alpha saturated to exactly 1. The
     backward rewinds transmittance as T /= (1 − α) starting from T_final = 0, which gives
     zero gradients for every Gaussian on that pixel.
* **Fix.** Restored upstream CUDA semantics in both kernels: skip α < 1/255, stop at T < 1e-4
  (`patches/mpsplat-early-termination.patch`).
* **Result.**
  * Gradient cosine 0.9997 against the reference; about 5× faster.
  * lego 33.7 dB, ship 32.2 dB, hotdog 39.3 dB held-out PSNR at 256 px after 7k steps.
  * The regression test fails on the unpatched kernel and passes on the patched one.

## O3. Stage-1 encoder/decoder training stalled at ~0.6 bit accuracy

* **Symptom.** HiDDeN encoder + CNN: 0.57–0.61 validation bit accuracy after 2–4k steps. Even
  with no distortions, no image loss and a ±0.2 residual (20 dB), it reached only 0.64.
* **Literature** (survey by a research sub-agent; see the citations in the code docstrings):
  * Published from-scratch systems train for 10^5 steps or more: HiDDeN ~200k, StegaStamp
    140k, Stable Signature 300 epochs.
  * Stable Signature and Watermark Anything train with a loose residual bound (0.3) and no
    image loss.
  * StegaStamp keeps the image loss at zero until the decoder is accurate, then ramps it in,
    and ramps distortion strengths up from zero.
  * Fernandez et al. 2022 decode against fixed carriers; StegaStamp says a message
    pre-processor "aids convergence".
  * ViT from scratch: convolutional stem (Xiao et al. 2021); global average pooling and
    sin-cos position embeddings (Beyer et al. 2022).
* **Controlled test** (in-memory, 1,500 steps, ±0.05 bound, no distortions):

  | encoder | decoder | bit acc |
  |---|---|---|
  | HiDDeN (message as constant maps) | CNN | 0.70 |
  | learned additive carriers | CNN | 0.92 |
  | learned additive carriers | ViT | 0.995 |

  The decoders can learn; the HiDDeN encoder is the bottleneck.
* **Fix.**
  * `PatternEncoder`: learned per-bit carrier patterns (a learned spread spectrum) times a
    content-adaptive gain mask.
  * Residual bound annealed from 0.1 to 0.05; image loss delayed and ramped; distortion
    strengths ramped from zero; small rotations added to the distortion set.
  * CNN decoder downsamples in blocks 2, 4 and 6 (about 8× faster).
  * ViT options: conv stem, mean pooling, sin-cos position embeddings.

* **Result** (validation crops of hotdog, residual bound 0.05, 2,500 steps unless noted):

  | decoder | clean bit acc | distorted bit acc | encoded PSNR |
  |---|---|---|---|
  | CNN, HiDDeN encoder (before) | 0.60 | 0.60 | 41 dB |
  | CNN, PatternEncoder + schedules | 0.871 | 0.785 | 33.6 dB |
  | CNN, same, 8,000 steps (final) | 0.893 | 0.829 | 34.2 dB |
  | ViT, 8×8 patch stem + class token | 0.882 | 0.721 | 33.9 dB |
  | **ViT, conv stem + mean pool + sin-cos** | **0.987** | **0.839** | 34.3 dB |

  The convolutional stem (Xiao et al. 2021) is the largest single gain for the ViT, which
  also trains about 3× faster per step. Approach C now uses it; the patchify ViT is kept as
  the `vit_plain` ablation. CNN errors are spread evenly over bits (0.74–0.93 per bit) and
  do not depend on how much white background a crop has, so the CNN is limited by capacity
  or training length, not by a systematic failure.

## O4. Weak, over-destructive l3 attack and weak 3D embedding

* **Symptom.**
  * Spread-spectrum embedding into 3DGS reached only 0.63 bit accuracy on training views.
  * The first l3 attack edited all parameters (Adam's early, sign-like steps on 100k
    Gaussians) and cost 4–9 dB even with the image penalty.
* **Literature.**
  * GuardSplat: tune only SH colour (DC lr 5e-3, higher-order lr / 20), batches of many views,
    an independent random distortion per view.
  * WEvade and the Carlini et al. checklist: target a fixed random message, average over views
    (EOT), and with no penalty the attack must reach the target.
* **Fix.** Embedding uses 8 views per step with per-view distortions at lr 5e-3. The attack
  tunes colour first with EOT over 8 views for 1,000 steps, with λ_a ∈ {0, 3, 30};
  `params=all` remains available.

## O5. Wasted compute on the 2×H100 pod

* **Setup.** gsplat 1.5.3 from PyPI cannot JIT-compile against torch 2.13
  (`_jit_compile()` signature change); gsplat 1.6.0 built from source for sm_90 works,
  and all 43 tests pass on CUDA.
* **Symptoms and fixes** (each measured on the pod):

  | problem | effect | fix |
  |---|---|---|
  | Stage-1 crops cut per sample on the CPU in the main process | 63 ms per batch vs an 11.6 ms CNN step: GPU idle ~85% | crops cut on the GPU (1.4 ms per batch). DataLoader workers were not an option: each worker would copy the dataset RNG and emit duplicate crops |
  | ~10 concurrent jobs, each with one OpenMP thread per core (208) | reconstruction 144 ms/step, GPUs ~0% busy | 16 threads per job: 17 ms/step, GPUs ~100% busy |
  | every job re-decoded the same photos (~150 ms each) | 4–5 min per decoder job; ~1 min per embed/attack/λ job | decoded photos and scenes cached on disk (exact float32) and per process |
  | one job at a time per GPU | tiny models leave an 80 GB H100 mostly idle | `experiments/run_pod.sh` runs independent jobs concurrently |

* **Result.** The full initial pipeline (3 reconstructions, 4 decoders, calibration,
  λ tuning, 6 embeddings + l1 edits, 4 ablations, 18 attacks, camera paths, report) takes
  10 minutes, against ~2 h on the M4 Max. Stage-1 numbers match the Mac runs (CNN 0.918
  clean / 0.848 distorted; ViT 0.977 / 0.923). Attack-cost ratios are measured while other
  jobs share the GPU, so they are approximate.

## O6. l3 results misread: fixed target seed and removal of undetectable marks

* **Symptom.** With no image penalty the attack cost 7–10 dB yet left 0.65–0.69 bit
  accuracy against the owner message, and every scene counted as "removed".
* **Diagnosis.**
  1. The attack worked: its target m' was read on 90–96% of bits (ViT) on held-out views.
     But m' came from a fixed seed and agreed with the owner message on 22/32 bits, so a
     perfect attack still read 0.69. The "reaches chance" check used a loose < 0.7 bound.
  2. Removal was counted for marks that the pooled test never detected in the first place
     (for example cnn/ship had TPR@16 = 0 before the attack).
* **Fix.** m' = the read message with a random half of its bits flipped (Hamming distance
  L/2: as far from the message and from its inverse as possible). Removal is counted only
  among marks detected before the attack. The sanity check now requires ≥ 0.9 accuracy on
  the attacker's own target.
* **Result** (λ_a = 30, held-out views): owner-message bit accuracy falls to chance
  (0.49–0.53) at 0.12–0.57 dB PSNR drop for both CNN and ViT; the attacker's target is read
  on 70–90% of bits. Only vit/lego was detectable before the attack, and it is removed at
  0.47 dB.
* **Open issue: λ does not transfer across scenes.** λ is tuned on hotdog (clean 39.3 dB)
  for a ≤ 0.5 dB drop against ground truth; on lego/ship (32–34 dB) the same λ costs only
  0.06–0.16 dB, so test-scene marks are weaker than the budget allows and mostly not
  detectable with pooling. A fixed change of the render costs more dB against ground truth
  on a scene that is already close to it.

## O7. Real scenes and GuardSplat: marks that only decode from their embedding poses

* **Setup.** Paper run (`configs/paper.yaml`): scenes fitted with the original 3DGS code
  (graphdeco 472689c, 30k iterations), GuardSplat (CVPR 2025) with its official code on
  lego/ship and our port of its embedding elsewhere, 800 px renders.
* **Split leak found and fixed.** Without `--eval`, graphdeco's train.py fits NeRF Synthetic
  train+test, which holds 38 of our 50 every-8th held-out cameras. `tools/graphdeco_splits.py`
  writes split files with our 350/50 partition; the Blender scenes were refitted on them.
  Held-out PSNR with our renderer: lego 38.4, ship 32.9, garden 29.8, room 32.4, bonsai 32.9 dB.
* **GuardSplat import is faithful.** On GuardSplat's own 200 test cameras (30° ring, r 4.03)
  our renderer reads the official lego mark at 0.947 (official log 94.75%) and ship at 0.998
  (99.84%), each detected from a single view. Its `--mode eval` crashes when `--atypes` is not
  given (`attack_utils.py`, iterating None); the training log already reports the same metric.
* **Symptom.** Every colour-offset mark reads near 1 on its embedding views but much lower on
  held-out views, at chance on the captured scenes:

  | run | scene | embedding-view bit acc | held-out bit acc | held-out TPR n=16 |
  |---|---|---|---|---|
  | ViT | garden | 0.99–1.00 | 0.51–0.52 | 0 |
  | ViT | room | 0.87–0.88 | 0.50–0.52 | 0 |
  | CNN | garden / room | 0.975 / 0.957 | 0.508 / 0.526 | 0 |
  | GuardSplat port | garden / room | 0.966 / 0.979 | 0.607 / 0.702 | 0 / 0.49 |
  | GuardSplat official | lego / ship | 0.673 / 0.646 (our training views) | 0.669 / 0.673 | 0 / 0.01 |
  | ViT | lego / ship | 0.93 / 0.98 | 0.75 / 0.80 | 1.0 / 1.0 |

* **Not a bug.** Held-out poses render correctly (held-out PSNR above). Moving embedding views
  by a random rotation/shift (`jittered_poses`) degrades the garden ViT mark smoothly: 0.997 →
  0.914 (≤ 0.5°) → 0.716 (≤ 1°, 1% extent) → 0.582 (≤ 3°, 2%) → 0.542 (≤ 10°, 5%). Lego decays
  the same way; it passes on held-out views only because they are closer to training views
  (median 0.05 vs 0.14 of the scene extent).
* **Mechanisms** (training views; GuardSplat lego on its own cameras):

  | run | marked | marked DC + clean higher SH | clean DC + marked higher SH | 2D shift 4 px | 8 px |
  |---|---|---|---|---|---|
  | GuardSplat official, lego | 0.947 | 0.566 | 0.945 | 0.830 | 0.777 |
  | GuardSplat port, garden | 0.973 | 0.486 | 0.933 | 0.701 | 0.615 |
  | ViT, garden | 0.997 | 0.821 | 0.978 | 0.630 | 0.470 |
  | CNN, garden | 0.977 | 0.935 | 0.980 | 0.611 | 0.490 |

  1. GuardSplat's mark sits almost entirely in the view-dependent (higher) SH bands.
  2. Our marks are pixel-aligned: a pure 2D shift of 4 px (under 1 px at the decoder's 128 px
     input) erases most of them with no 3D change, although the same decoders read Stage-1
     carrier patterns at 0.87–0.94 under crops and resizing. Embedding against a frozen
     decoder finds adversarial-like perturbations rather than the robust carrier channel,
     which costs 34–39 dB PSNR in Stage 1, below the 42 dB embedding budget.
* **Remedies tried (ViT, all negative on garden):**

  | variant | garden emb. / held-out | lego emb. / held-out | PSNR vs clean (garden) |
  |---|---|---|---|
  | baseline (λ = 30) | 0.999 / 0.512 | 0.925 / 0.751 | 42.6 |
  | no jitter, λ = 1, 1600 steps | 1.000 / 0.505 | – | 33.5 |
  | pose jitter 3° / 6° / 10° (λ = 30) | 0.51–0.56 / 0.48–0.52 | 0.51–0.53 / 0.50 | 43.5–46.4 |
  | pose jitter 3°, λ = 1 / 5 | 0.717 / 0.540, 0.636 / 0.517 | 0.535 / 0.522, 0.527 / 0.514 | 33.8 / 39.0 |
  | EOT over 2D shifts ±4 px | 0.925 / 0.530 | 0.866 / 0.755 | 39.7 |
  | EOT over 2D shifts ±16 px | 0.527 / 0.503 | 0.547 / 0.527 | 43.6 |

  More budget does not buy generalisation (λ = 1 is perfect on embedding views and at chance
  held-out), and objectives that demand pose or shift consistency barely form a mark. The ±4 px
  EOT mark is only slightly more shift-tolerant (0.70 at 4 px instead of 0.63).
* **Consequence for evaluation.** On captured scenes held-out detection is ~0 before any
  attack, so removal is measured against the owner's own verification views as well: for
  GuardSplat, its 200 test cameras (`import-official --official-cams-runs`), which the
  attacker never uses.

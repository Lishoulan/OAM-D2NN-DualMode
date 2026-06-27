# Architecture / 架构详解

> This document describes the modular architecture of the Dual-Mode D²NN OAM Computing Suite.

## 1. Module Dependency Graph / 模块依赖图

```
                ┌──────────────┐
                │  config.py   │  ← MODE switch (2D_baseline / 3D_crypto)
                │  (CONFIG)    │
                └──────┬───────┘
                       │
        ┌──────────────┼──────────────┐
        ▼              ▼              ▼
┌───────────────┐ ┌──────────┐ ┌────────────┐
│ models/       │ │ utils/   │ │ train.py   │
│  propagation  │ │  losses  │ │ (pipeline) │
│  d2nn         │ │  dataset │ │            │
└───────────────┘ └──────────┘ └────────────┘
        │              │              │
        └──────────────┴──────────────┘
                       │
                       ▼
            ┌─────────────────────┐
            │ Visualization PNG   │
            │ (3×3 or 4×3 matrix) │
            └─────────────────────┘
```

## 2. Dual-Mode Dispatch / 双模式调度

All mode-specific behavior is centralized in `config.py` via the `MODE` variable
(overridable by environment variable `D2NN_MODE`). Every downstream module reads
`MODE` (or the aggregated `CONFIG` dict) and auto-dispatches:

| Module / File | 2D Baseline behavior | 3D Crypto behavior |
|---|---|---|
| `config.py` | 5 layers, uniform 10 mm, single d1, 400 steps | 7 layers, Fresnel-scaled, d1/d2/d3, 1200 steps |
| `models/d2nn.py` | 5-layer uniform forward, returns 1 plane | 7-layer Fresnel forward, returns 3 planes, STE/axial |
| `train.py` (training loop) | Skips decoy, cross-decorrelation, orth, STE, axial, GB | Full multi-task pipeline |
| `train.py` (`_evaluate_*`) | `_evaluate_2d` (3 checks) | `_evaluate_3d` (5 checks incl. axial) |
| `train.py` (`_visualize_*`) | `_visualize_2d` (3×3 matrix) | `_visualize_3d` (4×3 matrix) |
| `utils/losses.py` | `GradientBalancer.update(active=False)` → [1,1] | Active magnitude-based balancing |

## 3. Forward Propagation Flow / 前向传播流程

### 2D Baseline (5 layers, single plane)

```
OAM beam (l=3)
   │
   ▼
[Phase φ₁ ↔ ASM(10mm)] ─┐
[Phase φ₂ ↔ ASM(10mm)]  │  × 5 layers
[Phase φ₃ ↔ ASM(10mm)]  │
[Phase φ₄ ↔ ASM(10mm)]  │
[Phase φ₅ ↔ ASM(10mm)] ─┘
   │
   ▼
ASM(d1=10mm) ──► Plane 1  (reconstructs A)
```

### 3D Crypto (7 layers, three planes)

```
OAM beam (l=3 or l=-3 or unauthorized)
   │
   ├── (optional STN jitter at layer 2)
   ▼
[Phase φ₁ ↔ ASM(d₁=8.0mm  +dz₁)] ─┐
[Phase φ₂ ↔ ASM(d₂=9.2mm  +dz₂)]  │
[Phase φ₃ ↔ ASM(d₃=10.6mm +dz₃)]  │  × 7 layers (Fresnel-scaled)
[Phase φ₄ ↔ ASM(d₄=12.2mm +dz₄)]  │  + STE hard quantization (last 100 steps)
[Phase φ₅ ↔ ASM(d₅=14.0mm +dz₅)]  │
[Phase φ₆ ↔ ASM(d₆=16.1mm +dz₆)]  │
[Phase φ₇ ↔ ASM(d₇=18.5mm +dz₇)] ─┘
   │
   ├── ASM(d1=10mm +dz_out₁) ──► Plane 1  (key→A, decoy→speckle, wrong→speckle)
   ├── ASM(d2=20mm +dz_out₂) ──► Plane 2  (key→speckle, decoy→B, wrong→speckle)
   └── ASM(d3=30mm +dz_out₃) ──► Plane 3  (always speckle)
```

## 4. Loss Function Composition / 损失函数组合

### 2D Baseline

```
L = w_k · L_key + β · w_s · L_speckle
    + λ_anchor · L_anchor
    + λ_ptv · L_phaseTV
    + λ_quant · L_softquant
```

### 3D Crypto v6.2

```
L = w_k · L_key + w_d · L_decoy
    + β · w_s · L_speckle + δ · L_cross
    + λ_anchor · L_anchor
    + λ_orth · L_orth
    + λ_ptv · L_phaseTV
    + λ_quant · L_softquant
```

where:
- `w_k, w_d, w_s` — EMA-based dynamic weights (both modes)
- `gb_wk, gb_wd` — gradient balancer modulation (3D only, geometric mean with EMA weights)
- `L_key = α·MSE + (1-α)·SSIM·γ + speckle_penalty(other_planes) + λ_consist·consistency`
- `L_cross = |ρ(I_key_d1, B)| + |ρ(I_dec_d2, A)|` — cross-decorrelation (3D only)

## 5. Curriculum Learning Stages / 课程学习阶段

### LR Warm Restart Schedule

```
        ┌──────────────┬──────────────┬──────────────┐
   LR   │   Stage 1    │   Stage 2    │   Stage 3    │
        │  cosine ↓    │ warm↑ cosine↓│ warm↑ cosine↓│
        └──────────────┴──────────────┴──────────────┘
              ↑ stage1         ↑ stage2
              30-step warmup   30-step warmup
```

- **2D**: stage1=100, stage2=200, total=400
- **3D**: stage1=300, stage2=750, total=1200

## 6. Evaluation Pipeline / 验证流水线

### 2D Baseline — `_evaluate_2d()`

1. (A) Ideal alignment — correlation ρ(A), speckle C
2. (B) Lateral misalignment ±2 px (16 seeds) — robustness stats
3. (B1) Lateral misalignment ±1 px (16 seeds) — comfort range
4. (C) Hard phase replacement (simulates physical SLM loading)

### 3D Crypto — `_evaluate_3d()`

1. (A) Ideal alignment — ρ(A), ρ(B), ρ(wrong), speckle C
2. (B) Lateral misalignment ±2 px (16 seeds) — key & decoy
3. (B1) Lateral misalignment ±1 px (16 seeds) — key & decoy
4. (C) STE forward quantization (training-time, zero-degradation)
5. (C1) Hard phase replacement (simulates physical SLM loading)
6. (D) Axial tolerance ±0.5 mm (8 seeds) — depth-of-focus robustness
7. (E) Phase TV and quantization error evaluation

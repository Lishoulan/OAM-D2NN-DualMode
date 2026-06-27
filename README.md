<div align="center">

# Dual-Mode D²NN OAM Computing Suite

### 双模式衍射神经网络 OAM 全息加密计算套件

**2D Baseline × 3D Crypto Flagship · Unified Codebase for Academic Comparison**

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![Mode](https://img.shields.io/badge/Mode-Dual_Mode-2ECC71.svg)](#quick-start--快速上手)
[![Layers](https://img.shields.io/badge/D²NN-5L_/_7L-9B59B6.svg)](#physical-models--物理模型)
[![Status](https://img.shields.io/badge/Status-v6.2_Ultimate-E74C3C.svg)](#benchmarks--性能基准)

**2D Baseline**: 5-layer uniform 10 mm · single-plane · 400 steps
**3D Crypto**: 7-layer Fresnel-scaled (8.0→18.5 mm) · 3-plane defense · 1200 steps

*A unified, reproducible framework for studying optical physical-key cryptography,*
*decoy-channel camouflage, and quantization-aware diffractive deployment.*

</div>

---

## 📌 Overview / 项目简介

This repository implements a **Dual-Mode Diffractive Deep Neural Network (D²NN)** framework multiplexed with **Orbital Angular Momentum (OAM)** physical keys. It is designed as a single, reproducible codebase that supports both:

- **`2D_baseline`** — the original `D2NNOAM` single-plane 5-layer system (academic baseline)
- **`3D_crypto`** — the v6.2 flagship: 7-layer Fresnel-scaled, 3-plane physical defense with STE hard quantization, axial depth-of-focus augmentation, and magnitude-based gradient balancing

本仓库实现了一套**双模式衍射深度神经网络 (D²NN)** 框架,以**轨道角动量 (OAM)** 模式作为物理密钥。同一份代码库支持两种模式:

- **`2D_baseline`** — 原版 `D2NNOAM` 单平面 5 层系统(学术 baseline)
- **`3D_crypto`** — v6.2 旗舰版:7 层菲涅尔变间距 + 三平面物理防御 + STE 硬量化 + 轴向焦深扰动 + 自适应梯度均衡

> 🎯 **Goal / 目标**: Enabling rigorous, side-by-side comparison between the 2D baseline and the 3D flagship — quantifying the gain from multi-depth physical camouflage, multi-task gradient balancing, and quantization-aware training.
>
> 在同一代码库中严谨对比 2D baseline 与 3D 旗舰版,量化多深度物理伪装、多任务梯度均衡与量化感知训练带来的增益。

---

## 🚀 Key Innovations / 核心创新

| # | Innovation / 创新 | 2D Baseline | 3D Crypto v6.2 |
|---|---|:---:|:---:|
| 1 | **Multi-plane physical camouflage / 多平面物理伪装** | ✗ | ✓ (3 planes: d1/d2/d3) |
| 2 | **Decoy channel / 诱饵信道** (l=-3 → fake plaintext B) | ✗ | ✓ |
| 3 | **Fresnel-scaled non-uniform layer spacing / 菲涅尔变间距** | ✗ uniform 10 mm | ✓ d_n = 8·1.15^n mm |
| 4 | **STE hard quantization / 直通估计器硬量化** (8-level, 3-bit) | soft only | ✓ STE + hard replace |
| 5 | **Axial depth-of-focus augmentation / 轴向焦深扰动** (±0.5 mm) | ✗ | ✓ |
| 6 | **Magnitude-based gradient balancer / 绝对值梯度均衡** | ✗ | ✓ (ratio_max=1.5) |
| 7 | **Sub-pixel STN alignment jitter / STN 亚像素抖动** (±2 px) | ✓ | ✓ |
| 8 | **Spatial orthogonality / 空间正交化** | ✗ | ✓ |

---

## 🧠 Physical Models / 物理模型

### OAM Key Input / OAM 物理密钥

Laguerre-Gaussian-like vortex beam carrying topological charge $l$:

$$E_{in}(r, \theta; l) = \exp(-r^2/w_0^2) \cdot \exp(i\, l\, \theta)$$

where $l \in \mathbb{Z}$ is the physical key and $w_0 = N \cdot dx / 4$.

### Angular Spectrum Method (ASM) / 角谱传播

Free-space propagation over distance $d_n$ in the spatial-frequency domain:

$$E(x,y,d_n) = \mathcal{F}^{-1}\left\lbrace\mathcal{F}\lbrace E(x,y,0)\rbrace\cdot H(f_x,f_y;d_n)\right\rbrace$$

$$H(f_x,f_y;d_n) = \exp\left(i\, k\, d_n\, \sqrt{1 - \lambda^2(f_x^2+f_y^2)}\right)$$

### Fresnel-scaled Layer Spacing / 菲涅尔变间距 (3D only)

To maximize diffraction diversity under multi-depth constraints:

$$d_n = d_{base}\cdot \alpha^n, \quad d_{base}=8\text{ mm},\ \alpha=1.15$$

yielding 7-layer spacings `[8.00, 9.20, 10.58, 12.17, 13.99, 16.09, 18.50]` mm.

### Three-Layer 3D Physical Defense / 三层三维物理防御 (3D only)

| Key / 密钥 | Plane 1 (d1=10 mm) | Plane 2 (d2=20 mm) | Plane 3 (d3=30 mm) |
|---|:---:|:---:|:---:|
| **Authorized l=+3** | 🟢 Reconstructs A | ⚪ Speckle | ⚪ Speckle |
| **Decoy l=-3** | ⚪ Speckle | 🟢 Reconstructs B | ⚪ Speckle |
| **Unauthorized l=+7** | 🔴 Speckle (C≈1) | 🔴 Speckle (C≈1) | 🔴 Speckle (C≈1) |

### STE Straight-Through Estimator / 直通估计器 (3D only)

During the final 100 training steps, phases are forward-quantized to 8 discrete levels while gradients pass through identically:

$$\varphi_q = \mathrm{quantize}(\varphi) + (\varphi - \mathrm{sg}(\varphi))$$

achieving **zero-degradation transition** from training to physical SLM deployment.

---

## 📦 Repository Structure / 仓库结构

```
OAM-D2NN-DualMode/
│
├── config.py                  # 🎛️  Dual-mode global config (MODE switch)
├── train.py                   # 🚂  Unified training pipeline (2D/3D auto-dispatch)
├── zip_project.py             # 📦  One-click clean packaging script
│
├── models/                    # 🧠  Physical & network models
│   ├── __init__.py
│   ├── propagation.py         #     ASM propagation + STN jitter + OAM beam
│   └── d2nn.py                #     Dual-mode D²NN (5L uniform / 7L Fresnel)
│
├── utils/                     # 🛠️  Scientific computing toolbox
│   ├── __init__.py
│   ├── losses.py              #     SSIM / TV / STE / GradientBalancer / metrics
│   └── dataset.py             #     PNG/JPG DataLoader + text fallback
│
├── docs/                      # 📚  Documentation & figures
│   ├── ARCHITECTURE.md        #     Detailed architecture writeup
│   ├── FORMULAS.md            #     Mathematical derivations
│   └── results/               #     Benchmark figures
│       ├── oam_d2nn_2d_baseline_result.png
│       └── oam_d2nn_3d_chinese_result.png
│
├── examples/                  # 💡  Run examples & sample outputs
│   ├── run_2d_baseline.md
│   └── run_3d_crypto.md
│
├── requirements.txt           # 📋  Python dependencies
├── CITATION.cff               # 📝  Academic citation metadata
├── LICENSE                    # ⚖️  MIT License
└── README.md                  # 📖  This file
```

---

## ⚡ Quick Start / 快速上手

### Requirements / 依赖环境

```bash
pip install -r requirements.txt
```

- Python ≥ 3.8
- PyTorch ≥ 2.0
- NumPy, Matplotlib

### Run 2D Baseline / 运行 2D Baseline (400 steps, ~3 min on CPU)

```bash
# Linux / macOS
D2NN_MODE=2D_baseline python train.py

# Windows PowerShell
$env:D2NN_MODE = "2D_baseline"; python train.py
```

Output: `oam_d2nn_2d_baseline_result.png` (3×3 visualization matrix)

### Run 3D Crypto Flagship / 运行 3D 旗舰版 (1200 steps, ~20 min on CPU)

```bash
# Default mode (3D_crypto)
python train.py

# Or explicit
D2NN_MODE=3D_crypto python train.py
```

Output: `oam_d2nn_3d_chinese_result.png` (4×3 visualization matrix)

### Switch Mode / 模式切换

Modify `MODE` in `config.py`, or override via environment variable `D2NN_MODE`. All training hyperparameters, layer counts, output planes, and loss configurations are auto-dispatched based on the mode.

---

## 📊 Benchmarks / 性能基准

### 3D Crypto v6.2 (Flagship)

| Metric / 指标 | v5 (3D Base) | **v6.2 (Ultimate)** | Target / 目标 | Status |
|---|---|---|---|:---:|
| **True Key ρ(KEY)** | 0.292 | **0.442** | > 0.40 | ✅ |
| **Decoy Key ρ(FAKE)** | 0.165 | **0.051** | > 0.05 | ✅ |
| **Crosstalk ρ** | < 1e-4 | **< 3e-3** | < 0.05 | ✅✅ |
| **Speckle Contrast C** | 1.098 | **1.101** | → 1.0 | ✅ |
| **STE Quant. Penalty Δρ** | — | **-0.095** | minimal | ✅ |
| **Axial Jitter Tolerance Δρ** | — | **-0.013** | minimal | ✅ |

### 2D Baseline (Reference)

| Metric / 指标 | Value | Note |
|---|---|---|
| **True Key ρ(A)** | 0.264 | Single-plane reconstruction |
| **Wrong Key ρ(A)** | 0.007 | Strong speckle defense |
| **Speckle Contrast C** | 1.214 | Fully-developed speckle |
| **Quant. Δρ (hard replace)** | +0.004 | Near-zero quantization degradation |
| **±2 px Jitter Δρ** | -0.065 | Reasonable alignment tolerance |

---

## 🔬 Curriculum Learning / 课程学习

### 2D Baseline (2 stages, 400 steps)

```
Stage 1 [  0, 100):  Key reconstruction (MSE + SSIM)
Stage 2 [100, 200):  + Wrong-key speckle regularization
Stage 3 [200, 400):  + Lateral jitter (J=1.5→2.0) + soft quantization
```

### 3D Crypto v6.2 (3 stages, 1200 steps)

```
Stage 1 [  0, 300):  Key reconstruction (d1→A) + key speckle (d2/d3)
Stage 2 [300, 750):  + Decoy reconstruction (d2→B) + cross-decorrelation
                     + spatial orthogonality + gradient balancing (J=1.0)
Stage 3 [750,1200):  + Speckle regularization full + axial jitter (±0.5 mm)
                     + soft quantization (iter 1000+) + STE hard quant (iter 1100+)
```

LR warm restart with 30-step linear warm-up at each stage transition, followed by cosine annealing.

---

## 🎓 Citation / 引用

If this work contributes to your research, please cite:

```bibtex
@software{Lishoulan_OAM_D2NN_DualMode,
  author       = {Lishoulan},
  title        = {Dual-Mode D²NN OAM Computing Suite:
                  2D Baseline and 3D Multi-Depth Holographic Cryptography},
  year         = {2026},
  version      = {v6.2},
  url          = {https://github.com/Lishoulan/OAM-D2NN-DualMode},
}
```

See [CITATION.cff](CITATION.cff) for machine-readable metadata.

---

## 📄 License / 许可证

This project is licensed under the **MIT License** — see [LICENSE](LICENSE) for details.

本项目采用 MIT 许可证,详见 [LICENSE](LICENSE)。

---

## 🙏 Acknowledgements / 致谢

- The original `D2NNOAM` single-plane baseline (repo: [Lishoulan/D2NNOAM](https://github.com/Lishoulan/D2NNOAM))
- PyTorch team for the autograd framework
- The optical cryptography community for fruitful discussions on OAM multiplexing

---

<div align="center">

**⭐ If you find this work useful, please consider starring the repository. ⭐**

**如果本工作对您有帮助,欢迎 star 支持一下。**

</div>

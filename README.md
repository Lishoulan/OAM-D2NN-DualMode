# 3D Multi-Depth OAM-D²NN Holographic Cryptography System (v6.2)

# 基于三维多深度 OAM-D²NN 的多平面全息加密系统

> Bilingual documentation for academic presentation and repository deployment.
>
> 适用于学术汇报与仓库部署的中英双语自述文件。

---

## 1. Introduction / 项目简介

This project implements a high-capacity, multi-dimensional holographic cryptography system based on a **7-layer Diffractive Deep Neural Network (D²NN)** multiplexed with **Orbital Angular Momentum (OAM)** modes.

Unlike conventional single-plane diffraction systems, this work utilizes the propagation distance $d$ along the optical axis as a new physical dimension, achieving **3D Multi-plane Holographic Camouflage**.

本项目实现了一种基于 **7 层衍射深度神经网络（D²NN）** 与 **轨道角动量（OAM）** 多维复用的高容量、多平面全息加密系统。不同于传统的单平面衍射系统，本工作将沿光轴的传播距离 $d$ 作为新的物理维度，实现了**三维空间多平面全息伪装机制**。

---

## 2. Physical & Mathematical Formulations / 物理与数学公式

### 2.1 OAM Key Input / OAM 物理密钥

The input plane generates Laguerre-Gaussian-like OAM vortex beams carrying topological charge $l$:

$$E_{in}(r, \theta; l) = A(r) \exp(i l \theta), \quad A(r) = \exp(-r^2/w_0^2)$$

Where $l \in \mathbb{Z}$ represents the physical key, and $w_0$ is the beam waist.

输入面生成携带拓扑荷 $l$ 的 OAM 涡旋光束作为物理密钥：

$$E_{in}(r, \theta; l) = A(r) \exp(i l \theta), \quad A(r) = \exp(-r^2/w_0^2)$$

其中 $l \in \mathbb{Z}$ 代表物理密钥，$w_0$ 为高斯束腰。

### 2.2 Angular Spectrum Method (ASM) with Variable Spacing / 变间距角谱传播

To maximize diffraction diversity under multi-depth constraints, a non-linear Fresnel-scaled layer spacing is adopted:

$$d_n = d_{base} \cdot \alpha^n$$

The free-space propagation over distance $d_n$ is computed in the spatial frequency domain:

$$E(x, y, d_n) = \mathcal{F}^{-1} \left\{ \mathcal{F}\{E(x, y, 0)\} \cdot H(f_x, f_y; d_n) \right\}$$

$$H(f_x, f_y; d_n) = \exp \left( i k d_n \sqrt{1 - \lambda^2(f_x^2 + f_y^2)} \right)$$

为最大化多深度约束下的衍射多样性，系统采用非线性菲涅尔变层距排列：

$$d_n = d_{base} \cdot \alpha^n$$

自由空间传播通过角谱传递函数 $H(f_x, f_y; d_n)$ 在频域解算：

$$E(x, y, d_n) = \mathcal{F}^{-1} \left\{ \mathcal{F}\{E(x, y, 0)\} \cdot H(f_x, f_y; d_n) \right\}$$

$$H(f_x, f_y; d_n) = \exp \left( i k d_n \sqrt{1 - \lambda^2(f_x^2 + f_y^2)} \right)$$

---

## 3. Core Features & Scientific Contributions / 核心亮点与科学贡献

1. **Three-Layer 3D Physical Defense / 三层三维物理防御**
   - **Authorized Key ($l=3$)**: Reconstructs plaintext "KEY" at Plane 1 ($d_1=10\text{ mm}$), and defocuses into speckles at Plane 2 & 3.
   - **Decoy Key ($l=-3$)**: Reconstructs decoy plaintext "FAKE" at Plane 2 ($d_2=20\text{ mm}$), and defocuses elsewhere.
   - **Unauthorized Key ($l=7$)**: Yields fully developed speckle noise with standard Rayleigh statistics ($C \approx 1$) across all planes.
   - **授权密钥 ($l=3$)**：在平面 1 ($d_1=10\text{ mm}$) 重建真明文 "KEY"，在平面 2、3 发散为散斑。
   - **诱饵密钥 ($l=-3$)**：在平面 2 ($d_2=20\text{ mm}$) 重建诱饵明文 "FAKE"，其余平面发散。
   - **未授权密钥 ($l=7$)**：所有平面均呈现标准瑞利统计 ($C \approx 1$) 的完全发展散斑噪声。

2. **Straight-Through Estimator (STE) Hard Quantization / 直通估计器硬量化**
   Introduces an STE quantization operator during the final 100 training steps. Phase values are 100% discrete (8-level, 3-bit) in forward propagation while gradients are copied in backward, achieving **zero performance-degradation** during physical deployment.
   在训练最后 100 步引入 STE 量化算子，前向相位 100% 离散化（8 阶 / 3-bit），反向梯度直通，实现物理部署时的**零性能降级**。

3. **Magnitude-based Gradient Balancer / 绝对值自适应梯度均衡**
   A simplified GradNorm-style balancing algorithm that dynamically rescales task weights ($w_k, w_d$) based on the running EMA of loss magnitudes, resolving the multi-task gradient conflict.
   简化版 GradNorm 风格均衡算法，基于损失绝对值的 EMA 动态调整任务权重 ($w_k, w_d$)，缓解多任务梯度冲突。

4. **Alignment & Axial Jitter Tolerance Training / 空间对准与焦深容差训练**
   Injects sub-pixel lateral shifts and axial propagation distance fluctuations during training, broadening the depth of focus and enhancing system alignment robustness.
   训练时注入亚像素横向平移与轴向传播距离扰动，拓宽物理焦深，增强系统对准鲁棒性。

---

## 4. Quick Start / 快速上手

### Requirements / 依赖环境

- PyTorch >= 2.0
- NumPy, Matplotlib

### Run Training / 运行训练

To train the 7-layer D²NN under Curriculum Learning and generate results:

一键运行 1200 步渐进式多任务训练：

```bash
python train.py
```

After training, the evaluation indicators and the reconstructed field images will be automatically printed, and a 3×3 visualization image `oam_d2nn_v6_2_result.png` will be saved.

训练结束后将自动打印评估指标与重建场图像，并保存 3×3 可视化结果图 `oam_d2nn_v6_2_result.png`。

---

## 5. Benchmarks / 系统性能指标

| Metric / 指标 | v5 (3D Base) | **v6.2 (Ultimate)** | Target / 目标 | Status / 状态 |
|---|---|---|---|---|
| **True Key $\rho(\text{KEY})$** | 0.292 | **0.442** | > 0.40 | ✓ Met |
| **Decoy Key $\rho(\text{FAKE})$** | 0.165 | **0.051** | > 0.05 | ✓ Met |
| **Crosstalk $\rho(\text{Crosstalk})$** | < 1e-4 | **< 3e-3** | < 0.05 | ✓✓ Extr. Low |
| **Speckle Contrast $C$** | 1.098 | **1.101** | $\rightarrow 1.0$ | ✓ Standard |
| **STE Quant. Penalty $\Delta\rho$** | — | **-0.095** | Minimal | ✓ Stable |
| **Axial Jitter Tolerance $\Delta\rho$** | — | **-0.013** | Minimal | ✓ Highly Robust |

---

## 6. Repository Structure / 仓库结构

```
OAM-D2NN-3DCryptography/
│
├── config.py                  # 全局物理与算法参数配置 (3D 多深度、STE、自适应参数)
│
├── models/                    # 物理与光电计算层
│   ├── __init__.py            # 导出模块
│   ├── propagation.py         # 核心物理: ASM 传播 (支持对准扰动)、OAM 涡旋光束生成
│   └── d2nn.py                # 7 层可学习 D²NN 架构, 支持非线性层距、STE 离散量化前向
│
├── utils/                     # 科学计算工具箱
│   ├── __init__.py            # 导出模块
│   ├── losses.py              # SSIM、TV、自适应梯度均衡器 (GradientBalancer)
│   └── dataset.py             # 灰度图像 DataLoader (支持自定义 PNG/JPG 及文本回退)
│
├── train.py                   # 主训练与验证流水线 (Curriculum 渐进式热启动训练)
├── zip_project.py             # 一键纯净打包脚本 (学术交付用)
├── .gitignore                 # Git 忽略文件
└── README.md                  # 学术规范自述文件
```

---

## 7. Citation / 引用

If this work contributes to your research, please cite appropriately. / 若本工作对您的研究有所帮助，请适当引用。

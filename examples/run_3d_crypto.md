# Run 3D Crypto Flagship Mode / 运行 3D 旗舰版

> The 3D Crypto mode is the v6.2 flagship system with multi-plane defense, STE hard quantization, and gradient balancing.

## Quick Run / 快速运行

```bash
# Default mode (3D_crypto) — no env var needed
python train.py

# Or explicit
# Linux / macOS
D2NN_MODE=3D_crypto python train.py

# Windows PowerShell
$env:D2NN_MODE = "3D_crypto"; python train.py
```

## What Happens / 运行内容

### System Configuration / 系统配置

| Parameter | Value |
|---|---|
| Mode | `3D_crypto` |
| Layers | 7 (Fresnel-scaled 8.0→18.5 mm) |
| Output planes | 3 (d1=10mm, d2=20mm, d3=30mm) |
| Training steps | 1200 |
| Curriculum stages | 3 (key → decoy → speckle full) |
| OAM keys | l_key=+3, l_decoy=-3, l_wrong=[-8,-6,0,7,9] |
| Active features | All v6.2 innovations |

### Active v6.2 Features / v6.2 启用特性

1. **Fresnel-scaled layer spacing**: $d_n = 8 \cdot 1.15^n$ mm
2. **STE hard quantization** (last 100 steps, 8-level 3-bit)
3. **Axial depth-of-focus jitter** (±0.5 mm Gaussian perturbation)
4. **Magnitude-based gradient balancer** (ratio_max=1.5)
5. **Decoy channel camouflage** (l=-3 → fake plaintext B at d2)
6. **Cross-decorrelation** (|ρ| constraints between planes)
7. **Spatial orthogonality** (key d1 ⊥ decoy d2)
8. **Sub-pixel STN alignment jitter** (±2 px, Stage2+)

### Expected Output / 预期输出

```
=== 3D Multi-depth OAM-D²NN Cryptography v6.2 (Balanced Fix) ===
设备: cpu | 网格: 256x256 | 层数: 7
v6 菲涅尔变间距 (mm): ['8.00', '9.20', '10.58', '12.17', '13.99', '16.09', '18.50']
输出平面: d1=10mm, d2=20mm, d3=30mm
密钥: l_key=3, l_decoy=-3, l_wrong=[-8, -6, 0, 7, 9]
v6 训练特性:
  [1] 菲涅尔变间距: d_base=8mm, ratio=1.15
  [2] STE硬量化: enabled=True, ste_start=1100 (最后100步)
  [3] 轴向焦深抖动: ±0.5mm, start=800, p=0.5
  [4] 梯度均衡: enabled=True, start=300, tau=50, ratio_max=1.5
  [5] 协同TV: lambda_ptv=0.00025
  横向抖动: Stage2:J=1.0/p=0.5, Stage3:J渐进1.5→2.0

[Iter    1|S1] total=0.16124 key=0.15391 decoy=0.00000 ...
[Iter  300|S1] total=... key=... decoy=0.00000 ...
[Iter  301|S2] total=... key=... decoy=... (decoy activated)
[Iter  750|S3] total=... (speckle full + axial jitter)
[Iter 1100|S3+STE] total=... (STE hard quantization starts)
[Iter 1200|S3+STE] total=... (training complete)

===== v6.2 三维多深度物理实验验证 =====
--- (A) 理想对准 (无抖动) ---
  key  l=3 @d1: ρ(A)=0.442  ρ(B)=0.0001
  decoy l=-3 @d2: ρ(B)=0.051  ρ(A)=0.0000
  wrong l=7 @d1: ρ(A)=0.074  C=1.098
--- (B) 横向错位测试 (±2 像素, 16种子) ---
  key  @d1: ρ(A)=0.398±0.045  (Δ=-0.044)
  decoy@d2: ρ(B)=0.045±0.012  (Δ=-0.006)
--- (C) v6 STE硬量化前向 (训练即量化, 零过渡降级) ---
  key  @d1: ρ(A)=0.347  (Δ=-0.095)
  decoy@d2: ρ(B)=0.046  (Δ=-0.005)
--- (D) v6 轴向容差测试 (±0.5mm 输出平面偏移, 8种子) ---
  key  @d1: ρ(A)=0.429±0.018  (Δ=-0.013)
  decoy@d2: ρ(B)=0.050±0.004  (Δ=-0.001)
v6.2 中文可视化结果已保存: oam_d2nn_3d_chinese_result.png
```

### Output Files / 输出文件

- `oam_d2nn_3d_chinese_result.png` — 4×3 visualization matrix:
  - Row 1: True plaintext A | Decoy plaintext B | Multi-task loss curve
  - Row 2: Key l=+3 → d1 decrypt | d2 defocus | d3 defocus
  - Row 3: Decoy l=-3 → d1 defocus | d2 decrypt | d3 defocus
  - Row 4: Wrong l=+7 → d1 defense | d2 defense | quantized phase

## Runtime / 运行时间

- CPU (Intel i7-class): ~20 minutes
- GPU (RTX 3060+): ~3 minutes

## Use Case / 使用场景

- Academic publication-quality experiments
- Multi-plane physical defense demonstration
- Quantization-aware deployment evaluation
- Comparison study with 2D baseline

# Run 2D Baseline Mode / 运行 2D Baseline 模式

> The 2D Baseline mode replicates the original `D2NNOAM` single-plane system for academic comparison.

## Quick Run / 快速运行

```bash
# Linux / macOS
D2NN_MODE=2D_baseline python train.py

# Windows PowerShell
$env:D2NN_MODE = "2D_baseline"; python train.py

# Windows CMD
set D2NN_MODE=2D_baseline && python train.py
```

## What Happens / 运行内容

### System Configuration / 系统配置

| Parameter | Value |
|---|---|
| Mode | `2D_baseline` |
| Layers | 5 (uniform 10 mm) |
| Output planes | 1 (d1 = 10 mm) |
| Training steps | 400 |
| Curriculum stages | 2 (key reconstruction → wrong-key speckle) |
| OAM keys | l_key=+3, l_wrong=[-8,-6,0,7,9] |
| Disabled features | Decoy channel, STE, axial jitter, gradient balancer, cross-decorrelation, spatial orthogonality |

### Expected Output / 预期输出

```
=== 2D Baseline OAM-D²NN (原版 D2NNOAM 复刻) ===
设备: cpu | 网格: 256x256 | 层数: 5
均匀层距 (mm): ['10.00', '10.00', '10.00', '10.00', '10.00']
输出平面: d1=10mm (单平面)
密钥: l_key=3, l_wrong=[-8, -6, 0, 7, 9] (无 decoy 信道)
2D Baseline 训练特性:
  [1] 均匀层距: 10mm × 5 层 (原版 D2NNOAM)
  [2] 软量化: lambda_max=0.3, quant_start=340
  [3] 屏蔽: decoy/STE/轴向抖动/梯度均衡/交叉去相关/空间正交化
  [4] 横向抖动: Stage2:J=1.0/p=0.5, Stage3:J渐进1.5→2.0
  训练步数: 400 (双阶段 Curriculum: key 重建 → wrong 散斑)

[Iter    1|S1] total=0.03786 key=0.03576 speckle=0.00000 ...
[Iter  100|S1] total=0.02626 key=0.02421 speckle=0.00000 ...
[Iter  200|S2] total=0.07439 key=0.06688 speckle=0.00000 ...
[Iter  400|S3] total=0.42023 key=0.08342 speckle=0.55446 ...

===== 2D Baseline 物理实验验证 =====
--- (A) 理想对准 (无抖动) ---
  key  l=3 @d1: ρ(A)=0.2644  ρ(B)=0.0932
  wrong l=7 @d1: ρ(A)=0.0070  C=1.2136
--- (B) 横向错位测试 (±2 像素, 16种子) ---
  key  @d1: ρ(A)=0.1993±0.0292  (Δ=-0.0651)
--- (B1) 横向错位测试 (±1 像素, 舒适范围) ---
  key  @d1: ρ(A)=0.1787±0.0449  (Δ=-0.0857)
--- (C) 硬替换量化 (模拟物理SLM加载) ---
  key  @d1: ρ(A)=0.2679  (Δ=+0.0035)
--- (D) 相位片评估 ---
  相位 TV 平均=4.0855
  量化误差平均=0.3990 rad (8阶步长=0.7854)
2D Baseline 中文可视化结果已保存: oam_d2nn_2d_baseline_result.png
```

### Output Files / 输出文件

- `oam_d2nn_2d_baseline_result.png` — 3×3 visualization matrix (true plaintext A, OAM beam, loss curve, decryption, scatter, diff, defense speckle, continuous phase, quantized phase)

## Runtime / 运行时间

- CPU (Intel i7-class): ~3 minutes
- GPU (RTX 3060+): ~30 seconds

## Use Case / 使用场景

- Academic baseline for comparison with the 3D Crypto flagship
- Replicating the original D2NNOAM single-plane system
- Quick smoke test of the codebase
- Studying single-plane OAM-D²NN behavior without multi-task complexity

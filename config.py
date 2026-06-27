# -*- coding: utf-8 -*-
"""
3D Multi-depth OAM-D²NN Cryptography v6.2 — 全局配置
======================================================
v6.2 温和化修复 (针对 v6.1 key 信道过度压制的修正):
    v6.1 问题: ratio_max=2.5 过于激进, gb=[0.65,1.35] 导致 key ρ(A) 0.54→0.20;
              lambda_ptv=1.5e-4 过低, 削弱 key 收敛.
    v6.2 修正:
        1. ratio_max 2.5 → 1.5 (温和加权, 防止 key 崩溃)
        2. lambda_ptv 1.5e-4 → 2.5e-4 (折中 v6=3e-4 与 v6.1=1.5e-4)
    保留 v6.1:
        - 绝对值比驱动的 GradientBalancer (已修复 v6 趋势比失效)
        - Stage1=300, Stage2=750 (decoy 多 100 步独立收敛)
    保留 v6 核心升级:
        - 菲涅尔变间隔层距 (Fresnel-scaled Layer Spacing)
        - 轴向焦深拓宽 (Axial Depth-of-Focus Augmentation)
        - STE 直通估计器硬量化 (Straight-Through Estimator)

物理模型:
    - 7 层可学习纯相位 D²NN, 菲涅尔变间距 (8.0→18.5mm)
    - 3 个输出深度平面 (d1=10mm, d2=20mm, d3=30mm)
    - 正确密钥 l=3   → d1 重建真明文 A, d2/d3 自动发散为散斑
    - 诱饵密钥 l=-3  → d2 重建诱饵明文 B, d1/d3 自动发散为散斑
    - 未授权密钥     → d1/d2/d3 三平面全散斑
"""

import math

# ============================================================
# 物理参数 (Physical Parameters)
# ============================================================
PHYSICS = {
    "wavelength": 532e-9,      # 波长 (m), 绿光
    "grid_size": 256,          # 计算网格 N×N
    "pixel_pitch": 10e-6,      # 像素间距 dx (m)
    "num_layers": 7,           # D²NN 相位片层数 (learnable phase masks)

    # ---- v6: 菲涅尔变间隔层距 (Fresnel-scaled Layer Spacing) ----
    # d_n = d_base · ratio^n, 提供非线性衍射多样性
    "fresnel_base_spacing": 8e-3,   # 基准层间距 d_base = 8 mm
    "fresnel_ratio": 1.15,          # 菲涅尔非线性比例
    # 预计算 7 层变间距列表 (m): [8.0, 9.2, 10.58, 12.17, 13.99, 16.09, 18.51] mm
    "layer_spacings": [8e-3 * (1.15 ** n) for n in range(7)],

    # 保留均匀间距字段用于兼容 (v6 不使用, 仅供回退)
    "layer_spacing": 10e-3,
}

# ============================================================
# 多深度输出平面 (Multi-depth Output Planes)
# 相对 D²NN 最后一层的传播距离
# ============================================================
OUTPUT_PLANES = {
    "d1": 10e-3,   # 真明文 A 重建平面 (正确密钥 l=3)
    "d2": 20e-3,   # 诱饵明文 B 重建平面 (诱饵密钥 l=-3)
    "d3": 30e-3,   # 未授权散斑平面 (所有密钥应呈散斑)
}
OUTPUT_DISTANCES = [OUTPUT_PLANES["d1"], OUTPUT_PLANES["d2"], OUTPUT_PLANES["d3"]]

# ============================================================
# OAM 密钥集 (Orbital Angular Momentum Keys)
# ============================================================
OAM_KEYS = {
    "key": 3,                      # 正确密钥 (授权)
    "decoy": -3,                   # 诱饵密钥 (欺骗攻击者)
    "wrong": [-8, -6, 0, 7, 9],    # 未授权密钥集 (|Δl|≥3 降低串扰)
    "test_wrong": 7,               # 验证用未授权密钥
}

# ============================================================
# 量化感知训练 (Quantization-Aware Training)
# ============================================================
QUANT = {
    "levels": 8,                       # 量化阶数 (3-bit)
    "step": 2.0 * math.pi / 8,         # 量化步长 = π/4
    "lambda_max": 0.3,                 # 软量化损失最大权重
    "quant_start_ratio": 5.0 / 6.0,    # 软量化启用起点 (训练进度 5/6, 即 1000/1200)

    # ---- v6: STE 直通估计器硬量化 (Straight-Through Estimator) ----
    # 最后 100 步启用硬量化前向: phase_q = quantize(phase) + (phase - phase.detach())
    # 前向输出离散台阶值, 反向梯度直通 (梯度恒为1), 强制 100% 凝聚
    "ste_enabled": True,               # 是否启用 STE 硬量化
    "ste_start": 1100,                 # STE 启用步 (最后 100 步)
}

# ============================================================
# 抗对准抖动 (Robustness Augmentation)
# ============================================================
JITTER = {
    "layers": {1},          # 施加横向抖动的层索引 (0-indexed, 第2层前=物理 Block 2)
    "stage2_amp": 1.0,      # Stage2 横向抖动幅度 (像素)
    "stage3a_amp": 1.5,     # Stage3a 横向抖动幅度
    "stage3b_amp": 2.0,     # Stage3b 横向抖动幅度 (物理最坏情况)
    "p_stage2": 0.5,        # Stage2 抖动概率
    "p_stage3a": 0.6,       # Stage3a 抖动概率
    "p_stage3b": 0.7,       # Stage3b 抖动概率
    "verify_jitter_max": 2, # 验证用整数抖动最大像素 (torch.roll)

    # ---- v6: 轴向焦深拓宽 (Axial Depth-of-Focus Augmentation) ----
    # 训练时对层间距与输出平面距离施加高斯扰动, 拓宽物理焦深
    "axial_jitter_amp": 0.5e-3,        # 轴向扰动幅度 ±0.5 mm
    "axial_jitter_start": 800,         # 轴向抖动启用步 (Stage3 开始)
    "axial_p": 0.5,                    # 轴向抖动概率
}

# ============================================================
# 训练超参数 (Training Hyperparameters)
# ============================================================
TRAIN = {
    "num_iter": 1200,          # 总迭代步数
    "stage1": 300,             # v6.1: Stage1 结束 (400→300, 给 decoy 多 100 步)
    "stage2": 750,             # v6.1: Stage2 结束 (800→750, decoy 独立收敛 450 步)
    "quant_start": 1000,       # 软量化损失启用步 (Stage3 后 200 步)
    "alpha": 0.5,              # MSE / SSIM 权衡 (key/decoy)
    "gamma": 0.2,              # SSIM 权重系数
    "beta": 0.2,               # 散斑损失权重
    "delta": 0.2,              # 交叉去相关权重
    "tv_weight": 0.5,          # 低频 TV 权重
    "lambda_orth": 0.2,        # 空间正交化权重
    "lambda_ptv": 2.5e-4,      # v6.2: 相位 TV 权重 (v6=3e-4, v6.1=1.5e-4, v6.2=2.5e-4 折中)
    "lambda_consist": 0.5,     # 一致性损失权重 (抖动 vs 干净, 防模糊坍塌)
    "lr_init": 0.02,           # 初始学习率
    "lr_warmup_high": 0.005,   # 阶段切换 warm-up 峰值
    "lr_warmup_low": 1e-5,     # warm-up 起始值
    "lr_end": 1e-4,            # 余弦退火终点
    "warmup_steps": 30,        # warm-up 步数
    "anchor_decay_tau": 200,   # Key 锚定衰减时间常数
    "ema_decay": 0.95,         # 动态权重 EMA 衰减

    # ---- v6.1: 多任务梯度均衡 (Magnitude-based Gradient Balance) ----
    # v6 趋势比失效 → v6.1 改用绝对值比驱动 (loss 大者加权)
    "grad_balance_enabled": True,     # 是否启用梯度均衡
    "grad_balance_start": 300,        # v6.1: 梯度均衡启用步 (随 Stage1 调整)
    "grad_balance_tau": 50,           # EMA 时间常数 (步)
    "grad_balance_ratio_max": 1.5,    # v6.2: 最大权重比 (v6.1=2.5 过激→v6.2=1.5 温和)
}

# ============================================================
# 数据集 (Dataset)
# ============================================================
DATASET = {
    "target_a_path": "assets/custom_A.png",   # 真明文 A
    "target_b_path": "assets/custom_B.png",   # 诱饵明文 B
    "fallback_text_a": "KEY",                  # 图像缺失时的回退文本
    "fallback_text_b": "FAKE",
}

# ============================================================
# 设备 (Device)
# ============================================================
import torch
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DTYPE = torch.complex64

# ============================================================
# 聚合配置字典 (Aggregated CONFIG)
# ============================================================
CONFIG = {
    "physics": PHYSICS,
    "output_planes": OUTPUT_PLANES,
    "output_distances": OUTPUT_DISTANCES,
    "oam_keys": OAM_KEYS,
    "quant": QUANT,
    "jitter": JITTER,
    "train": TRAIN,
    "dataset": DATASET,
    "device": DEVICE,
    "dtype": DTYPE,
}

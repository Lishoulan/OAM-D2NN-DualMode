# -*- coding: utf-8 -*-
"""
Dual-Mode D²NN OAM Computing Suite — 全局配置
================================================
双模式兼容计算套件, 支持在同一代码库中运行和对比:
    - "2D_baseline" : 原版 D2NNOAM 单平面 5 层均匀衍射 (学术 baseline)
    - "3D_crypto"   : v6.2 三维多平面 7 层菲涅尔变间距旗舰版 (研究主推)

模式切换:
    修改下方 MODE 变量, 或通过环境变量 D2NN_MODE 覆盖.
    MODE = "2D_baseline" → 5 层均匀 10mm, 单输出平面, 400 步训练
    MODE = "3D_crypto"   → 7 层菲涅尔变间距, 3 平面输出, 1200 步训练

物理模型 (3D_crypto 模式):
    - 7 层可学习纯相位 D²NN, 菲涅尔变间距 (8.0→18.5mm)
    - 3 个输出深度平面 (d1=10mm, d2=20mm, d3=30mm)
    - 正确密钥 l=3   → d1 重建真明文 A, d2/d3 自动发散为散斑
    - 诱饵密钥 l=-3  → d2 重建诱饵明文 B, d1/d3 自动发散为散斑
    - 未授权密钥     → d1/d2/d3 三平面全散斑

物理模型 (2D_baseline 模式):
    - 5 层可学习纯相位 D²NN, 均匀间距 10mm
    - 1 个输出平面 (d=10mm), 仅 key/wrong 双信道
    - 诱饵信道屏蔽, 仅 MSE + 散斑惩罚 + 连续退火
"""

import os
import math

# ============================================================
# 模式选择 (Mode Selection)
# ============================================================
# 优先级: 环境变量 D2NN_MODE > 源码 MODE 变量
MODE = os.environ.get("D2NN_MODE", "3D_crypto")  # "2D_baseline" 或 "3D_crypto"
assert MODE in ("2D_baseline", "3D_crypto"), f"无效 MODE: {MODE}"


# ============================================================
# 共享物理参数 (Shared Physical Parameters)
# 原 D2NNOAM 与 3D 版本共用的基础参数
# ============================================================
SHARED_PHYSICS = {
    "wavelength": 532e-9,      # 波长 (m), 绿光 (原版 D2NNOAM 一致)
    "grid_size": 256,          # 计算网格 N×N (原版一致)
    "pixel_pitch": 10e-6,      # 像素间距 dx (m), 原版一致
    "beam_waist_factor": 4.0,  # 高斯束腰因子 w0 = N·dx / factor (原版一致)
}

# ============================================================
# 模式专属物理参数 (Mode-Specific Physics)
# ============================================================
if MODE == "2D_baseline":
    # ---- 2D Baseline: 5 层均匀衍射 (原版 D2NNOAM) ----
    PHYSICS = {
        **SHARED_PHYSICS,
        "num_layers": 5,                         # 原版 5 层
        "layer_spacing": 10e-3,                  # 均匀 10mm
        "layer_spacings": [10e-3] * 5,           # 5 层均匀间距列表
        # 2D 模式不使用菲涅尔变间距字段
        "fresnel_base_spacing": None,
        "fresnel_ratio": None,
    }
else:
    # ---- 3D Crypto: 7 层菲涅尔变间距 (v6.2 旗舰版) ----
    PHYSICS = {
        **SHARED_PHYSICS,
        "num_layers": 7,
        # 菲涅尔变间距: d_n = d_base · 1.15^n
        "fresnel_base_spacing": 8e-3,            # 基准层间距 d_base = 8 mm
        "fresnel_ratio": 1.15,                   # 菲涅尔非线性比例
        "layer_spacings": [8e-3 * (1.15 ** n) for n in range(7)],  # [8.0→18.5] mm
        "layer_spacing": 10e-3,                  # 兼容字段 (3D 不使用)
    }


# ============================================================
# 多深度输出平面 (Output Planes)
# 2D: 仅 d1; 3D: d1/d2/d3
# ============================================================
OUTPUT_PLANES_3D = {
    "d1": 10e-3,   # 真明文 A 重建平面 (正确密钥 l=3)
    "d2": 20e-3,   # 诱饵明文 B 重建平面 (诱饵密钥 l=-3)
    "d3": 30e-3,   # 未授权散斑平面
}
OUTPUT_PLANES_2D = {"d1": 10e-3}  # 2D 仅单平面

OUTPUT_PLANES = OUTPUT_PLANES_3D if MODE == "3D_crypto" else OUTPUT_PLANES_2D
OUTPUT_DISTANCES = list(OUTPUT_PLANES.values())  # [d1] 或 [d1, d2, d3]


# ============================================================
# OAM 密钥集 (OAM Keys)
# 2D: 仅 key + wrong; 3D: key + decoy + wrong
# ============================================================
OAM_KEYS = {
    "key": 3,                      # 正确密钥 (授权)
    "decoy": -3,                   # 诱饵密钥 (3D 模式启用, 2D 屏蔽)
    "wrong": [-8, -6, 0, 7, 9],    # 未授权密钥集 (|Δl|≥3 降低串扰)
    "test_wrong": 7,               # 验证用未授权密钥
}


# ============================================================
# 量化感知训练 (Quantization-Aware Training)
# 2D: 启用软量化, 无 STE; 3D: 软量化 + STE 硬量化
# ============================================================
QUANT = {
    "levels": 8,                       # 量化阶数 (3-bit)
    "step": 2.0 * math.pi / 8,         # 量化步长 = π/4
    "lambda_max": 0.3,                 # 软量化损失最大权重
    "quant_start_ratio": 5.0 / 6.0,    # 软量化启用起点 (训练进度 5/6)
    # v6 STE 直通估计器硬量化 (仅 3D 模式生效)
    "ste_enabled": True if MODE == "3D_crypto" else False,
    "ste_start": 1100 if MODE == "3D_crypto" else 0,  # 3D: 最后 100 步
}


# ============================================================
# 抗对准抖动 (Alignment Jitter)
# 2D: 横向抖动轻度; 3D: 横向 + 轴向双抖动
# ============================================================
JITTER = {
    "layers": {1},          # 施加横向抖动的层索引
    "stage2_amp": 1.0,      # Stage2 横向抖动幅度 (像素)
    "stage3a_amp": 1.5,     # Stage3a 横向抖动幅度
    "stage3b_amp": 2.0,     # Stage3b 横向抖动幅度
    "p_stage2": 0.5,
    "p_stage3a": 0.6,
    "p_stage3b": 0.7,
    "verify_jitter_max": 2,
    # v6 轴向焦深拓宽 (仅 3D 模式)
    "axial_jitter_amp": 0.5e-3 if MODE == "3D_crypto" else 0.0,
    "axial_jitter_start": 800 if MODE == "3D_crypto" else 99999,
    "axial_p": 0.5,
}


# ============================================================
# 训练超参数 (Training Hyperparameters)
# 2D: 400 步, 无梯度均衡; 3D: 1200 步, 全功能
# ============================================================
if MODE == "2D_baseline":
    TRAIN = {
        "num_iter": 400,          # 2D: 短训练 (原版规模)
        "stage1": 100,            # Stage1: 仅 key 重建
        "stage2": 200,            # Stage2: + wrong 散斑 (无 decoy)
        "quant_start": 340,       # 软量化启用 (最后 60 步)
        "alpha": 0.5, "gamma": 0.2, "beta": 0.2, "delta": 0.0,  # delta=0 屏蔽交叉去相关
        "tv_weight": 0.5, "lambda_orth": 0.0,    # 2D 无空间正交化
        "lambda_ptv": 1e-4,       # 2D: 原版 TV 权重
        "lambda_consist": 0.5,
        "lr_init": 0.02, "lr_warmup_high": 0.005, "lr_warmup_low": 1e-5,
        "lr_end": 1e-4, "warmup_steps": 30,
        "anchor_decay_tau": 100,
        "ema_decay": 0.95,
        # 2D: 无梯度均衡 (单任务)
        "grad_balance_enabled": False,
        "grad_balance_start": 99999, "grad_balance_tau": 50, "grad_balance_ratio_max": 1.5,
    }
else:
    TRAIN = {
        "num_iter": 1200,         # 3D: 完整训练
        "stage1": 300,
        "stage2": 750,
        "quant_start": 1000,
        "alpha": 0.5, "gamma": 0.2, "beta": 0.2, "delta": 0.2,
        "tv_weight": 0.5, "lambda_orth": 0.2,
        "lambda_ptv": 2.5e-4,     # v6.2 折中值
        "lambda_consist": 0.5,
        "lr_init": 0.02, "lr_warmup_high": 0.005, "lr_warmup_low": 1e-5,
        "lr_end": 1e-4, "warmup_steps": 30,
        "anchor_decay_tau": 80,   # v6.3: 200→80, 让 decoy 有空间调整相位片
        "ema_decay": 0.95,
        "grad_balance_enabled": True,
        "grad_balance_start": 300, "grad_balance_tau": 50, "grad_balance_ratio_max": 1.8,
        # v6.3 诱饵预热 (decoy preheating)
        "decoy_preheat_start": 250,   # Stage1 末提前 50 步注入 decoy 损失
        "decoy_preheat_weight": 0.1,  # 预热期 decoy 权重 (低权重渐进)
        # v6.3 decoy 散斑约束减量 (避免过度压制 decoy 能量)
        "decoy_speckle_weight": 0.5,  # decoy 的 d1/d3 散斑约束权重 (key 仍为 1.0)
    }


# ============================================================
# 数据集 (Dataset)
# ============================================================
DATASET = {
    "target_a_path": "assets/custom_A.png",
    "target_b_path": "assets/custom_B.png",
    "fallback_text_a": "KEY",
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
    "mode": MODE,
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

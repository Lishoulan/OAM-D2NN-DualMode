# -*- coding: utf-8 -*-
"""
train.py — Dual-Mode D²NN OAM Computing Suite 主训练流水线
============================================================
统一调度脚本, 根据 config.MODE 自动切换 2D baseline / 3D crypto 训练:

[2D_baseline 模式] (原版 D2NNOAM 复刻)
    - 5 层均匀衍射 (10mm), 单输出平面 (d1=10mm)
    - 400 步训练, 双阶段 Curriculum (key 重建 → wrong 散斑)
    - 损失: MSE + SSIM + 散斑惩罚 + 相位 TV + 软量化
    - 屏蔽 decoy 信道 / 交叉去相关 / 空间正交化 / 梯度均衡 / STE / 轴向抖动
    - 验证: 理想 + 横向错位 (±1/±2 像素) + 量化
    - 可视化: 3×3 中文矩阵 (单平面 baseline)

[3D_crypto 模式] (v6.2 旗舰版)
    - 7 层菲涅尔变间距 (8.0→18.5mm), 3 输出平面 (d1/d2/d3)
    - 1200 步训练, 三阶段 Curriculum (key → decoy → 散斑全开)
    - 损失: MSE + SSIM + 散斑 + 交叉去相关 + 正交化 + TV + 软量化 + STE
    - 横向 STN 抖动 + 轴向焦深扰动 + 多任务梯度均衡
    - 验证: 理想 + 横向错位 (±1/±2) + STE/硬替换量化 + 轴向容差
    - 可视化: 4×3 中文矩阵 (三平面物理防御)

模式切换:
    修改 config.py 中 MODE 变量, 或通过环境变量 D2NN_MODE 覆盖:
        # 2D baseline
        $env:D2NN_MODE = "2D_baseline"; python train.py
        # 3D 旗舰版 (默认)
        python train.py
"""

import math
import numpy as np
import torch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
# ---- 中文字体配置 (出版级无损显示) ----
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False
from matplotlib.patches import Rectangle

from config import CONFIG, MODE
from models import D2NN_Decryptor, generate_oam_beam
from utils import (
    make_target_images, ssim_loss, lowfreq_tv, phase_tv,
    soft_quant_loss, quantize_phase, ste_quantize, correlation_coef,
    speckle_contrast, intensity_norm, orthogonality_loss, consistency_loss,
    GradientBalancer,
)


# ============================================================
# 全局常量提取 (从 CONFIG 字典)
# ============================================================
PHYSICS = CONFIG["physics"]
OAM = CONFIG["oam_keys"]
QUANT = CONFIG["quant"]
JITTER = CONFIG["jitter"]
T = CONFIG["train"]
DEVICE = CONFIG["device"]
DTYPE = CONFIG["dtype"]

L_KEY = OAM["key"]
L_DECOY = OAM["decoy"]
L_WRONG = OAM["wrong"]
L_TEST_WRONG = OAM["test_wrong"]
QUANT_LEVELS = QUANT["levels"]

# 模式便捷标志
IS_3D = (MODE == "3D_crypto")
NUM_OUTPUT_PLANES = len(CONFIG["output_distances"])  # 2D=1, 3D=3


# ============================================================
# 1. LR 渐进式热启动调度器 (Warm-Up + Cosine Annealing)
# ============================================================
def lr_schedule(it, stage1=T["stage1"], stage2=T["stage2"], num_iter=T["num_iter"],
                lr_init=T["lr_init"], lr_warmup_low=T["lr_warmup_low"],
                lr_warmup_high=T["lr_warmup_high"], lr_end=T["lr_end"],
                warmup_steps=T["warmup_steps"]):
    """
    渐进式热启动 + 余弦退火学习率调度.

    每个阶段切换时:
        1. 30 步线性预热 (lr_warmup_low → lr_warmup_high): 软重启避免震荡
        2. 余弦退火到 lr_end: 精细收敛

    2D 模式: stage1=100, stage2=200 (双阶段); 3D 模式: stage1=300, stage2=750 (三阶段)
    """
    warmup_cosine_len = (stage2 - stage1) - warmup_steps

    if it < stage1:
        progress = it / max(1, stage1)
        return lr_end + 0.5 * (lr_init - lr_end) * (1 + math.cos(math.pi * progress))
    elif it < stage1 + warmup_steps:
        t = (it - stage1) / max(1, warmup_steps)
        return lr_warmup_low + t * (lr_warmup_high - lr_warmup_low)
    elif it < stage2:
        t = it - (stage1 + warmup_steps)
        progress = t / max(1, warmup_cosine_len)
        return lr_end + 0.5 * (lr_warmup_high - lr_end) * (1 + math.cos(math.pi * progress))
    elif it < stage2 + warmup_steps:
        t = (it - stage2) / max(1, warmup_steps)
        return lr_warmup_low + t * (lr_warmup_high - lr_warmup_low)
    else:
        t = it - (stage2 + warmup_steps)
        progress = t / max(1, warmup_cosine_len)
        return lr_end + 0.5 * (lr_warmup_high - lr_end) * (1 + math.cos(math.pi * progress))


# ============================================================
# 2. 散斑平面约束 (Speckle Plane Loss)
# ============================================================
def speckle_plane_loss(I, target_A, target_B, tv_weight):
    """
    散斑平面约束: 强制该平面呈现无序均匀散斑.

    约束组合:
        - |ρ(I, A)| + |ρ(I, B)| : 与两明文去相关 (无信息泄露)
        - (C - 1)²              : 散斑对比度趋近 1 (理想散斑)
        - tv_weight · lowfreq_tv : 低频结构抑制 (均匀化)

    2D 模式下 target_B 仍传入 (使用相同 make_target_images 生成), 不影响计算.
    """
    rho_a = correlation_coef(I, target_A).abs()
    rho_b = correlation_coef(I, target_B).abs()
    C = speckle_contrast(I)
    tv = lowfreq_tv(I)
    return rho_a + rho_b + (C - 1.0) ** 2 + tv_weight * tv


# ============================================================
# 3. 双模式主训练函数
# ============================================================
def train(num_iter=T["num_iter"], alpha=T["alpha"], gamma=T["gamma"],
          beta=T["beta"], delta=T["delta"], tv_weight=T["tv_weight"],
          lambda_orth=T["lambda_orth"], lambda_ptv=T["lambda_ptv"],
          lambda_quant_max=QUANT["lambda_max"], lambda_consist=T["lambda_consist"],
          lr_init=T["lr_init"], lr_warmup_high=T["lr_warmup_high"]):
    """
    Dual-Mode D²NN 主训练流水线.

    根据 config.MODE 自动选择:
        - 2D_baseline: 400 步, 双阶段, 无 decoy/STE/轴向/梯度均衡
        - 3D_crypto  : 1200 步, 三阶段, 全功能 (v6.2 旗舰版)
    """
    torch.manual_seed(42); np.random.seed(42)
    N = PHYSICS["grid_size"]
    num_layers = PHYSICS["num_layers"]
    stage1 = T["stage1"]
    stage2 = T["stage2"]
    quant_start = T["quant_start"]
    ste_start = QUANT["ste_start"]
    ste_enabled = QUANT["ste_enabled"]

    # ---- v6 配置 (3D 模式专属, 2D 模式自动屏蔽) ----
    axial_jitter_amp = JITTER["axial_jitter_amp"]
    axial_jitter_start = JITTER["axial_jitter_start"]
    axial_p = JITTER["axial_p"]
    grad_balance_enabled = T["grad_balance_enabled"]
    grad_balance_start = T["grad_balance_start"]
    layer_spacings = PHYSICS["layer_spacings"]

    # ---- v6.3 诱饵信道修复参数 ----
    decoy_preheat_start = T.get("decoy_preheat_start", stage1)  # 预热起点 (默认=stage1, 即不预热)
    decoy_preheat_weight = T.get("decoy_preheat_weight", 0.0)
    decoy_speckle_weight = T.get("decoy_speckle_weight", 1.0)   # decoy 散斑约束权重 (key=1.0)

    # ---- 目标图像 (真明文 A + 诱饵明文 B) ----
    # 2D 模式下 B 仅用于散斑去相关约束, 不参与重建
    target_A, target_B = make_target_images(N)
    target_A = target_A.to(DEVICE)
    target_B = target_B.to(DEVICE)

    # ---- 模型 (双模式自动配置层数与层距) ----
    model = D2NN_Decryptor(N, layer_spacings=layer_spacings).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr_init)

    # ---- OAM 光束 ----
    beam_key = generate_oam_beam(N, L_KEY).to(DEVICE)
    beams_wrong = [generate_oam_beam(N, lw).to(DEVICE) for lw in L_WRONG]

    # ---- 3D 模式专属: decoy 信道编码器 ----
    if IS_3D:
        beam_decoy = generate_oam_beam(N, L_DECOY).to(DEVICE)
        # 打破 l=±3 共轭对称的随机相位编码
        g = torch.Generator().manual_seed(2024)
        decoy_encoder = torch.exp(1j * ((torch.rand(N, N, generator=g) * 1.6 - 0.8))).to(DEVICE)
        beam_decoy = beam_decoy * decoy_encoder
    else:
        beam_decoy = None  # 2D 模式不使用

    # ---- Key 锚定 ----
    I_key_anchor = None
    lambda_anchor_base = 1.0
    anchor_decay_tau = T["anchor_decay_tau"]

    # ---- 3D 模式专属: 梯度均衡器 ----
    balancer = GradientBalancer(tau=T["grad_balance_tau"], ratio_max=T["grad_balance_ratio_max"]) if IS_3D else None

    # ---- 动态权重 EMA ----
    ema = {"key": 1.0, "decoy": 1.0, "speckle": 1.0}
    ema_decay = T["ema_decay"]

    history = {"total": [], "key": [], "decoy": [], "speckle": [], "cross": [],
               "orth": [], "ptv": [], "quant": [], "anchor": [], "lr": [],
               "wk": [], "wd": [], "ws": [], "jitter": [], "lambda_quant": [],
               "ste": [], "axial": [], "gb_wk": [], "gb_wd": []}

    # ============================================================
    # 启动信息 (双模式分支)
    # ============================================================
    spacings_mm = [d * 1e3 for d in layer_spacings]
    if IS_3D:
        print(f"=== 3D Multi-depth OAM-D²NN Cryptography v6.2 (Balanced Fix) ===")
        print(f"设备: {DEVICE} | 网格: {N}x{N} | 层数: {num_layers}")
        print(f"v6 菲涅尔变间距 (mm): {[f'{d:.2f}' for d in spacings_mm]}")
        print(f"输出平面: d1={CONFIG['output_planes']['d1']*1e3:.0f}mm, "
              f"d2={CONFIG['output_planes']['d2']*1e3:.0f}mm, "
              f"d3={CONFIG['output_planes']['d3']*1e3:.0f}mm")
        print(f"密钥: l_key={L_KEY}, l_decoy={L_DECOY}, l_wrong={L_WRONG}")
        print(f"v6 训练特性:")
        print(f"  [1] 菲涅尔变间距: d_base={PHYSICS['fresnel_base_spacing']*1e3:.0f}mm, "
              f"ratio={PHYSICS['fresnel_ratio']}")
        print(f"  [2] STE硬量化: enabled={ste_enabled}, ste_start={ste_start} (最后{num_iter-ste_start}步)")
        print(f"  [3] 轴向焦深抖动: ±{axial_jitter_amp*1e3:.1f}mm, start={axial_jitter_start}, p={axial_p}")
        print(f"  [4] 梯度均衡: enabled={grad_balance_enabled}, start={grad_balance_start}, "
              f"tau={T['grad_balance_tau']}, ratio_max={T['grad_balance_ratio_max']}")
        print(f"  [5] 协同TV: lambda_ptv={lambda_ptv} (v6=3e-4, v6.1=1.5e-4, v6.2=2.5e-4)")
        print(f"  横向抖动: Stage2:J={JITTER['stage2_amp']}/p={JITTER['p_stage2']}, "
              f"Stage3:J渐进{JITTER['stage3a_amp']}→{JITTER['stage3b_amp']}")
        print(f"v6.3 诱饵信道修复:")
        print(f"  [1] 锚定衰减加速: tau={T['anchor_decay_tau']} (v6.2=200, 解锁相位片调整空间)")
        print(f"  [2] 诱饵预热: preheat_start={decoy_preheat_start}, weight={decoy_preheat_weight}→1.0 (渐进注入)")
        print(f"  [3] 诱饵散斑约束减量: decoy_speckle_weight={decoy_speckle_weight} (避免能量过度压制)")
        print(f"  [4] 梯度均衡加强: ratio_max=1.8 (v6.2=1.5, 加大 decoy 补偿力度)")
    else:
        print(f"=== 2D Baseline OAM-D²NN (原版 D2NNOAM 复刻) ===")
        print(f"设备: {DEVICE} | 网格: {N}x{N} | 层数: {num_layers}")
        print(f"均匀层距 (mm): {[f'{d:.2f}' for d in spacings_mm]}")
        print(f"输出平面: d1={CONFIG['output_planes']['d1']*1e3:.0f}mm (单平面)")
        print(f"密钥: l_key={L_KEY}, l_wrong={L_WRONG} (无 decoy 信道)")
        print(f"2D Baseline 训练特性:")
        print(f"  [1] 均匀层距: 10mm × {num_layers} 层 (原版 D2NNOAM)")
        print(f"  [2] 软量化: lambda_max={lambda_quant_max}, quant_start={quant_start}")
        print(f"  [3] 屏蔽: decoy/STE/轴向抖动/梯度均衡/交叉去相关/空间正交化")
        print(f"  [4] 横向抖动: Stage2:J={JITTER['stage2_amp']}/p={JITTER['p_stage2']}, "
              f"Stage3:J渐进{JITTER['stage3a_amp']}→{JITTER['stage3b_amp']}")
        print(f"  训练步数: {num_iter} (双阶段 Curriculum: key 重建 → wrong 散斑)")

    # ============================================================
    # 训练循环
    # ============================================================
    for it in range(num_iter):
        optimizer.zero_grad()
        model.train()

        # ---- 横向 STN 抖动调度 (Curriculum + 概率交替) ----
        if it < stage1:
            jitter_amp, p_jitter = 0.0, 0.0
        elif it < stage2:
            jitter_amp, p_jitter = JITTER["stage2_amp"], JITTER["p_stage2"]
        elif it < quant_start:
            jitter_amp, p_jitter = JITTER["stage3a_amp"], JITTER["p_stage3a"]
        else:
            jitter_amp, p_jitter = JITTER["stage3b_amp"], JITTER["p_stage3b"]

        if jitter_amp > 0 and np.random.random() < p_jitter:
            dx_j = (np.random.random() * 2.0 - 1.0) * jitter_amp
            dy_j = (np.random.random() * 2.0 - 1.0) * jitter_amp
        else:
            dx_j, dy_j = 0.0, 0.0
        is_jittered = (dx_j != 0.0 or dy_j != 0.0)

        # ---- 3D 专属: 轴向抖动 (Stage3 启用, 拓宽焦深) ----
        dz_layers = None
        dz_outputs = None
        is_axial = False
        if IS_3D and (it >= axial_jitter_start and axial_jitter_amp > 0
                      and np.random.random() < axial_p):
            is_axial = True
            dz_layers = [float(np.clip(np.random.randn() * axial_jitter_amp * 0.5,
                                        -axial_jitter_amp, axial_jitter_amp))
                         for _ in range(num_layers)]
            dz_outputs = [float(np.clip(np.random.randn() * axial_jitter_amp * 0.5,
                                         -axial_jitter_amp, axial_jitter_amp))
                          for _ in range(NUM_OUTPUT_PLANES)]

        # ---- 3D 专属: STE 硬量化调度 (最后 100 步) ----
        use_ste = ste_enabled and (it >= ste_start)

        # ---- 软量化权重调度 (Stage3 后线性增长) ----
        if it < quant_start:
            lambda_quant = 0.0
        else:
            lambda_quant = lambda_quant_max * min(1.0, (it - quant_start) / max(1, num_iter - quant_start))

        # ---- LR Warm-Up 调度 ----
        lr_now = lr_schedule(it, stage1, stage2, num_iter, lr_init,
                             T["lr_warmup_low"], lr_warmup_high)
        for pg in optimizer.param_groups:
            pg["lr"] = lr_now

        # ============================================================
        # (1) 正确密钥 l=3 重建
        #   2D: d1 重建 A (单平面)
        #   3D: d1 重建 A + d2/d3 散斑 + 一致性
        # ============================================================
        if is_jittered or is_axial:
            with torch.no_grad():
                fields_clean = model.forward_clean(beam_key, use_ste_quant=use_ste, levels=QUANT_LEVELS)
                I_key_clean = [intensity_norm(f.abs() ** 2) for f in fields_clean]
            fields_key = model(beam_key, dx=dx_j, dy=dy_j,
                               dz_layers=dz_layers, dz_outputs=dz_outputs,
                               use_ste_quant=use_ste, levels=QUANT_LEVELS)
        else:
            fields_key = model.forward_clean(beam_key, use_ste_quant=use_ste, levels=QUANT_LEVELS)
        I_key = [intensity_norm(f.abs() ** 2) for f in fields_key]

        # 主平面 (d1) 重建 A: MSE + SSIM
        mse_k = ((I_key[0] - target_A) ** 2).mean()
        gamma_eff = 0.0 if it < stage1 else gamma
        ssim_k = ssim_loss(I_key[0], target_A)
        loss_key = alpha * mse_k + (1 - alpha) * ssim_k * gamma_eff

        # 3D 专属: d2/d3 散斑约束
        if IS_3D:
            loss_key = loss_key + speckle_plane_loss(I_key[1], target_A, target_B, tv_weight)
            loss_key = loss_key + speckle_plane_loss(I_key[2], target_A, target_B, tv_weight)

        # 一致性损失 (抖动输出 ≈ 干净输出, 防模糊坍塌)
        if is_jittered or is_axial:
            cons = consistency_loss(I_key[0], I_key_clean[0].detach())
            if IS_3D:
                cons = cons + consistency_loss(I_key[1], I_key_clean[1].detach()) \
                            + consistency_loss(I_key[2], I_key_clean[2].detach())
            loss_key = loss_key + lambda_consist * cons

        # ---- Key 锚定 (Stage1 末快照, 指数衰减释放) ----
        if it == stage1 - 1:
            with torch.no_grad():
                model.eval()
                anchor_fields = model.forward_clean(beam_key)
                I_key_anchor = [intensity_norm(f.abs() ** 2).detach().clone() for f in anchor_fields]
                model.train()
        if it >= stage1 and I_key_anchor is not None:
            lambda_anchor = lambda_anchor_base * math.exp(-(it - stage1) / anchor_decay_tau)
            loss_anchor = sum(((I_key[i] - I_key_anchor[i]) ** 2).mean()
                              for i in range(NUM_OUTPUT_PLANES))
        else:
            lambda_anchor = 0.0
            loss_anchor = torch.zeros((), device=DEVICE)

        # ============================================================
        # (2) 3D 专属: 诱饵密钥 l=-3 重建 B
        #   2D 模式完全跳过
        #   v6.3: 诱饵预热 (decoy_preheat_start ≤ it < stage1 期间低权重注入)
        # ============================================================
        if IS_3D and it >= decoy_preheat_start:
            # 预热阶段标志: decoy_preheat_start ≤ it < stage1
            is_preheat = (it < stage1)
            # 预热期 decoy 权重渐进增长: preheat_weight → 1.0 (stage1 时达到正常权重)
            if is_preheat:
                progress = (it - decoy_preheat_start) / max(1, stage1 - decoy_preheat_start)
                decoy_w = decoy_preheat_weight + (1.0 - decoy_preheat_weight) * progress
            else:
                decoy_w = 1.0

            if is_jittered or is_axial:
                with torch.no_grad():
                    fields_dec_clean = model.forward_clean(beam_decoy, use_ste_quant=use_ste, levels=QUANT_LEVELS)
                    I_dec_clean = [intensity_norm(f.abs() ** 2) for f in fields_dec_clean]
                fields_dec = model(beam_decoy, dx=dx_j, dy=dy_j,
                                   dz_layers=dz_layers, dz_outputs=dz_outputs,
                                   use_ste_quant=use_ste, levels=QUANT_LEVELS)
            else:
                fields_dec = model.forward_clean(beam_decoy, use_ste_quant=use_ste, levels=QUANT_LEVELS)
            I_dec = [intensity_norm(f.abs() ** 2) for f in fields_dec]

            mse_d = ((I_dec[1] - target_B) ** 2).mean()
            ssim_d = ssim_loss(I_dec[1], target_B)
            rho_dec_b = correlation_coef(I_dec[1], target_B)
            loss_decoy = (alpha * mse_d + (1 - alpha) * ssim_d * gamma_eff
                          + 0.15 * (1.0 - rho_dec_b))
            # v6.3: d1/d3 散斑约束减量 (decoy_speckle_weight < 1.0, 避免过度压制 decoy 能量)
            loss_decoy = loss_decoy + decoy_speckle_weight * speckle_plane_loss(I_dec[0], target_A, target_B, tv_weight)
            loss_decoy = loss_decoy + decoy_speckle_weight * speckle_plane_loss(I_dec[2], target_A, target_B, tv_weight)
            # 一致性损失
            if is_jittered or is_axial:
                loss_decoy = loss_decoy + lambda_consist * (
                    consistency_loss(I_dec[0], I_dec_clean[0].detach()) +
                    consistency_loss(I_dec[1], I_dec_clean[1].detach()) +
                    consistency_loss(I_dec[2], I_dec_clean[2].detach())
                )
            # v6.3: 预热期 decoy 损失乘以渐进权重
            if is_preheat:
                loss_decoy = decoy_w * loss_decoy
        else:
            # 2D 模式或预热前: 无 decoy 损失
            I_dec = ([intensity_norm(f.abs() ** 2) for f in model.forward_clean(beam_decoy)]
                     if (IS_3D and beam_decoy is not None) else None)
            loss_decoy = torch.zeros((), device=DEVICE)

        # ============================================================
        # (3) 未授权密钥散斑惩罚
        #   2D: 单平面散斑; 3D: 三平面散斑
        # ============================================================
        if it >= stage2:
            loss_speckle = 0.0
            n_w = min(3, len(beams_wrong))
            idxs = np.random.choice(len(beams_wrong), n_w, replace=False)
            for idx in idxs:
                fields_w = model(beams_wrong[idx], dx=dx_j, dy=dy_j,
                                 dz_layers=dz_layers, dz_outputs=dz_outputs,
                                 use_ste_quant=use_ste, levels=QUANT_LEVELS)
                for f_w in fields_w:  # 2D: 1 平面; 3D: 3 平面
                    I_w = intensity_norm(f_w.abs() ** 2)
                    loss_speckle = loss_speckle + speckle_plane_loss(I_w, target_A, target_B, tv_weight)
            loss_speckle = loss_speckle / n_w
        else:
            loss_speckle = torch.zeros((), device=DEVICE)

        # ============================================================
        # (4) 3D 专属: 交叉去相关 (|ρ| 形式)
        #   2D 模式 delta=0, 屏蔽
        # ============================================================
        if IS_3D and it >= stage1 and delta > 0:
            rho_k_b = correlation_coef(I_key[0], target_B)
            rho_d_a = correlation_coef(I_dec[1], target_A)
            loss_cross = rho_k_b.abs() + rho_d_a.abs()
        else:
            loss_cross = torch.zeros((), device=DEVICE)

        # ============================================================
        # (5) 3D 专属: 空间正交化 (key d1 与 decoy d2 图像正交)
        #   2D 模式 lambda_orth=0, 屏蔽
        # ============================================================
        if IS_3D and it >= stage1 and lambda_orth > 0:
            loss_orth = orthogonality_loss(I_key[0], I_dec[1])
        else:
            loss_orth = torch.zeros((), device=DEVICE)

        # ---- (6) 相位 TV 平滑 (双模式共用) ----
        loss_phase_tv = sum(phase_tv(pl) for pl in model.phase_layers)

        # ---- (7) 软量化损失 (双模式共用, 8 阶) ----
        loss_quant = sum(soft_quant_loss(pl, QUANT_LEVELS) for pl in model.phase_layers)

        # ---- (8) EMA 动态权重 ----
        with torch.no_grad():
            ema["key"] = ema_decay * ema["key"] + (1 - ema_decay) * max(loss_key.item(), 1e-4)
            if IS_3D and it >= decoy_preheat_start:
                ema["decoy"] = ema_decay * ema["decoy"] + (1 - ema_decay) * max(loss_decoy.item(), 1e-4)
            if it >= stage2:
                ema["speckle"] = ema_decay * ema["speckle"] + (1 - ema_decay) * max(loss_speckle.item(), 1e-4)
        active_sum = ema["key"]
        n_active = 1
        # v6.3: 预热期 decoy 也参与 EMA (从 decoy_preheat_start 开始)
        decoy_active = IS_3D and it >= decoy_preheat_start
        if decoy_active:
            active_sum += ema["decoy"]; n_active += 1
        if it >= stage2:
            active_sum += ema["speckle"]; n_active += 1
        active_sum += 1e-6
        w_k = max(0.5, n_active * ema["key"] / active_sum)
        w_d = max(0.3, n_active * ema["decoy"] / active_sum) if decoy_active else 0.0
        w_s = max(0.3, n_active * ema["speckle"] / active_sum) if it >= stage2 else 0.0

        # ---- 3D 专属 (9): 多任务梯度均衡 ----
        gb_wk, gb_wd = 1.0, 1.0
        if IS_3D:
            gb_active = grad_balance_enabled and it >= grad_balance_start
            gb_wk, gb_wd = balancer.update(loss_key.item(),
                                           loss_decoy.item() if decoy_active else 0.0,
                                           active=gb_active)
            if gb_active:
                w_k = math.sqrt(w_k * gb_wk)
                w_d = math.sqrt(w_d * gb_wd) if decoy_active else 0.0

        # ---- 总损失 ----
        loss = (w_k * loss_key + w_d * loss_decoy
                + beta * w_s * loss_speckle + delta * loss_cross
                + lambda_anchor * loss_anchor
                + lambda_orth * loss_orth
                + lambda_ptv * loss_phase_tv
                + lambda_quant * loss_quant)
        loss.backward()
        optimizer.step()

        # ---- 记录 ----
        history["total"].append(loss.item())
        history["key"].append(loss_key.item())
        history["decoy"].append(loss_decoy.item())
        history["speckle"].append(loss_speckle.item())
        history["cross"].append(loss_cross.item())
        history["orth"].append((lambda_orth * loss_orth).item())
        history["ptv"].append((lambda_ptv * loss_phase_tv).item())
        history["quant"].append((lambda_quant * loss_quant).item())
        history["anchor"].append((lambda_anchor * loss_anchor).item())
        history["lr"].append(lr_now)
        history["wk"].append(w_k); history["wd"].append(w_d); history["ws"].append(w_s)
        history["jitter"].append(jitter_amp)
        history["lambda_quant"].append(lambda_quant)
        history["ste"].append(1 if use_ste else 0)
        history["axial"].append(1 if is_axial else 0)
        history["gb_wk"].append(gb_wk); history["gb_wd"].append(gb_wd)

        # ---- 进度打印 (双模式分支) ----
        if (it + 1) % 50 == 0 or it == 0 or it == stage1 or it == stage2 \
           or it == stage1 + 30 or it == stage2 + 30 or it == quant_start \
           or it == ste_start or it == decoy_preheat_start:
            # v6.3: 预热期显示 "S1+预" 标签
            if it < decoy_preheat_start:
                tag = "S1"
            elif it < stage1:
                tag = "S1+预"
            elif it < stage2:
                tag = "S2"
            else:
                tag = "S3"
            if IS_3D:
                ste_tag = "+STE" if use_ste else ""
                ax_tag = "+AX" if is_axial else ""
                print(f"[Iter {it+1:4d}|{tag}{ste_tag}{ax_tag}] total={loss.item():.5f} "
                      f"key={loss_key.item():.5f} decoy={loss_decoy.item():.5f} "
                      f"speckle={loss_speckle.item():.5f} cross={loss_cross.item():.5f} "
                      f"orth={(lambda_orth * loss_orth).item():.5f} "
                      f"quant={(lambda_quant * loss_quant).item():.5f} "
                      f"ptv={(lambda_ptv * loss_phase_tv).item():.6f} "
                      f"J={jitter_amp:.1f} lr={lr_now:.6f} "
                      f"w=[{w_k:.2f},{w_d:.2f},{w_s:.2f}] "
                      f"gb=[{gb_wk:.2f},{gb_wd:.2f}]")
            else:
                print(f"[Iter {it+1:4d}|{tag}] total={loss.item():.5f} "
                      f"key={loss_key.item():.5f} speckle={loss_speckle.item():.5f} "
                      f"quant={(lambda_quant * loss_quant).item():.5f} "
                      f"ptv={(lambda_ptv * loss_phase_tv).item():.6f} "
                      f"J={jitter_amp:.1f} lr={lr_now:.6f} "
                      f"w=[{w_k:.2f},0.00,{w_s:.2f}]")

    # ============================================================
    # 4. 物理实验验证 + 可视化 (双模式分支)
    # ============================================================
    if IS_3D:
        metrics = _evaluate_3d(model, beam_key, beam_decoy, beams_wrong,
                               target_A, target_B, N, stage1, stage2, quant_start, ste_start)
        _visualize_3d(history, metrics, model, beam_key, beam_decoy,
                      target_A, target_B, N, stage1, stage2, quant_start, ste_start)
    else:
        metrics = _evaluate_2d(model, beam_key, beams_wrong,
                               target_A, target_B, N, stage1, stage2, quant_start)
        _visualize_2d(history, metrics, model, beam_key,
                      target_A, target_B, N, stage1, stage2, quant_start)
    return history, metrics


# ============================================================
# 5a. 2D Baseline 验证模块 (单平面简化评估)
# ============================================================
def _evaluate_2d(model, beam_key, beams_wrong,
                 target_A, target_B, N, stage1, stage2, quant_start):
    """
    2D Baseline 物理实验验证 (单平面).

    验证项:
        (A) 理想对准 (无抖动)
        (B) 横向错位测试 (±1/±2 像素, 16种子)
        (C) 硬替换量化 (模拟物理 SLM 加载)
    """
    model.eval()
    beam_test = generate_oam_beam(N, L_TEST_WRONG).to(DEVICE)

    with torch.no_grad():
        T_A = target_A.cpu(); T_B = target_B.cpu()

        # ---- (A) 理想对准 ----
        f_key = model.forward_clean(beam_key)
        f_wrong = model.forward_clean(beam_test)
        I_key_ideal = [intensity_norm(f.abs() ** 2).cpu().numpy() for f in f_key]
        I_wrong_ideal = [intensity_norm(f.abs() ** 2).cpu().numpy() for f in f_wrong]

        # ---- (B) 横向物理错位测试: 16 种子统计 (J=1 + J=2 双级) ----
        n_seeds = 16
        jr2_key, jr2_wrong = [], []
        jr1_key, jr1_wrong = [], []
        I_key_jit = I_wrong_jit = None
        for s in range(n_seeds):
            torch.manual_seed(1000 + s)
            fk = model.forward_with_jitter(beam_key, jitter_max=2)
            fw = model.forward_with_jitter(beam_test, jitter_max=2)
            jr2_key.append(correlation_coef(intensity_norm(fk[0].abs()**2).cpu(), T_A).item())
            jr2_wrong.append(correlation_coef(intensity_norm(fw[0].abs()**2).cpu(), T_A).item())
            if s == n_seeds // 2:
                I_key_jit = [intensity_norm(f.abs()**2).cpu().numpy() for f in fk]
                I_wrong_jit = [intensity_norm(f.abs()**2).cpu().numpy() for f in fw]
            torch.manual_seed(2000 + s)
            fk1 = model.forward_with_jitter(beam_key, jitter_max=1)
            fw1 = model.forward_with_jitter(beam_test, jitter_max=1)
            jr1_key.append(correlation_coef(intensity_norm(fk1[0].abs()**2).cpu(), T_A).item())
            jr1_wrong.append(correlation_coef(intensity_norm(fw1[0].abs()**2).cpu(), T_A).item())

        # ---- (C) 硬替换量化评估 (模拟物理 SLM 加载) ----
        orig_phases = [pl.detach().clone() for pl in model.phase_layers]
        for pl in model.phase_layers:
            pl.data.copy_(quantize_phase(pl.detach(), QUANT_LEVELS))
        f_key_q = model.forward_clean(beam_key)
        f_wrong_q = model.forward_clean(beam_test)
        I_key_quant = [intensity_norm(f.abs() ** 2).cpu().numpy() for f in f_key_q]
        I_wrong_quant = [intensity_norm(f.abs() ** 2).cpu().numpy() for f in f_wrong_q]
        quant_errors = [(orig_phases[i] - quantize_phase(orig_phases[i], QUANT_LEVELS)).abs().mean().item()
                        for i in range(len(orig_phases))]
        for i, pl in enumerate(model.phase_layers):
            pl.data.copy_(orig_phases[i])

        # ---- 指标汇总 ----
        def metrics_2d(I_k, I_w):
            Ik0 = torch.from_numpy(I_k[0]); Iw0 = torch.from_numpy(I_w[0])
            return {
                "key_d1_A": correlation_coef(Ik0, T_A).item(),
                "key_d1_B": correlation_coef(Ik0, T_B).item(),
                "wrong_d1_A": correlation_coef(Iw0, T_A).item(),
                "wrong_C": speckle_contrast(Iw0).item(),
            }

        m_ideal = metrics_2d(I_key_ideal, I_wrong_ideal)
        m_quant = metrics_2d(I_key_quant, I_wrong_quant)
        m_jitter2 = {
            "key_d1_A": float(np.mean(jr2_key)), "key_d1_A_std": float(np.std(jr2_key)),
            "wrong_d1_A": float(np.mean(jr2_wrong)),
        }
        m_jitter1 = {
            "key_d1_A": float(np.mean(jr1_key)), "key_d1_A_std": float(np.std(jr1_key)),
            "wrong_d1_A": float(np.mean(jr1_wrong)),
        }
        phase_tv_vals = [phase_tv(pl.detach()).item() for pl in model.phase_layers]

    # ---- 2D 完整评估打印 ----
    spacings_mm = [d * 1e3 for d in PHYSICS["layer_spacings"]]
    print(f"\n===== 2D Baseline 物理实验验证 =====")
    print(f"--- 2D 系统配置 ---")
    print(f"  均匀层距 (mm): {[f'{d:.2f}' for d in spacings_mm]}")
    print(f"  量化阶数: {QUANT_LEVELS} (3-bit)")
    print(f"--- (A) 理想对准 (无抖动) ---")
    print(f"  key  l={L_KEY} @d1: ρ(A)={m_ideal['key_d1_A']:.4f}  ρ(B)={m_ideal['key_d1_B']:.4f}")
    print(f"  wrong l={L_TEST_WRONG} @d1: ρ(A)={m_ideal['wrong_d1_A']:.4f}  C={m_ideal['wrong_C']:.4f}")
    print(f"--- (B) 横向错位测试 (±2 像素, 16种子) ---")
    print(f"  key  @d1: ρ(A)={m_jitter2['key_d1_A']:.4f}±{m_jitter2['key_d1_A_std']:.4f}  "
          f"(Δ={m_jitter2['key_d1_A']-m_ideal['key_d1_A']:+.4f})")
    print(f"--- (B1) 横向错位测试 (±1 像素, 舒适范围) ---")
    print(f"  key  @d1: ρ(A)={m_jitter1['key_d1_A']:.4f}±{m_jitter1['key_d1_A_std']:.4f}  "
          f"(Δ={m_jitter1['key_d1_A']-m_ideal['key_d1_A']:+.4f})")
    print(f"--- (C) 硬替换量化 (模拟物理SLM加载) ---")
    print(f"  key  @d1: ρ(A)={m_quant['key_d1_A']:.4f}  (Δ={m_quant['key_d1_A']-m_ideal['key_d1_A']:+.4f})")
    print(f"--- (D) 相位片评估 ---")
    print(f"  相位 TV 平均={np.mean(phase_tv_vals):.4f}")
    print(f"  量化误差平均={np.mean(quant_errors):.4f} rad (8阶步长={2*math.pi/QUANT_LEVELS:.4f})")

    return {
        "ideal": m_ideal, "quant": m_quant,
        "jitter1": m_jitter1, "jitter2": m_jitter2,
        "I_key_ideal": I_key_ideal, "I_wrong_ideal": I_wrong_ideal,
        "I_key_jit": I_key_jit, "I_wrong_jit": I_wrong_jit,
        "I_key_quant": I_key_quant, "I_wrong_quant": I_wrong_quant,
        "quant_errors": quant_errors, "phase_tv_vals": phase_tv_vals,
    }


# ============================================================
# 5b. 3D Crypto v6.2 验证模块 (完整四层评估)
# ============================================================
def _evaluate_3d(model, beam_key, beam_decoy, beams_wrong,
                 target_A, target_B, N, stage1, stage2, quant_start, ste_start):
    """
    v6.2 三维多深度物理实验验证.

    验证项:
        (A) 理想对准 (无抖动)
        (B) 横向错位测试 (±2 像素, 16种子)
        (B1) 横向错位测试 (±1 像素, 舒适范围)
        (C) STE 硬量化后解密 (训练结束即量化, 零过渡降级)
        (D) v6 轴向容差测试 (±0.5mm 输出平面偏移)
        (E) 相位片评估 (TV + 量化误差)
    """
    model.eval()
    beam_test = generate_oam_beam(N, L_TEST_WRONG).to(DEVICE)

    with torch.no_grad():
        T_A = target_A.cpu(); T_B = target_B.cpu()

        # ---- (A) 理想对准 (无抖动) ----
        f_key = model.forward_clean(beam_key)
        f_dec = model.forward_clean(beam_decoy)
        f_wrong = model.forward_clean(beam_test)
        I_key_ideal = [intensity_norm(f.abs() ** 2).cpu().numpy() for f in f_key]
        I_dec_ideal = [intensity_norm(f.abs() ** 2).cpu().numpy() for f in f_dec]
        I_wrong_ideal = [intensity_norm(f.abs() ** 2).cpu().numpy() for f in f_wrong]

        # ---- (B) 横向物理错位测试: 16 种子统计 (J=1 + J=2 双级) ----
        n_seeds = 16
        jr2_key, jr2_dec, jr2_wrong = [], [], []
        jr1_key, jr1_dec, jr1_wrong = [], [], []
        I_key_jit = I_dec_jit = I_wrong_jit = None
        for s in range(n_seeds):
            torch.manual_seed(1000 + s)
            fk = model.forward_with_jitter(beam_key, jitter_max=2)
            fd = model.forward_with_jitter(beam_decoy, jitter_max=2)
            fw = model.forward_with_jitter(beam_test, jitter_max=2)
            jr2_key.append(correlation_coef(intensity_norm(fk[0].abs()**2).cpu(), T_A).item())
            jr2_dec.append(correlation_coef(intensity_norm(fd[1].abs()**2).cpu(), T_B).item())
            jr2_wrong.append(correlation_coef(intensity_norm(fw[0].abs()**2).cpu(), T_A).item())
            if s == n_seeds // 2:
                I_key_jit = [intensity_norm(f.abs()**2).cpu().numpy() for f in fk]
                I_dec_jit = [intensity_norm(f.abs()**2).cpu().numpy() for f in fd]
                I_wrong_jit = [intensity_norm(f.abs()**2).cpu().numpy() for f in fw]
            torch.manual_seed(2000 + s)
            fk1 = model.forward_with_jitter(beam_key, jitter_max=1)
            fd1 = model.forward_with_jitter(beam_decoy, jitter_max=1)
            fw1 = model.forward_with_jitter(beam_test, jitter_max=1)
            jr1_key.append(correlation_coef(intensity_norm(fk1[0].abs()**2).cpu(), T_A).item())
            jr1_dec.append(correlation_coef(intensity_norm(fd1[1].abs()**2).cpu(), T_B).item())
            jr1_wrong.append(correlation_coef(intensity_norm(fw1[0].abs()**2).cpu(), T_A).item())

        # ---- (C) v6 STE 硬量化后解密评估 ----
        # 方式1: STE 前向 (use_ste_quant=True, 前向离散, 相位参数仍连续)
        f_key_ste = model.forward_clean(beam_key, use_ste_quant=True, levels=QUANT_LEVELS)
        f_dec_ste = model.forward_clean(beam_decoy, use_ste_quant=True, levels=QUANT_LEVELS)
        f_wrong_ste = model.forward_clean(beam_test, use_ste_quant=True, levels=QUANT_LEVELS)
        I_key_ste = [intensity_norm(f.abs() ** 2).cpu().numpy() for f in f_key_ste]
        I_dec_ste = [intensity_norm(f.abs() ** 2).cpu().numpy() for f in f_dec_ste]
        I_wrong_ste = [intensity_norm(f.abs() ** 2).cpu().numpy() for f in f_wrong_ste]

        # 方式2: 硬替换 (直接将相位参数替换为量化值, 模拟物理 SLM 加载)
        orig_phases = [pl.detach().clone() for pl in model.phase_layers]
        for pl in model.phase_layers:
            pl.data.copy_(quantize_phase(pl.detach(), QUANT_LEVELS))
        f_key_q = model.forward_clean(beam_key)
        f_dec_q = model.forward_clean(beam_decoy)
        f_wrong_q = model.forward_clean(beam_test)
        I_key_quant = [intensity_norm(f.abs() ** 2).cpu().numpy() for f in f_key_q]
        I_dec_quant = [intensity_norm(f.abs() ** 2).cpu().numpy() for f in f_dec_q]
        I_wrong_quant = [intensity_norm(f.abs() ** 2).cpu().numpy() for f in f_wrong_q]
        quant_errors = [(orig_phases[i] - quantize_phase(orig_phases[i], QUANT_LEVELS)).abs().mean().item()
                        for i in range(len(orig_phases))]
        for i, pl in enumerate(model.phase_layers):
            pl.data.copy_(orig_phases[i])

        # ---- (D) v6 轴向容差测试 (±0.5mm 输出平面偏移, 8种子) ----
        axial_amp = JITTER["axial_jitter_amp"]
        n_axial_seeds = 8
        ax_key, ax_dec = [], []
        for s in range(n_axial_seeds):
            torch.manual_seed(3000 + s)
            dz_out = [float(np.clip(np.random.randn() * axial_amp * 0.5,
                                     -axial_amp, axial_amp)) for _ in range(3)]
            fk_ax = model.forward(beam_key, dz_outputs=dz_out)
            fd_ax = model.forward(beam_decoy, dz_outputs=dz_out)
            ax_key.append(correlation_coef(intensity_norm(fk_ax[0].abs()**2).cpu(), T_A).item())
            ax_dec.append(correlation_coef(intensity_norm(fd_ax[1].abs()**2).cpu(), T_B).item())

        # ---- 指标汇总 ----
        def metrics_3d(I_k, I_d, I_w):
            Ik0 = torch.from_numpy(I_k[0]); Id1 = torch.from_numpy(I_d[1])
            Iw0 = torch.from_numpy(I_w[0])
            return {
                "key_d1_A": correlation_coef(Ik0, T_A).item(),
                "key_d1_B": correlation_coef(Ik0, T_B).item(),
                "dec_d2_B": correlation_coef(Id1, T_B).item(),
                "dec_d2_A": correlation_coef(Id1, T_A).item(),
                "wrong_d1_A": correlation_coef(Iw0, T_A).item(),
                "wrong_C": speckle_contrast(Iw0).item(),
            }

        m_ideal = metrics_3d(I_key_ideal, I_dec_ideal, I_wrong_ideal)
        m_ste = metrics_3d(I_key_ste, I_dec_ste, I_wrong_ste)
        m_quant = metrics_3d(I_key_quant, I_dec_quant, I_wrong_quant)
        m_jitter2 = {
            "key_d1_A": float(np.mean(jr2_key)), "key_d1_A_std": float(np.std(jr2_key)),
            "dec_d2_B": float(np.mean(jr2_dec)), "dec_d2_B_std": float(np.std(jr2_dec)),
            "wrong_d1_A": float(np.mean(jr2_wrong)),
        }
        m_jitter1 = {
            "key_d1_A": float(np.mean(jr1_key)), "key_d1_A_std": float(np.std(jr1_key)),
            "dec_d2_B": float(np.mean(jr1_dec)), "dec_d2_B_std": float(np.std(jr1_dec)),
            "wrong_d1_A": float(np.mean(jr1_wrong)),
        }
        m_axial = {
            "key_d1_A": float(np.mean(ax_key)), "key_d1_A_std": float(np.std(ax_key)),
            "dec_d2_B": float(np.mean(ax_dec)), "dec_d2_B_std": float(np.std(ax_dec)),
        }
        phase_tv_vals = [phase_tv(pl.detach()).item() for pl in model.phase_layers]

    # ---- v6.2 完整评估打印 ----
    spacings_mm = [d * 1e3 for d in PHYSICS["layer_spacings"]]
    print(f"\n===== v6.2 三维多深度物理实验验证 =====")
    print(f"--- v6.2 系统配置 ---")
    print(f"  菲涅尔变间距 (mm): {[f'{d:.2f}' for d in spacings_mm]}")
    print(f"  STE硬量化: ste_start={ste_start}, 量化阶数={QUANT_LEVELS}")
    print(f"  轴向抖动训练: ±{axial_amp*1e3:.1f}mm")
    print(f"--- (A) 理想对准 (无抖动) ---")
    print(f"  key  l={L_KEY} @d1: ρ(A)={m_ideal['key_d1_A']:.4f}  ρ(B)={m_ideal['key_d1_B']:.4f}")
    print(f"  decoy l={L_DECOY} @d2: ρ(B)={m_ideal['dec_d2_B']:.4f}  ρ(A)={m_ideal['dec_d2_A']:.4f}")
    print(f"  wrong l={L_TEST_WRONG} @d1: ρ(A)={m_ideal['wrong_d1_A']:.4f}  C={m_ideal['wrong_C']:.4f}")
    print(f"--- (B) 横向错位测试 (±2 像素, 16种子) ---")
    print(f"  key  @d1: ρ(A)={m_jitter2['key_d1_A']:.4f}±{m_jitter2['key_d1_A_std']:.4f}  "
          f"(Δ={m_jitter2['key_d1_A']-m_ideal['key_d1_A']:+.4f})")
    print(f"  decoy@d2: ρ(B)={m_jitter2['dec_d2_B']:.4f}±{m_jitter2['dec_d2_B_std']:.4f}  "
          f"(Δ={m_jitter2['dec_d2_B']-m_ideal['dec_d2_B']:+.4f})")
    print(f"--- (B1) 横向错位测试 (±1 像素, 舒适范围) ---")
    print(f"  key  @d1: ρ(A)={m_jitter1['key_d1_A']:.4f}±{m_jitter1['key_d1_A_std']:.4f}  "
          f"(Δ={m_jitter1['key_d1_A']-m_ideal['key_d1_A']:+.4f})")
    print(f"  decoy@d2: ρ(B)={m_jitter1['dec_d2_B']:.4f}±{m_jitter1['dec_d2_B_std']:.4f}  "
          f"(Δ={m_jitter1['dec_d2_B']-m_ideal['dec_d2_B']:+.4f})")
    print(f"--- (C) v6 STE硬量化前向 (训练即量化, 零过渡降级) ---")
    print(f"  key  @d1: ρ(A)={m_ste['key_d1_A']:.4f}  (Δ={m_ste['key_d1_A']-m_ideal['key_d1_A']:+.4f})")
    print(f"  decoy@d2: ρ(B)={m_ste['dec_d2_B']:.4f}  (Δ={m_ste['dec_d2_B']-m_ideal['dec_d2_B']:+.4f})")
    print(f"--- (C1) v6 硬替换量化 (模拟物理SLM加载) ---")
    print(f"  key  @d1: ρ(A)={m_quant['key_d1_A']:.4f}  (Δ={m_quant['key_d1_A']-m_ideal['key_d1_A']:+.4f})")
    print(f"  decoy@d2: ρ(B)={m_quant['dec_d2_B']:.4f}  (Δ={m_quant['dec_d2_B']-m_ideal['dec_d2_B']:+.4f})")
    print(f"--- (D) v6 轴向容差测试 (±0.5mm 输出平面偏移, 8种子) ---")
    print(f"  key  @d1: ρ(A)={m_axial['key_d1_A']:.4f}±{m_axial['key_d1_A_std']:.4f}  "
          f"(Δ={m_axial['key_d1_A']-m_ideal['key_d1_A']:+.4f})")
    print(f"  decoy@d2: ρ(B)={m_axial['dec_d2_B']:.4f}±{m_axial['dec_d2_B_std']:.4f}  "
          f"(Δ={m_axial['dec_d2_B']-m_ideal['dec_d2_B']:+.4f})")
    print(f"--- (E) 相位片评估 ---")
    print(f"  相位 TV 平均={np.mean(phase_tv_vals):.4f}")
    print(f"  量化误差平均={np.mean(quant_errors):.4f} rad (8阶步长={2*math.pi/QUANT_LEVELS:.4f})")

    return {
        "ideal": m_ideal, "ste": m_ste, "quant": m_quant,
        "jitter1": m_jitter1, "jitter2": m_jitter2, "axial": m_axial,
        "I_key_ideal": I_key_ideal, "I_dec_ideal": I_dec_ideal, "I_wrong_ideal": I_wrong_ideal,
        "I_key_jit": I_key_jit, "I_dec_jit": I_dec_jit, "I_wrong_jit": I_wrong_jit,
        "I_key_ste": I_key_ste, "I_dec_ste": I_dec_ste, "I_wrong_ste": I_wrong_ste,
        "I_key_quant": I_key_quant, "I_dec_quant": I_dec_quant, "I_wrong_quant": I_wrong_quant,
        "quant_errors": quant_errors, "phase_tv_vals": phase_tv_vals,
    }


# ============================================================
# 6a. 2D Baseline 可视化模块 (3×3 中文矩阵)
# ============================================================
def _visualize_2d(history, metrics, model, beam_key,
                  target_A, target_B, N, stage1, stage2, quant_start):
    """
    2D Baseline 出版级 3×3 中文可视化矩阵.

    布局:
        行 1: 真明文 A | OAM 涡旋光束强度 | 多任务损失收敛曲线 (双 Y 轴)
        行 2: 正确密钥 l=+3 单平面解密 (d1) | 重建 vs 目标散点 | 重建差分图
        行 3: 未授权密钥 l=+7 防御散斑 | 第1层连续相位 | 第1层量化相位
    """
    T_A = target_A.cpu().numpy(); T_B = target_B.cpu().numpy()
    m_ideal = metrics["ideal"]; m_jit2 = metrics["jitter2"]; m_quant = metrics["quant"]

    # ---- 颜色与样式配置 ----
    COLOR_DECRYPT = "#2ECC71"   # 绿色: 正确解密面
    COLOR_DEFEND  = "#E74C3C"   # 红色: 防御散斑面
    COLOR_PHASE   = "#8E44AD"   # 紫色: 相位片
    LW_BOLD = 3.0
    LW_THIN = 1.5

    # ---- 创建 3×3 画布 ----
    fig, axes = plt.subplots(3, 3, figsize=(18, 18))
    fig.suptitle("二维 Baseline OAM-D²NN 全息加密系统 — 单平面解密可视化",
                 fontsize=20, fontweight="bold", y=0.995)

    def _draw_field(ax, img, cmap, title, border_color, lw, title_color=None,
                    fontsize=11, bold=False):
        ax.imshow(img, cmap=cmap)
        weight = "bold" if bold else "normal"
        tc = title_color if title_color else border_color
        ax.set_title(title, fontsize=fontsize, color=tc, fontweight=weight, pad=8)
        for spine in ax.spines.values():
            spine.set_edgecolor(border_color)
            spine.set_linewidth(lw)
        ax.set_xticks([]); ax.set_yticks([])

    # ============================================================
    # 第 1 行: 系统输入与参数
    # ============================================================
    # (1,1) 真明文 A
    _draw_field(axes[0, 0], T_A, "gray",
                "真明文 A\n（正确密钥解密目标）", "#34495E", LW_THIN, "#34495E", 12)

    # (1,2) OAM 涡旋光束强度
    with torch.no_grad():
        beam_key_I = (beam_key.abs() ** 2).cpu().numpy()
    _draw_field(axes[0, 1], beam_key_I, "inferno",
                f"输入 OAM 涡旋光束\n拓扑荷 l = +{L_KEY}（物理密钥）",
                "#34495E", LW_THIN, "#34495E", 12)

    # (1,3) 多任务损失收敛曲线 (双 Y 轴)
    ax_l = axes[0, 2]
    ax_lr = ax_l.twinx()
    ax_l.plot(history["total"], label="总损失", lw=2.0, color="#2C3E50")
    ax_l.plot(history["key"], label="真明文损失", alpha=0.85, color="#3498DB")
    ax_l.plot(history["speckle"], label="散斑正则", alpha=0.75, color="#9B59B6")
    ax_l.plot(history["anchor"], label="锚定损失", alpha=0.6, color="#F39C12", ls=":")
    ax_lr.plot(history["lr"], label="学习率 (热启动)", color="#E74C3C", lw=1.8, alpha=0.8)
    for s, name in [(stage1, "S2"), (stage2, "S3"), (quant_start, "量化")]:
        ax_l.axvline(s, color="gray", ls=":", alpha=0.5)
        ax_l.text(s, ax_l.get_ylim()[1]*0.95, name, fontsize=8, color="gray",
                  ha="center", va="top")
    ax_l.set_title("损失收敛曲线与 LR 热启动调度", fontsize=12,
                   color="#2C3E50", fontweight="bold", pad=8)
    ax_l.set_xlabel("训练步数", fontsize=10); ax_l.set_ylabel("损失 (对数)", fontsize=10)
    ax_lr.set_ylabel("学习率", fontsize=10, color="#E74C3C")
    ax_l.set_yscale("log")
    lines1, labels1 = ax_l.get_legend_handles_labels()
    lines2, labels2 = ax_lr.get_legend_handles_labels()
    ax_l.legend(lines1 + lines2, labels1 + labels2, fontsize=8, loc="upper right",
                ncol=2, framealpha=0.9)
    for spine in ax_l.spines.values():
        spine.set_edgecolor("#2C3E50"); spine.set_linewidth(LW_THIN)
    for spine in ax_lr.spines.values():
        spine.set_edgecolor("#E74C3C"); spine.set_linewidth(LW_THIN)

    # ============================================================
    # 第 2 行: 正确密钥 l=+3 单平面解密
    # ============================================================
    # (2,1) d1 解密面, 绿色加粗
    _draw_field(axes[1, 0], metrics["I_key_ideal"][0], "inferno",
                f"正确密钥解密 (d1=10mm)\n相关系数 ρ(A) = {m_ideal['key_d1_A']:.3f}\n"
                f"量化后 ρ = {m_quant['key_d1_A']:.3f}",
                COLOR_DECRYPT, LW_BOLD, COLOR_DECRYPT, 12, bold=True)

    # (2,2) 重建 vs 目标散点图
    ax_s = axes[1, 1]
    I_k_flat = metrics["I_key_ideal"][0].flatten()
    T_A_flat = T_A.flatten()
    # 下采样以加速绘制
    n_sample = min(5000, len(I_k_flat))
    idx = np.random.choice(len(I_k_flat), n_sample, replace=False)
    ax_s.scatter(T_A_flat[idx], I_k_flat[idx], s=2, alpha=0.3, color="#3498DB")
    max_val = max(T_A_flat.max(), I_k_flat.max())
    ax_s.plot([0, max_val], [0, max_val], 'r--', lw=1.5, label="理想重建 y=x")
    ax_s.set_xlabel("目标 A 强度", fontsize=10)
    ax_s.set_ylabel("重建强度", fontsize=10)
    ax_s.set_title(f"重建 vs 目标散点图\nρ = {m_ideal['key_d1_A']:.3f}",
                   fontsize=12, color=COLOR_DECRYPT, fontweight="bold", pad=8)
    ax_s.legend(fontsize=9, loc="upper left")
    for spine in ax_s.spines.values():
        spine.set_edgecolor(COLOR_DECRYPT); spine.set_linewidth(LW_BOLD)

    # (2,3) 重建差分图 (I_key - T_A)
    ax_d = axes[1, 2]
    diff = metrics["I_key_ideal"][0] - T_A
    im_d = ax_d.imshow(diff, cmap="RdBu_r", vmin=-0.5, vmax=0.5)
    ax_d.set_title(f"重建差分图 (重建 − 目标)\nMSE = {((diff)**2).mean():.4f}",
                   fontsize=12, color=COLOR_DECRYPT, fontweight="bold", pad=8)
    plt.colorbar(im_d, ax=ax_d, fraction=0.046, pad=0.04)
    for spine in ax_d.spines.values():
        spine.set_edgecolor(COLOR_DECRYPT); spine.set_linewidth(LW_BOLD)
    ax_d.set_xticks([]); ax_d.set_yticks([])

    # ============================================================
    # 第 3 行: 未授权密钥防御 + 相位片
    # ============================================================
    # (3,1) 防御散斑, 红色
    _draw_field(axes[2, 0], metrics["I_wrong_ideal"][0], "magma",
                f"未授权密钥防御散斑 (d1=10mm)\n对比度 C = {m_ideal['wrong_C']:.3f}\n"
                f"泄露 ρ(A) = {m_ideal['wrong_d1_A']:.3f}",
                COLOR_DEFEND, LW_BOLD, COLOR_DEFEND, 11, bold=True)

    # (3,2) 第 1 层连续相位片
    with torch.no_grad():
        phase_c0 = model.phase_layers[0].detach().cpu().numpy()
    _draw_field(axes[2, 1], phase_c0, "twilight",
                f"第 1 层连续相位片\n范围 [−π, π]\n（训练后平滑分布）",
                COLOR_PHASE, LW_THIN, COLOR_PHASE, 11)

    # (3,3) 第 1 层量化相位片 + 量化误差
    ax_p = axes[2, 2]
    with torch.no_grad():
        phase_q0 = quantize_phase(model.phase_layers[0].detach(), QUANT_LEVELS).cpu().numpy()
    im_p = ax_p.imshow(phase_q0, cmap="twilight", vmin=-math.pi, vmax=math.pi)
    ax_p.set_title(f"第 1 层量化相位片 (8阶)\n量化误差均值 = {np.mean(metrics['quant_errors']):.4f} rad\n"
                   f"（前向离散台阶: 0, π/4, ..., 7π/4）",
                   fontsize=11, color=COLOR_PHASE, fontweight="bold", pad=8)
    for spine in ax_p.spines.values():
        spine.set_edgecolor(COLOR_PHASE); spine.set_linewidth(LW_BOLD)
    ax_p.set_xticks([]); ax_p.set_yticks([])

    # ============================================================
    # 行标签 (左侧垂直大字)
    # ============================================================
    row_labels = ["系统输入\n与参数", "正确密钥\nl = +3", "未授权密钥\nl = +7"]
    row_colors = ["#2C3E50", COLOR_DECRYPT, COLOR_DEFEND]
    for i, (lab, col) in enumerate(zip(row_labels, row_colors)):
        fig.text(0.015, 0.80 - i * 0.27, lab, fontsize=16, fontweight="bold",
                 color=col, ha="center", va="center", rotation=90)

    # ============================================================
    # 底部图例
    # ============================================================
    fig.text(0.5, 0.015,
             "物理逻辑：绿色 = 正确解密面（高保真重建）  |  红色 = 防御散斑面（强力破解无效）  |  "
             "紫色 = 8阶离散化相位片（物理可制造）  ||  2D Baseline 模式: 单平面, 无 decoy 信道",
             fontsize=10, ha="center", color="#2C3E50", style="italic")

    plt.tight_layout(rect=[0.03, 0.03, 1, 0.985])
    out_png = "oam_d2nn_2d_baseline_result.png"
    plt.savefig(out_png, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"2D Baseline 中文可视化结果已保存: {out_png}")


# ============================================================
# 6b. 3D Crypto v6.2 出版级可视化模块 (4×3 中文矩阵)
# ============================================================
def _visualize_3d(history, metrics, model, beam_key, beam_decoy,
                  target_A, target_B, N, stage1, stage2, quant_start, ste_start):
    """
    v6.2 出版级 4×3 中文可视化矩阵.

    布局:
        行 1: 系统输入与参数 (真明文A | 诱饵明文B | 多任务损失收敛曲线)
        行 2: 正确密钥 l=+3 三维传播 (d1解密 | d2失焦散斑 | d3失焦散斑)
        行 3: 诱饵密钥 l=-3 三维传播 (d1失焦散斑 | d2解密 | d3失焦散斑)
        行 4: 未授权密钥 l=+7 防御 (d1防御散斑 | d2防御散斑 | 第1层量化相位+直方图)

    视觉编码:
        - 绿色边框: 正确解密面 (高保真重建)
        - 灰色边框: 失焦散斑面 (自动发散, 无信息)
        - 红色边框: 防御散斑面 (强力破解防御)
        - magma/inferno: 光场强度; twilight: 相位分布
    """
    T_A = target_A.cpu().numpy(); T_B = target_B.cpu().numpy()
    m_ideal = metrics["ideal"]; m_jit2 = metrics["jitter2"]
    m_ste = metrics["ste"]; m_quant = metrics["quant"]; m_axial = metrics["axial"]

    # ---- 颜色与样式配置 ----
    COLOR_DECRYPT = "#2ECC71"   # 绿色: 正确解密面
    COLOR_DEFOCUS = "#95A5A6"   # 灰色: 失焦散斑面
    COLOR_DEFEND  = "#E74C3C"   # 红色: 防御散斑面
    LW_BOLD = 3.0
    LW_THIN = 1.5

    # ---- 创建 4×3 画布 ----
    fig, axes = plt.subplots(4, 3, figsize=(18, 22))
    fig.suptitle("三维多深度 OAM-D²NN 全息加密系统 v6.2 — 三平面物理防御可视化",
                 fontsize=20, fontweight="bold", y=0.995)

    def _draw_field(ax, img, cmap, title, border_color, lw, title_color=None,
                    fontsize=11, bold=False):
        ax.imshow(img, cmap=cmap)
        weight = "bold" if bold else "normal"
        tc = title_color if title_color else border_color
        ax.set_title(title, fontsize=fontsize, color=tc, fontweight=weight, pad=8)
        for spine in ax.spines.values():
            spine.set_edgecolor(border_color)
            spine.set_linewidth(lw)
        ax.set_xticks([]); ax.set_yticks([])

    # ============================================================
    # 第 1 行: 系统输入与参数
    # ============================================================
    _draw_field(axes[0, 0], T_A, "gray",
                "真明文 A\n（正确密钥解密目标）", "#34495E", LW_THIN, "#34495E", 12)
    _draw_field(axes[0, 1], T_B, "gray",
                "诱饵明文 B\n（诱饵密钥解密目标）", "#34495E", LW_THIN, "#34495E", 12)

    # (1,3) 多任务损失收敛曲线 (双 Y 轴)
    ax_l = axes[0, 2]
    ax_lr = ax_l.twinx()
    ax_l.plot(history["total"], label="总损失", lw=2.0, color="#2C3E50")
    ax_l.plot(history["key"], label="真明文损失", alpha=0.85, color="#3498DB")
    ax_l.plot(history["decoy"], label="诱饵损失", alpha=0.85, color="#E67E22")
    ax_l.plot(history["speckle"], label="散斑正则", alpha=0.75, color="#9B59B6")
    ax_l.plot(history["cross"], label="去相关", alpha=0.7, color="#1ABC9C", ls="--")
    ax_l.plot(history["anchor"], label="锚定损失", alpha=0.6, color="#F39C12", ls=":")
    ax_lr.plot(history["lr"], label="学习率 (热启动)", color="#E74C3C", lw=1.8, alpha=0.8)
    for s, name in [(stage1, "S2"), (stage2, "S3"), (quant_start, "量化"), (ste_start, "STE")]:
        ax_l.axvline(s, color="gray", ls=":", alpha=0.5)
        ax_l.text(s, ax_l.get_ylim()[1]*0.95, name, fontsize=8, color="gray",
                  ha="center", va="top")
    if ste_start < len(history["total"]):
        ax_l.axvspan(ste_start, len(history["total"]), alpha=0.08, color="red")
    ax_l.set_title("多任务损失收敛曲线\n（含平滑热启动 LR 调度）", fontsize=12,
                   color="#2C3E50", fontweight="bold", pad=8)
    ax_l.set_xlabel("训练步数", fontsize=10); ax_l.set_ylabel("损失 (对数)", fontsize=10)
    ax_lr.set_ylabel("学习率", fontsize=10, color="#E74C3C")
    ax_l.set_yscale("log")
    lines1, labels1 = ax_l.get_legend_handles_labels()
    lines2, labels2 = ax_lr.get_legend_handles_labels()
    ax_l.legend(lines1 + lines2, labels1 + labels2, fontsize=7.5, loc="upper right",
                ncol=2, framealpha=0.9)
    for spine in ax_l.spines.values():
        spine.set_edgecolor("#2C3E50"); spine.set_linewidth(LW_THIN)
    for spine in ax_lr.spines.values():
        spine.set_edgecolor("#E74C3C"); spine.set_linewidth(LW_THIN)

    # ============================================================
    # 第 2 行: 正确密钥 l=+3 三维传播
    # ============================================================
    _draw_field(axes[1, 0], metrics["I_key_ideal"][0], "inferno",
                f"平面 1 (d1=10mm, 解密面)\n相关系数 ρ(A) = {m_ideal['key_d1_A']:.3f}\n"
                f"STE 量化后 ρ = {m_ste['key_d1_A']:.3f}",
                COLOR_DECRYPT, LW_BOLD, COLOR_DECRYPT, 12, bold=True)
    _draw_field(axes[1, 1], metrics["I_key_ideal"][1], "inferno",
                f"平面 2 (d2=20mm, 失焦散斑面)\n交叉泄露 ρ(B) = {m_ideal['key_d1_B']:.3f}",
                COLOR_DEFOCUS, LW_THIN, COLOR_DEFOCUS, 11)
    _draw_field(axes[1, 2], metrics["I_key_ideal"][2], "inferno",
                "平面 3 (d3=30mm, 失焦散斑面)\n（自动发散, 无信息）",
                COLOR_DEFOCUS, LW_THIN, COLOR_DEFOCUS, 11)

    # ============================================================
    # 第 3 行: 诱饵密钥 l=-3 三维传播
    # ============================================================
    _draw_field(axes[2, 0], metrics["I_dec_ideal"][0], "inferno",
                f"平面 1 (d1=10mm, 失焦散斑面)\n交叉泄露 ρ(A) = {m_ideal['dec_d2_A']:.3f}",
                COLOR_DEFOCUS, LW_THIN, COLOR_DEFOCUS, 11)
    _draw_field(axes[2, 1], metrics["I_dec_ideal"][1], "inferno",
                f"平面 2 (d2=20mm, 诱饵解密面)\n相关系数 ρ(B) = {m_ideal['dec_d2_B']:.3f}\n"
                f"STE 量化后 ρ = {m_ste['dec_d2_B']:.3f}",
                COLOR_DECRYPT, LW_BOLD, COLOR_DECRYPT, 12, bold=True)
    _draw_field(axes[2, 2], metrics["I_dec_ideal"][2], "inferno",
                "平面 3 (d3=30mm, 失焦散斑面)\n（自动发散, 无信息）",
                COLOR_DEFOCUS, LW_THIN, COLOR_DEFOCUS, 11)

    # ============================================================
    # 第 4 行: 未授权密钥 l=+7 强力破解防御
    # ============================================================
    _draw_field(axes[3, 0], metrics["I_wrong_ideal"][0], "magma",
                f"平面 1 防御散斑 (d1=10mm)\n对比度 C = {m_ideal['wrong_C']:.3f}\n"
                f"泄露 ρ(A) = {m_ideal['wrong_d1_A']:.3f}",
                COLOR_DEFEND, LW_BOLD, COLOR_DEFEND, 11, bold=True)
    Iw2 = metrics["I_wrong_ideal"][1]
    C_w2 = float(np.std(Iw2) / (np.mean(Iw2) + 1e-6))
    _draw_field(axes[3, 1], Iw2, "magma",
                f"平面 2 防御散斑 (d2=20mm)\n对比度 C = {C_w2:.3f}\n（强力破解无效）",
                COLOR_DEFEND, LW_BOLD, COLOR_DEFEND, 11, bold=True)

    # (4,3) 第 1 层相位片 8 阶量化分布
    ax_p = axes[3, 2]
    with torch.no_grad():
        phase_q0 = quantize_phase(model.phase_layers[0].detach(), QUANT_LEVELS).cpu().numpy()
    ax_p.imshow(phase_q0, cmap="twilight", vmin=-math.pi, vmax=math.pi)
    ax_p.set_title(f"第 1 层相位片 (8阶离散化)\n量化误差均值 = {np.mean(metrics['quant_errors']):.4f} rad\n"
                   f"（前向已凝聚至 0, π/4, ..., 7π/4 台阶）",
                   fontsize=11, color="#8E44AD", fontweight="bold", pad=8)
    for spine in ax_p.spines.values():
        spine.set_edgecolor("#8E44AD"); spine.set_linewidth(LW_BOLD)
    ax_p.set_xticks([]); ax_p.set_yticks([])

    # ============================================================
    # 行标签 (左侧垂直大字)
    # ============================================================
    row_labels = ["系统输入\n与参数", "正确密钥\nl = +3", "诱饵密钥\nl = −3", "未授权密钥\nl = +7"]
    row_colors = ["#2C3E50", COLOR_DECRYPT, COLOR_DECRYPT, COLOR_DEFEND]
    for i, (lab, col) in enumerate(zip(row_labels, row_colors)):
        fig.text(0.015, 0.795 - i * 0.205, lab, fontsize=16, fontweight="bold",
                 color=col, ha="center", va="center", rotation=90)

    # ============================================================
    # 底部物理防御逻辑图例
    # ============================================================
    fig.text(0.5, 0.015,
             "物理防御逻辑：绿色 = 正确解密面（高保真重建）  |  灰色 = 失焦散斑面（自动发散）  |  "
             "红色 = 防御散斑面（强力破解无效）  |  紫色 = 8阶离散化相位片（物理可制造）",
             fontsize=10, ha="center", color="#2C3E50", style="italic")

    plt.tight_layout(rect=[0.03, 0.03, 1, 0.985])
    out_png = "oam_d2nn_3d_chinese_result.png"
    plt.savefig(out_png, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"v6.2 中文可视化结果已保存: {out_png}")


# ============================================================
# 入口
# ============================================================
if __name__ == "__main__":
    train()

# -*- coding: utf-8 -*-
"""
train.py — 3D Multi-depth OAM-D²NN v6.2 主训练流水线
======================================================
v6.2 温和化修复 (针对 v6.1 key 信道过度压制的修正):

v6.1 问题: ratio_max=2.5 过于激进, gb=[0.65,1.35] 导致 key ρ(A) 0.54→0.20;
          lambda_ptv=1.5e-4 过低, 削弱 key 收敛.

v6.2 修正:
    1. ratio_max 2.5 → 1.5 (温和加权, 防止 key 崩溃)
    2. lambda_ptv 1.5e-4 → 2.5e-4 (折中 v6=3e-4 与 v6.1=1.5e-4)

保留 v6.1 修复:
    - 绝对值比驱动的 GradientBalancer (已修复 v6 趋势比失效)
    - Stage1=300, Stage2=750 (decoy 多 100 步独立收敛)

保留 v6 核心升级:

1. 菲涅尔变间隔层距 (Fresnel-scaled Layer Spacing):
   - 7 层间距按 d_n = d_base · 1.15^n 非线性排列 (8.0→18.5mm)
   - 提供更强的三维衍射多样性, 提升解密绝对相关系数

2. STE 直通估计器硬量化 (Straight-Through Estimator):
   - 最后 100 步 (iter 1100+) 启用硬量化前向
   - phase_q = quantize(phase) + (phase - phase.detach())
   - 前向 100% 离散台阶, 反向梯度直通, 实现零量化过渡降级

3. 抗抖动宽焦深训练 (Axial Depth-of-Focus Augmentation):
   - 横向: STN 亚像素抖动 (±2 像素)
   - 轴向: 层间距与输出平面距离 ±0.5mm 高斯扰动 (Stage3 启用)
   - 协同 TV 平滑: lambda_ptv 提升至 3e-4, 降低相位对错位敏感度

4. 多任务梯度均衡 (Simple Gradient Balance):
   - 趋势 EMA 跟踪 key/decoy loss 变化率
   - 停滞方自动加权, 缓解多深度任务梯度冲突

三维多深度物理防御 (三层平面):
    - 正确密钥 l=3   → d1=10mm 重建真明文 A, d2/d3 自动发散为散斑
    - 诱饵密钥 l=-3  → d2=20mm 重建诱饵明文 B, d1/d3 自动发散为散斑
    - 未授权密钥     → d1/d2/d3 三平面全散斑

Curriculum Learning 三阶段:
    Stage1 [0,   400) : 仅 key 重建 (d1→A) + key 散斑 (d2/d3), 无抖动
    Stage2 [400, 800) : + decoy 重建 (d2→B) + decoy 散斑 (d1/d3) + wrong 散斑
                        + 交叉去相关 + 空间正交化 + 梯度均衡, STN 横向抖动 J=1.0
    Stage3 [800,1200) : + 散斑正则全开 + 轴向抖动启用, STN 横向抖动 J=1.5→2.0
                        iter 1000+ 软量化, iter 1100+ STE 硬量化

运行: python train.py
"""

import math
import numpy as np
import torch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config import CONFIG
from models import D2NN_Decryptor, generate_oam_beam
from utils import (
    make_target_images, ssim_loss, lowfreq_tv, phase_tv,
    soft_quant_loss, quantize_phase, ste_quantize, correlation_coef,
    speckle_contrast, intensity_norm, orthogonality_loss, consistency_loss,
    GradientBalancer,
)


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
    """
    rho_a = correlation_coef(I, target_A).abs()
    rho_b = correlation_coef(I, target_B).abs()
    C = speckle_contrast(I)
    tv = lowfreq_tv(I)
    return rho_a + rho_b + (C - 1.0) ** 2 + tv_weight * tv


# ============================================================
# 3. v6 主训练函数
# ============================================================
def train(num_iter=T["num_iter"], alpha=T["alpha"], gamma=T["gamma"],
          beta=T["beta"], delta=T["delta"], tv_weight=T["tv_weight"],
          lambda_orth=T["lambda_orth"], lambda_ptv=T["lambda_ptv"],
          lambda_quant_max=QUANT["lambda_max"], lambda_consist=T["lambda_consist"],
          lr_init=T["lr_init"], lr_warmup_high=T["lr_warmup_high"]):
    """
    v6 3D 多深度 OAM-D²NN 主训练流水线.

    v6 新增参数由 CONFIG 自动注入:
        - 菲涅尔变间距 (config.PHYSICS["layer_spacings"])
        - 轴向抖动 (config.JITTER["axial_jitter_amp"])
        - STE 硬量化 (config.QUANT["ste_enabled"], ste_start=1100)
        - 梯度均衡 (config.TRAIN["grad_balance_enabled"])
        - lambda_ptv = 3e-4 (协同抗错位)
    """
    torch.manual_seed(42); np.random.seed(42)
    N = PHYSICS["grid_size"]
    num_layers = PHYSICS["num_layers"]
    stage1 = T["stage1"]
    stage2 = T["stage2"]
    quant_start = T["quant_start"]
    ste_start = QUANT["ste_start"]
    ste_enabled = QUANT["ste_enabled"]

    # ---- v6 配置 ----
    axial_jitter_amp = JITTER["axial_jitter_amp"]
    axial_jitter_start = JITTER["axial_jitter_start"]
    axial_p = JITTER["axial_p"]
    grad_balance_enabled = T["grad_balance_enabled"]
    grad_balance_start = T["grad_balance_start"]
    layer_spacings = PHYSICS["layer_spacings"]

    # ---- 目标图像 (真明文 A + 诱饵明文 B) ----
    target_A, target_B = make_target_images(N)
    target_A = target_A.to(DEVICE)
    target_B = target_B.to(DEVICE)

    # ---- v6 模型 (菲涅尔变间距) ----
    model = D2NN_Decryptor(N, layer_spacings=layer_spacings).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr_init)

    # ---- OAM 光束 ----
    beam_key = generate_oam_beam(N, L_KEY).to(DEVICE)
    beam_decoy = generate_oam_beam(N, L_DECOY).to(DEVICE)
    beams_wrong = [generate_oam_beam(N, lw).to(DEVICE) for lw in L_WRONG]

    # ---- decoy 信道编码器: 打破 l=±3 共轭对称 ----
    g = torch.Generator().manual_seed(2024)
    decoy_encoder = torch.exp(1j * ((torch.rand(N, N, generator=g) * 1.6 - 0.8))).to(DEVICE)
    beam_decoy = beam_decoy * decoy_encoder

    # ---- Key 锚定 ----
    I_key_anchor = None
    lambda_anchor_base = 1.0
    anchor_decay_tau = T["anchor_decay_tau"]

    # ---- v6 梯度均衡器 ----
    balancer = GradientBalancer(tau=T["grad_balance_tau"], ratio_max=T["grad_balance_ratio_max"])

    # ---- 动态权重 EMA ----
    ema = {"key": 1.0, "decoy": 1.0, "speckle": 1.0}
    ema_decay = T["ema_decay"]

    history = {"total": [], "key": [], "decoy": [], "speckle": [], "cross": [],
               "orth": [], "ptv": [], "quant": [], "anchor": [], "lr": [],
               "wk": [], "wd": [], "ws": [], "jitter": [], "lambda_quant": [],
               "ste": [], "axial": [], "gb_wk": [], "gb_wd": []}

    # ---- v6 启动信息 ----
    spacings_mm = [d * 1e3 for d in layer_spacings]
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

        # ---- v6 轴向抖动 (Stage3 启用, 拓宽焦深) ----
        dz_layers = None
        dz_outputs = None
        is_axial = False
        if (it >= axial_jitter_start and axial_jitter_amp > 0
                and np.random.random() < axial_p):
            is_axial = True
            # 层间距轴向扰动: 高斯分布, 截断到 ±axial_jitter_amp
            dz_layers = [float(np.clip(np.random.randn() * axial_jitter_amp * 0.5,
                                        -axial_jitter_amp, axial_jitter_amp))
                         for _ in range(num_layers)]
            # 输出平面轴向扰动
            dz_outputs = [float(np.clip(np.random.randn() * axial_jitter_amp * 0.5,
                                         -axial_jitter_amp, axial_jitter_amp))
                          for _ in range(3)]

        # ---- v6 STE 硬量化调度 (最后 100 步) ----
        use_ste = ste_enabled and (it >= ste_start)

        # ---- 软量化权重调度 (Stage3 后 200 步线性增长) ----
        if it < quant_start:
            lambda_quant = 0.0
        else:
            lambda_quant = lambda_quant_max * min(1.0, (it - quant_start) / max(1, num_iter - quant_start))

        # ---- LR Warm-Up 调度 ----
        lr_now = lr_schedule(it, stage1, stage2, num_iter, lr_init,
                             T["lr_warmup_low"], lr_warmup_high)
        for pg in optimizer.param_groups:
            pg["lr"] = lr_now

        # ---- (1) 正确密钥 l=3: d1 重建 A + d2/d3 散斑 + 一致性 ----
        # v6: 传入轴向扰动 + STE 量化标志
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

        # d1 重建 A: MSE + SSIM
        mse_k = ((I_key[0] - target_A) ** 2).mean()
        gamma_eff = 0.0 if it < stage1 else gamma
        ssim_k = ssim_loss(I_key[0], target_A)
        loss_key = alpha * mse_k + (1 - alpha) * ssim_k * gamma_eff
        # d2/d3 散斑约束
        loss_key = loss_key + speckle_plane_loss(I_key[1], target_A, target_B, tv_weight)
        loss_key = loss_key + speckle_plane_loss(I_key[2], target_A, target_B, tv_weight)
        # 一致性损失 (抖动输出 ≈ 干净输出, 防模糊坍塌)
        if is_jittered or is_axial:
            loss_key = loss_key + lambda_consist * (
                consistency_loss(I_key[0], I_key_clean[0].detach()) +
                consistency_loss(I_key[1], I_key_clean[1].detach()) +
                consistency_loss(I_key[2], I_key_clean[2].detach())
            )

        # ---- Key 锚定 (Stage1 末快照, 指数衰减释放) ----
        if it == stage1 - 1:
            with torch.no_grad():
                model.eval()
                anchor_fields = model.forward_clean(beam_key)
                I_key_anchor = [intensity_norm(f.abs() ** 2).detach().clone() for f in anchor_fields]
                model.train()
        if it >= stage1 and I_key_anchor is not None:
            lambda_anchor = lambda_anchor_base * math.exp(-(it - stage1) / anchor_decay_tau)
            loss_anchor = sum(((I_key[i] - I_key_anchor[i]) ** 2).mean() for i in range(3))
        else:
            lambda_anchor = 0.0
            loss_anchor = torch.zeros((), device=DEVICE)

        # ---- (2) 诱饵密钥 l=-3: d2 重建 B + d1/d3 散斑 ----
        if it >= stage1:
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
            # d1/d3 散斑约束
            loss_decoy = loss_decoy + speckle_plane_loss(I_dec[0], target_A, target_B, tv_weight)
            loss_decoy = loss_decoy + speckle_plane_loss(I_dec[2], target_A, target_B, tv_weight)
            # 一致性损失
            if is_jittered or is_axial:
                loss_decoy = loss_decoy + lambda_consist * (
                    consistency_loss(I_dec[0], I_dec_clean[0].detach()) +
                    consistency_loss(I_dec[1], I_dec_clean[1].detach()) +
                    consistency_loss(I_dec[2], I_dec_clean[2].detach())
                )
        else:
            I_dec = [intensity_norm(f.abs() ** 2) for f in model.forward_clean(beam_decoy)]
            loss_decoy = torch.zeros((), device=DEVICE)

        # ---- (3) 未授权密钥: d1/d2/d3 三平面全散斑 ----
        if it >= stage2:
            loss_speckle = 0.0
            n_w = min(3, len(beams_wrong))
            idxs = np.random.choice(len(beams_wrong), n_w, replace=False)
            for idx in idxs:
                fields_w = model(beams_wrong[idx], dx=dx_j, dy=dy_j,
                                 dz_layers=dz_layers, dz_outputs=dz_outputs,
                                 use_ste_quant=use_ste, levels=QUANT_LEVELS)
                for f_w in fields_w:
                    I_w = intensity_norm(f_w.abs() ** 2)
                    loss_speckle = loss_speckle + speckle_plane_loss(I_w, target_A, target_B, tv_weight)
            loss_speckle = loss_speckle / n_w
        else:
            loss_speckle = torch.zeros((), device=DEVICE)

        # ---- (4) 交叉去相关 (|ρ| 形式) ----
        if it >= stage1:
            rho_k_b = correlation_coef(I_key[0], target_B)
            rho_d_a = correlation_coef(I_dec[1], target_A)
            loss_cross = rho_k_b.abs() + rho_d_a.abs()
        else:
            loss_cross = torch.zeros((), device=DEVICE)

        # ---- (5) 空间正交化 (key d1 与 decoy d2 图像正交) ----
        if it >= stage1:
            loss_orth = orthogonality_loss(I_key[0], I_dec[1])
        else:
            loss_orth = torch.zeros((), device=DEVICE)

        # ---- (6) 相位 TV 平滑 (v6: lambda_ptv=3e-4) ----
        loss_phase_tv = sum(phase_tv(pl) for pl in model.phase_layers)

        # ---- (7) 软量化损失 (8 阶) ----
        loss_quant = sum(soft_quant_loss(pl, QUANT_LEVELS) for pl in model.phase_layers)

        # ---- (8) EMA 动态权重 ----
        with torch.no_grad():
            ema["key"] = ema_decay * ema["key"] + (1 - ema_decay) * max(loss_key.item(), 1e-4)
            if it >= stage1:
                ema["decoy"] = ema_decay * ema["decoy"] + (1 - ema_decay) * max(loss_decoy.item(), 1e-4)
            if it >= stage2:
                ema["speckle"] = ema_decay * ema["speckle"] + (1 - ema_decay) * max(loss_speckle.item(), 1e-4)
        active_sum = ema["key"]
        n_active = 1
        if it >= stage1:
            active_sum += ema["decoy"]; n_active += 1
        if it >= stage2:
            active_sum += ema["speckle"]; n_active += 1
        active_sum += 1e-6
        w_k = max(0.5, n_active * ema["key"] / active_sum)
        w_d = max(0.3, n_active * ema["decoy"] / active_sum) if it >= stage1 else 0.0
        w_s = max(0.3, n_active * ema["speckle"] / active_sum) if it >= stage2 else 0.0

        # ---- v6 (9) 多任务梯度均衡: 趋势驱动调整 w_k/w_d ----
        gb_active = grad_balance_enabled and it >= grad_balance_start
        gb_wk, gb_wd = balancer.update(loss_key.item(), loss_decoy.item() if it >= stage1 else 0.0,
                                        active=gb_active)
        if gb_active:
            # 用梯度均衡权重调制 EMA 权重 (几何平均, 平滑过渡)
            w_k = math.sqrt(w_k * gb_wk)
            w_d = math.sqrt(w_d * gb_wd) if it >= stage1 else 0.0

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

        if (it + 1) % 50 == 0 or it == 0 or it == stage1 or it == stage2 \
           or it == stage1 + 30 or it == stage2 + 30 or it == quant_start \
           or it == ste_start:
            tag = "S1" if it < stage1 else ("S2" if it < stage2 else "S3")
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

    # ============================================================
    # 4. v6 物理实验验证模块
    # ============================================================
    metrics = _evaluate(model, beam_key, beam_decoy, beams_wrong,
                       target_A, target_B, N, stage1, stage2, quant_start, ste_start)
    _visualize(history, metrics, model, beam_key, beam_decoy,
               target_A, target_B, N, stage1, stage2, quant_start, ste_start)
    return history, metrics


# ============================================================
# 5. v6 验证模块 (理想 + J=1 + J=2 + STE量化 + 轴向容差)
# ============================================================
def _evaluate(model, beam_key, beam_decoy, beams_wrong,
              target_A, target_B, N, stage1, stage2, quant_start, ste_start):
    """
    v6 三维多深度物理实验验证.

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
        # v6: 训练最后100步已用STE, 相位已凝聚. 这里同时评估 STE前向 与 硬替换 两种方式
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

    # ---- v6 完整评估打印 ----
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
# 6. v6 可视化模块 (3×3 多深度大图)
# ============================================================
def _visualize(history, metrics, model, beam_key, beam_decoy,
               target_A, target_B, N, stage1, stage2, quant_start, ste_start):
    """v6 3×3 多深度可视化: 三平面解密 + STE量化相位 + 错位测试 + Loss 曲线."""
    fig, axes = plt.subplots(3, 3, figsize=(16, 14))
    T_A = target_A.cpu().numpy(); T_B = target_B.cpu().numpy()
    m_ideal = metrics["ideal"]; m_jit2 = metrics["jitter2"]; m_jit1 = metrics["jitter1"]
    m_ste = metrics["ste"]; m_quant = metrics["quant"]; m_axial = metrics["axial"]

    # Row 0: target_A | key d1 (重建A) | key d2 (散斑)
    axes[0, 0].imshow(T_A, cmap="gray")
    axes[0, 0].set_title("Real Plaintext A")
    axes[0, 1].imshow(metrics["I_key_ideal"][0], cmap="gray")
    axes[0, 1].set_title(f"Key l={L_KEY} @d1 (10mm)\n"
                         f"ρ(A)={m_ideal['key_d1_A']:.3f} ρ(B)={m_ideal['key_d1_B']:.3f}")
    axes[0, 2].imshow(metrics["I_key_ideal"][1], cmap="gray")
    axes[0, 2].set_title(f"Key l={L_KEY} @d2 (20mm, speckle)\n"
                         f"(auto-divergence plane)")

    # Row 1: target_B | decoy d2 (重建B) | decoy d1 (散斑)
    axes[1, 0].imshow(T_B, cmap="gray")
    axes[1, 0].set_title("Decoy Plaintext B")
    axes[1, 1].imshow(metrics["I_dec_ideal"][1], cmap="gray")
    axes[1, 1].set_title(f"Decoy l={L_DECOY} @d2 (20mm)\n"
                         f"ρ(B)={m_ideal['dec_d2_B']:.3f} ρ(A)={m_ideal['dec_d2_A']:.3f}")
    axes[1, 2].imshow(metrics["I_dec_ideal"][0], cmap="gray")
    axes[1, 2].set_title(f"Decoy l={L_DECOY} @d1 (10mm, speckle)\n"
                         f"(auto-divergence plane)")

    # Row 2: wrong d1 (散斑) | v6 量化相位 | Loss 曲线
    axes[2, 0].imshow(metrics["I_wrong_ideal"][0], cmap="gray")
    axes[2, 0].set_title(f"Wrong l={L_TEST_WRONG} @d1 (speckle)\n"
                         f"ρ(A)={m_ideal['wrong_d1_A']:.3f} C={m_ideal['wrong_C']:.3f}\n"
                         f"J=2: ρ={m_jit2['key_d1_A']:.3f}±{m_jit2['key_d1_A_std']:.3f}\n"
                         f"v6轴向: ρ={m_axial['key_d1_A']:.3f}±{m_axial['key_d1_A_std']:.3f}")

    # v6 STE 量化后 SLM 相位纹理 (第 4 层中央 64×64 局部)
    with torch.no_grad():
        phase_q = quantize_phase(model.phase_layers[3].detach(), QUANT_LEVELS).cpu().numpy()
    center = N // 2; zoom = 32
    axes[2, 1].imshow(phase_q[center-zoom:center+zoom, center-zoom:center+zoom],
                      cmap="twilight", vmin=-math.pi, vmax=math.pi)
    axes[2, 1].set_title(f"v6 STE Quantized Phase (Layer4, {QUANT_LEVELS}-level)\n"
                         f"Mean quant err={np.mean(metrics['quant_errors']):.4f} rad\n"
                         f"STE key ρ(A)={m_ste['key_d1_A']:.3f}\n"
                         f"Quant key ρ(A)={m_quant['key_d1_A']:.3f}")

    # Loss 曲线 (含 quant + STE 标记)
    ax_loss = axes[2, 2]
    ax_loss.plot(history["total"], label="total", lw=1.5)
    ax_loss.plot(history["key"], label="key", alpha=0.7)
    ax_loss.plot(history["decoy"], label="decoy", alpha=0.7)
    ax_loss.plot(history["speckle"], label="speckle", alpha=0.7)
    ax_loss.plot(history["quant"], label="quant", alpha=0.9, lw=1.5)
    ax_loss.plot(history["anchor"], label="anchor", alpha=0.6, ls="--")
    for s in [stage1, stage2, quant_start, ste_start]:
        ax_loss.axvline(s, color="gray", ls=":", alpha=0.5)
    if ste_start < len(history["total"]):
        ax_loss.axvspan(ste_start, len(history["total"]), alpha=0.1, color="red",
                        label="STE region")
    ax_loss.set_title("v6.2 Loss curves (Fresnel+STE+Axial+MagGradBalance)")
    ax_loss.set_xlabel("iter"); ax_loss.set_ylabel("loss")
    ax_loss.legend(fontsize=7); ax_loss.set_yscale("log")

    for ax in [axes[0,0], axes[0,1], axes[0,2], axes[1,0], axes[1,1], axes[1,2], axes[2,0], axes[2,1]]:
        ax.axis("off")
    plt.tight_layout()
    out_png = "oam_d2nn_v6_2_result.png"
    plt.savefig(out_png, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"v6.2 结果已保存: {out_png}")


# ============================================================
# 入口
# ============================================================
if __name__ == "__main__":
    train()

# -*- coding: utf-8 -*-
"""
utils/losses.py — 损失函数与正则化约束集合 v6.1
===============================================
本模块汇集 3D 多深度 OAM-D²NN v6.1 系统训练所需的全部损失与评估函数:

图像重建损失:
    - ssim_loss          : 结构相似性损失 (1 - SSIM)
    - consistency_loss   : 一致性损失 (抖动输出 ≈ 干净输出, 自蒸馏防模糊坍塌)

物理约束损失:
    - lowfreq_tv         : 低频总变分 (抑制散斑低频结构)
    - phase_tv           : 相位片空间平滑正则化 (保证物理可制造性)
    - soft_quant_loss    : 软量化损失 sin(L/2·φ)², 驱动相位凝聚到离散台阶
    - quantize_phase     : 硬量化函数 (推理用, round 到最近台阶)
    - ste_quantize       : v6 STE 直通估计器硬量化 (前向离散, 反向梯度直通)
    - orthogonality_loss : 空间图像正交化 |ρ(I_key, I_dec)| (抑制交叉泄露)

v6.1 多任务梯度均衡:
    - GradientBalancer   : 绝对值比驱动的 key/decoy 自适应权重均衡器 (修复 v6 趋势比失效)

评估指标:
    - correlation_coef   : 皮尔逊相关系数 ρ
    - speckle_contrast   : 散斑对比度 C = σ/μ (理想散斑 C→1)
    - intensity_norm     : 强度归一化到 [0, 1]

辅助:
    - gaussian_blur      : 高斯模糊 (用于 SSIM 窗口与低频 TV)
"""

import math
import torch
import torch.nn.functional as F


# ============================================================
# 辅助: 高斯模糊 (Gaussian Blur)
# ============================================================
def gaussian_blur(img, sigma=1.0):
    """
    对 2D 张量施加高斯模糊 (可分离卷积实现).

    Parameters
    ----------
    img : torch.Tensor (N, N)
    sigma : float
        高斯标准差.

    Returns
    -------
    torch.Tensor (N, N)
    """
    radius = max(1, int(3 * sigma))
    ax = torch.arange(-radius, radius + 1, dtype=torch.float32)
    g = torch.exp(- ax ** 2 / (2 * sigma ** 2)); g = g / g.sum()
    k2d = (g[:, None] * g[None, :]).view(1, 1, 2 * radius + 1, 2 * radius + 1)
    return F.conv2d(img.view(1, 1, *img.shape), k2d, padding=radius).view(*img.shape)


def _gaussian_window(window_size=11, sigma=1.5, channels=1):
    """SSIM 用高斯窗口."""
    ax = torch.arange(window_size, dtype=torch.float32) - window_size // 2
    g = torch.exp(- ax ** 2 / (2 * sigma ** 2)); g = g / g.sum()
    w2d = (g[:, None] * g[None, :]).view(1, 1, window_size, window_size)
    return w2d.expand(channels, 1, window_size, window_size).contiguous()


# ============================================================
# 1. SSIM 损失 (Structural Similarity Index Loss)
# ============================================================
def ssim_loss(x, y, window_size=11, C1=0.01**2, C2=0.03**2):
    """
    结构相似性损失: L_ssim = 1 - SSIM(x, y).

    SSIM 衡量图像结构相似度, 对亮度/对比度/结构三维度加权.
    相比纯 MSE, SSIM 更符合人眼感知, 避免低对比度捷径.

    Parameters
    ----------
    x, y : torch.Tensor (N, N)
        归一化强度图.
    window_size : int
        高斯窗口大小.
    C1, C2 : float
        稳定性常数.

    Returns
    -------
    torch.Tensor (scalar)
    """
    x = x.unsqueeze(0).unsqueeze(0)
    y = y.unsqueeze(0).unsqueeze(0)
    win = _gaussian_window(window_size, 1.5, 1).to(x.device, dtype=x.dtype)
    mu_x = F.conv2d(x, win, padding=window_size // 2)
    mu_y = F.conv2d(y, win, padding=window_size // 2)
    mu_x2, mu_y2, mu_xy = mu_x ** 2, mu_y ** 2, mu_x * mu_y
    sigma_x2 = F.conv2d(x * x, win, padding=window_size // 2) - mu_x2
    sigma_y2 = F.conv2d(y * y, win, padding=window_size // 2) - mu_y2
    sigma_xy = F.conv2d(x * y, win, padding=window_size // 2) - mu_xy
    ssim_map = ((2 * mu_xy + C1) * (2 * sigma_xy + C2)) / \
               ((mu_x2 + mu_y2 + C1) * (sigma_x2 + sigma_y2 + C2))
    return 1.0 - ssim_map.mean()


# ============================================================
# 2. 一致性损失 (Consistency Loss) — 抗抖动自蒸馏
# ============================================================
def consistency_loss(I_jittered, I_clean):
    """
    一致性损失: L_consist = MSE(I_jittered, I_clean.detach()).

    抖动输出应接近干净输出 (自蒸馏), 防止网络坍塌到"对所有位移
    输出相同模糊平均"的退化解. 干净输出作为教师锚 (no_grad).

    Parameters
    ----------
    I_jittered : torch.Tensor
        抖动前向的强度输出 (有梯度).
    I_clean : torch.Tensor
        干净前向的强度输出 (建议传入时 detach).

    Returns
    -------
    torch.Tensor (scalar)
    """
    return ((I_jittered - I_clean) ** 2).mean()


# ============================================================
# 3. 低频总变分 (Low-frequency Total Variation)
# ============================================================
def lowfreq_tv(I, sigma=4.0):
    """
    低频总变分: 抑制散斑图像的低频结构, 促进均匀散斑.

    先高斯模糊提取低频分量, 再计算其空间梯度 L1 范数.

    Parameters
    ----------
    I : torch.Tensor (N, N)
    sigma : float
        低通截止 (高斯模糊 sigma).

    Returns
    -------
    torch.Tensor (scalar)
    """
    I_blur = gaussian_blur(I, sigma=sigma)
    dx = I_blur[:, 1:] - I_blur[:, :-1]
    dy = I_blur[1:, :] - I_blur[:-1, :]
    return dx.abs().mean() + dy.abs().mean()


# ============================================================
# 4. 相位片平滑正则化 (Phase Smoothness TV)
# ============================================================
def phase_tv(phase_layer):
    """
    相位片空间平滑 TV 正则化: 保证相位片物理可制造, 避免无序棋盘格.

    L_ptv = mean(|∂φ/∂x|) + mean(|∂φ/∂y|)

    Parameters
    ----------
    phase_layer : torch.Tensor (N, N)
        单层相位片.

    Returns
    -------
    torch.Tensor (scalar)
    """
    dx = phase_layer[:, 1:] - phase_layer[:, :-1]
    dy = phase_layer[1:, :] - phase_layer[:-1, :]
    return dx.abs().mean() + dy.abs().mean()


# ============================================================
# 5. 量化感知训练 (Quantization-Aware Training)
# ============================================================
def soft_quant_loss(phase, levels=8):
    """
    软量化损失: L_quant = mean( sin(L/2 · φ)² ).

    对 L 阶量化台阶 (φ = 2πk/L) 产生零极小值约束.
    L=8 时, sin(4φ)² 在 φ = 0, π/4, π/2, ..., 7π/4 处为零.
    物理意义: 驱使连续相位向最近离散台阶凝聚, 实现量化感知训练.

    Parameters
    ----------
    phase : torch.Tensor
        相位片.
    levels : int
        量化阶数.

    Returns
    -------
    torch.Tensor (scalar)
    """
    return (torch.sin(0.5 * levels * phase) ** 2).mean()


def quantize_phase(phase, levels=8):
    """
    硬量化: 将连续相位 [-π, π] 离散到 levels 阶台阶 (推理用).

    量化步长 step = 2π/levels. 使用 round 到最近台阶,
    并折叠回 [-π, π] 范围.

    Parameters
    ----------
    phase : torch.Tensor
        连续相位.
    levels : int
        量化阶数.

    Returns
    -------
    torch.Tensor
        离散化后的相位.
    """
    step = 2.0 * math.pi / levels
    q = torch.round(phase / step) * step
    q = ((q + math.pi) % (2 * math.pi)) - math.pi
    return q


# ============================================================
# 5b. v6 STE 直通估计器硬量化 (Straight-Through Estimator)
# ============================================================
def ste_quantize(phase, levels=8):
    """
    v6 STE 直通估计器硬量化: 前向离散台阶, 反向梯度直通.

    公式:
        phase_q = quantize_phase(phase) + (phase - phase.detach())

    数学原理:
        - 前向 (数值): phase - phase.detach() = 0, 故 phase_q = quantize_phase(phase)
          → 输出为 100% 离散的 8 阶台阶值
        - 反向 (梯度): d(quantize_phase)/d(phase) = 0 (round 不可微),
          d(phase)/d(phase) = 1, d(phase.detach())/d(phase) = 0
          → d(phase_q)/d(phase) = 0 + 1 - 0 = 1 (梯度直通, 恒等映射)

    物理意义:
        - 训练最后 100 步启用, 强制相位片在前向传播时完全凝聚到离散台阶
        - 反向传播保留完整梯度, 网络仍可继续优化重建质量
        - 实现"零量化过渡性能降级": 训练结束即量化完成, 无需后处理

    Parameters
    ----------
    phase : torch.Tensor
        连续相位 (可学习参数, requires_grad=True).
    levels : int
        量化阶数 (默认 8, 即 3-bit).

    Returns
    -------
    torch.Tensor
        STE 量化后的相位: 前向为离散值, 反向梯度恒为 1.
    """
    quantized = quantize_phase(phase, levels)
    # 前向: quantized + 0 = quantized (离散台阶)
    # 反向: 0 + 1 - 0 = 1 (梯度直通)
    return quantized + (phase - phase.detach())


# ============================================================
# 6. 空间正交化损失 (Spatial Orthogonality Loss)
# ============================================================
def orthogonality_loss(I_key, I_decoy):
    """
    空间图像正交化: L_orth = |ρ(I_key, I_decoy)|.

    强制正确密钥输出与诱饵密钥输出在空间上正交 (相关性趋零),
    抑制交叉信息泄露. 使用 |ρ| 形式使梯度方向恒定.

    Parameters
    ----------
    I_key, I_decoy : torch.Tensor (N, N)
        两个密钥的强度输出.

    Returns
    -------
    torch.Tensor (scalar)
    """
    return correlation_coef(I_key, I_decoy).abs()


# ============================================================
# 7. 评估指标 (Evaluation Metrics)
# ============================================================
def intensity_norm(I):
    """强度归一化到 [0, 1]: I / max(I)."""
    return I / (I.max() + 1e-12)


def correlation_coef(a, b):
    """
    皮尔逊相关系数 ρ(a, b) = Σ((a-ā)(b-b̄)) / sqrt(Σ(a-ā)²·Σ(b-b̄)²).

    Parameters
    ----------
    a, b : torch.Tensor

    Returns
    -------
    torch.Tensor (scalar)
    """
    a = a - a.mean(); b = b - b.mean()
    return (a * b).sum() / torch.sqrt((a ** 2).sum() * (b ** 2).sum() + 1e-12)


def speckle_contrast(I, eps=1e-6):
    """
    散斑对比度 C = σ(I) / mean(I). 理想无序散斑 C → 1.

    Parameters
    ----------
    I : torch.Tensor
    eps : float
        数值稳定项.

    Returns
    -------
    torch.Tensor (scalar)
    """
    return I.std() / (I.mean() + eps)


# ============================================================
# 8. v6.1 多任务梯度均衡器 (Magnitude-based Gradient Balance)
# ============================================================
class GradientBalancer:
    """
    v6.1 基于损失绝对值比的自适应梯度均衡器.

    v6 问题诊断:
        - v6 使用"趋势比" (trend = 当前EMA / 上一步EMA) 驱动权重
        - 但 key/decoy 下降速率相似, trend_k ≈ trend_d ≈ 1.0
        - 导致 raw_ratio = trend_k/trend_d ≈ 1, gb=[1.00,1.00] 全程恒定
        - 均衡器完全失效, 无法补偿 decoy 绝对损失更高的停滞

    v6.1 修复:
        - 改用损失"绝对值比"驱动 (GradNorm / uncertainty weighting 简化版)
        - 当 decoy EMA loss > key EMA loss 时, 自动提高 w_d
        - 直接对标"哪一方损失更大就加权哪一方"的物理直觉
        - 混合少量趋势信号, 防止已收敛方被过度加权

    公式:
        raw_ratio = ema_decoy / ema_key   (>1: decoy 更大, 需提高 w_d)
        clamped   = clamp(raw_ratio, 1/ratio_max, ratio_max)
        w_d/w_k   = clamped,  w_k + w_d = 2  (总权重恒定)

    用法:
        balancer = GradientBalancer(tau=50, ratio_max=2.5)
        for it in range(num_iter):
            ...
            w_k, w_d = balancer.update(loss_key.item(), loss_decoy.item(), active=True)
            loss = w_k * loss_key + w_d * loss_decoy + ...

    Parameters
    ----------
    tau : float
        EMA 时间常数 (步), 越大越平滑.
    ratio_max : float
        最大权重比 (w_d/w_k 的上限), 防止一方完全压制.
    trend_blend : float
        趋势混合系数 [0,1], 0=纯绝对值, 1=纯趋势. v6.1 默认 0.2 (以绝对值为主).
    """

    def __init__(self, tau=50, ratio_max=2.5, trend_blend=0.2):
        self.tau = tau
        self.ratio_max = ratio_max
        self.trend_blend = trend_blend  # 趋势信号混合权重 (v6.1: 以绝对值为主)
        # EMA: 跟踪 loss 绝对值 (用于幅度比)
        self.ema_key = None
        self.ema_decoy = None
        # 趋势 EMA: 跟踪 loss 变化率 (辅助信号)
        self.ema_key_trend = 1.0
        self.ema_decoy_trend = 1.0
        self._prev_ema_key = None
        self._prev_ema_decoy = None
        self.alpha = 1.0 / (1.0 + tau)  # EMA 平滑系数

    def update(self, loss_key, loss_decoy, active=True):
        """
        更新 EMA 并返回自适应权重.

        Parameters
        ----------
        loss_key : float
            当前步 key loss (标量).
        loss_decoy : float
            当前步 decoy loss (标量).
        active : bool
            是否激活梯度均衡 (False 时返回默认 1:1 权重).

        Returns
        -------
        w_k, w_d : float
            key 与 decoy 的自适应权重 (w_k + w_d = 2).
        """
        if not active:
            return 1.0, 1.0

        # ---- EMA 更新 loss 绝对值 ----
        if self.ema_key is None:
            self.ema_key = max(loss_key, 1e-6)
            self.ema_decoy = max(loss_decoy, 1e-6)
        else:
            self.ema_key = (1 - self.alpha) * self.ema_key + self.alpha * max(loss_key, 1e-6)
            self.ema_decoy = (1 - self.alpha) * self.ema_decoy + self.alpha * max(loss_decoy, 1e-6)

        # ---- 趋势计算 (辅助信号: 当前EMA / 上一步EMA) ----
        if self._prev_ema_key is not None and self._prev_ema_key > 1e-8:
            self.ema_key_trend = self.ema_key / self._prev_ema_key
        if self._prev_ema_decoy is not None and self._prev_ema_decoy > 1e-8:
            self.ema_decoy_trend = self.ema_decoy / self._prev_ema_decoy
        self._prev_ema_key = self.ema_key
        self._prev_ema_decoy = self.ema_decoy

        # ---- v6.1 核心: 绝对值比驱动 (主信号) ----
        # ema_decoy > ema_key → decoy 损失更大/更停滞 → 提高 w_d
        mag_ratio = self.ema_decoy / (self.ema_key + 1e-8)

        # ---- 趋势比 (辅助信号, 防止已收敛方被过度加权) ----
        # trend_decoy > trend_key → decoy 下降慢/上升 → 也应提高 w_d
        trend_k = max(self.ema_key_trend, 0.5)
        trend_d = max(self.ema_decoy_trend, 0.5)
        trend_ratio = trend_d / (trend_k + 1e-8)

        # ---- 混合: 绝对值为主, 趋势为辅 ----
        raw_ratio = (1.0 - self.trend_blend) * mag_ratio + self.trend_blend * trend_ratio

        # ---- 限制权重比范围, 防止一方完全压制 ----
        clamped_ratio = max(1.0 / self.ratio_max, min(self.ratio_max, raw_ratio))

        # ---- 归一化: w_d/w_k = clamped_ratio, w_k + w_d = 2 ----
        w_k = 2.0 / (1.0 + clamped_ratio)
        w_d = 2.0 * clamped_ratio / (1.0 + clamped_ratio)

        return w_k, w_d

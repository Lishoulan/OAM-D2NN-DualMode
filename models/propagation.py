# -*- coding: utf-8 -*-
"""
models/propagation.py — 角谱传播与对准容差扰动
==============================================
本模块实现三维多深度 OAM-D²NN 系统的物理传播核心:

1. asm_propagate        : 角谱法 (Angular Spectrum Method) 自由空间传播,
                          支持任意传播距离 d, 倏逝波截断.
2. apply_jitter_stn     : STN 亚像素连续抖动 (训练用, 双线性插值, 可微),
                          模拟反射光路中对准漂移, 使网络学习平移不变性.
3. apply_jitter_roll    : 整数 2D 循环移位 (验证用, torch.roll),
                          模拟物理最坏对准错位, 能量守恒.
4. generate_oam_beam    : 生成携带轨道角动量 (OAM) 的拉盖尔-高斯光束,
                          E(r,θ) = exp(-r²/w₀²)·exp(i·l·θ), 拓扑荷 l 作为物理密钥.

物理参数通过 config.CONFIG["physics"] 统一传递, 保证模块间一致性.
"""

import math
import torch
import torch.nn.functional as F

from config import CONFIG, DTYPE

PHYSICS = CONFIG["physics"]


# ============================================================
# 1. 角谱法传播 (Angular Spectrum Method)
# ============================================================
def asm_propagate(field, d, wavelength=None, dx=None):
    """
    角谱法自由空间传播: E_out = IFFT{ FFT{E_in} · H(fx, fy; d) }.

    传递函数:
        H = exp( i·k·d·sqrt(1 - (λfx)² - (λfy)²) )
    其中 k = 2π/λ. 倏逝波分量 (根号内 < 0) 被截断为 0, 保证数值稳定.

    Parameters
    ----------
    field : torch.Tensor (complex)
        输入复振幅场, 形状 (N, N).
    d : float
        传播距离 (m).
    wavelength : float, optional
        波长 (m), 默认取配置值 532 nm.
    dx : float, optional
        像素间距 (m), 默认取配置值 10 μm.

    Returns
    -------
    torch.Tensor (complex)
        传播后的复振幅场, 形状 (N, N).
    """
    if wavelength is None:
        wavelength = PHYSICS["wavelength"]
    if dx is None:
        dx = PHYSICS["pixel_pitch"]

    N = field.shape[-1]
    fx = torch.fft.fftfreq(N, d=dx).to(field.device)
    FX, FY = torch.meshgrid(fx, fx, indexing="ij")
    k = 2.0 * math.pi / wavelength
    # 倏逝波截断: 根号内非负, 否则置零 (clamp min=0)
    tmp = torch.clamp(1.0 - (wavelength * FX) ** 2 - (wavelength * FY) ** 2, min=0.0)
    H = torch.exp(1j * k * d * torch.sqrt(tmp)).to(field.dtype)
    return torch.fft.ifft2(torch.fft.fft2(field) * H)


# ============================================================
# 2. 对准容差扰动 (Alignment Jitter)
# ============================================================
def apply_jitter_stn(field, dx, dy):
    """
    [训练用] STN 亚像素连续抖动 (空间变换网络, 双线性插值).

    对复振幅场的实部与虚部分别施加亚像素平移, 实现:
      - 连续位移 → 平滑损失面 → 网络可学习近似平移不变性
      - 双线性插值 → 处处可微 → 梯度无硬跳变
      - 亚像素精度 → 训练分布密集 → 泛化到整数移位

    padding_mode='border' 保持边缘能量 (近似循环边界), 模拟物理光路中
    光束中心在 SLM Block 2/3 上的 1-2 像素对准漂移.

    Parameters
    ----------
    field : torch.Tensor (complex)
        输入复振幅场, 形状 (N, N).
    dx, dy : float
        连续像素位移 (亚像素精度).

    Returns
    -------
    torch.Tensor (complex)
        平移后的复振幅场.
    """
    if dx == 0.0 and dy == 0.0:
        return field
    N = field.shape[-1]
    # 仿射变换矩阵: 平移 (dx, dy) 像素 → 归一化坐标 [-1, 1]
    theta = torch.tensor([[1.0, 0.0, -2.0 * dx / N],
                          [0.0, 1.0, -2.0 * dy / N]],
                         dtype=torch.float32, device=field.device)
    grid = F.affine_grid(theta.unsqueeze(0), [1, 1, N, N], align_corners=False)
    # 对实部、虚部分别双线性插值
    real = F.grid_sample(field.real.unsqueeze(0).unsqueeze(0), grid,
                         mode='bilinear', padding_mode='border', align_corners=False)
    imag = F.grid_sample(field.imag.unsqueeze(0).unsqueeze(0), grid,
                         mode='bilinear', padding_mode='border', align_corners=False)
    return torch.complex(real.squeeze(0).squeeze(0), imag.squeeze(0).squeeze(0))


def apply_jitter_roll(field, jitter_max):
    """
    [验证用] 整数 2D 循环移位 (torch.roll), 模拟物理最坏对准错位.

    jitter_max=k 时 dx, dy ~ Uniform{-k, ..., k} (整数).
    循环边界 (roll) 保持总能量守恒, 用于物理错位验证测试.

    Parameters
    ----------
    field : torch.Tensor (complex)
        输入复振幅场.
    jitter_max : int
        最大整数位移像素数.

    Returns
    -------
    torch.Tensor (complex)
        循环移位后的复振幅场.
    """
    if jitter_max <= 0:
        return field
    dx = int(torch.randint(-jitter_max, jitter_max + 1, (1,)).item())
    dy = int(torch.randint(-jitter_max, jitter_max + 1, (1,)).item())
    if dx == 0 and dy == 0:
        return field
    return torch.roll(field, shifts=(dx, dy), dims=(0, 1))


# ============================================================
# 3. OAM 光束生成器 (Orbital Angular Momentum Beam)
# ============================================================
def generate_oam_beam(N, l, dx=None, w0=None):
    """
    生成携带轨道角动量的拉盖尔-高斯光束.

    E_in(r, θ) = exp(-r²/w₀²) · exp(i·l·θ)

    拓扑荷 l (整数) 即 OAM 密钥: 不同 l 对应不同螺旋相位,
    作为物理加解密系统的密钥. 光束功率归一化为 1.

    Parameters
    ----------
    N : int
        网格大小.
    l : int
        拓扑荷 (OAM 密钥).
    dx : float, optional
        像素间距, 默认配置值.
    w0 : float, optional
        光束腰半径, 默认 N·dx/4.

    Returns
    -------
    torch.Tensor (complex64)
        归一化 OAM 复振幅场, 形状 (N, N).
    """
    if dx is None:
        dx = PHYSICS["pixel_pitch"]
    if w0 is None:
        w0 = N * dx / 4.0
    coords = (torch.arange(N, dtype=torch.float32) - N // 2) * dx
    X, Y = torch.meshgrid(coords, coords, indexing="ij")
    r = torch.sqrt(X ** 2 + Y ** 2) + 1e-12
    theta = torch.atan2(Y, X)
    A = torch.exp(- r ** 2 / w0 ** 2)
    field = A * torch.exp(1j * (l * theta).float())
    field = field / torch.sqrt((field.abs() ** 2).sum() + 1e-12)
    return field.to(DTYPE)

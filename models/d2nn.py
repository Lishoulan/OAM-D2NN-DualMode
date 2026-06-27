# -*- coding: utf-8 -*-
"""
models/d2nn.py — 7 层衍射神经网络 v6 (菲涅尔变间距 + 轴向扰动)
================================================================
v6 核心升级:
    1. 菲涅尔变间隔层距 (Fresnel-scaled Layer Spacing):
       7 层间距按 d_n = d_base · 1.15^n 非线性排列, 提供更强的三维衍射
       多样性, 提升解密绝对相关系数.
    2. 轴向焦深拓宽 (Axial Depth-of-Focus Augmentation):
       forward 支持 dz_layers (层间距扰动) 与 dz_outputs (输出平面扰动),
       训练时施加 ±0.5mm 高斯扰动, 拓宽目标重建面附近的物理焦深.
    3. STE 硬量化前向 (Straight-Through Estimator):
       forward 支持量化模式, 用 STE 算子强制相位凝聚到 8 阶离散台阶.

网络结构:
    输入 OAM 光束 → [相位调制 φᵢ ↔ ASM(d_n)] ×7 → 末层光场
            d_n = d_base · 1.15^n (菲涅尔变间距)
                                                    ├→ ASM(d1) → 平面1 (真明文 A)
                                                    ├→ ASM(d2) → 平面2 (诱饵明文 B)
                                                    └→ ASM(d3) → 平面3 (散斑)

三维多深度物理防御:
    - 正确密钥 l=3  : d1 重建 A, d2/d3 自动发散为散斑
    - 诱饵密钥 l=-3 : d2 重建 B, d1/d3 自动发散为散斑
    - 未授权密钥    : d1/d2/d3 三平面全散斑
"""

import math
import torch
import torch.nn as nn

from config import CONFIG
from .propagation import asm_propagate, apply_jitter_stn, apply_jitter_roll


PHYSICS = CONFIG["physics"]
JITTER = CONFIG["jitter"]


class D2NN_Decryptor(nn.Module):
    """
    7 层可学习纯相位衍射神经网络, 支持三维多深度平面输出.

    v6 升级:
        - 菲涅尔变间距层距 (layer_spacings)
        - 轴向距离扰动 (dz_layers, dz_outputs)
        - STE 硬量化前向 (use_ste_quant)

    Parameters
    ----------
    N : int
        网格大小 (默认 256).
    num_layers : int
        相位片层数 (默认 7).
    layer_spacings : list[float]
        各层传播距离列表 (菲涅尔变间距), 长度 = num_layers.
    wavelength : float
        波长 (默认 532 nm).
    dx : float
        像素间距 (默认 10 μm).
    output_distances : list[float]
        多深度输出平面距离列表 [d1, d2, d3].

    Attributes
    ----------
    phase_layers : nn.ParameterList
        7 层可学习相位片, 每层 (N, N), 范围 [-π, π].
    layer_spacings : list[float]
        菲涅尔变间距列表.
    JITTER_LAYERS : set[int]
        施加横向抖动的层索引.
    """

    # 横向抖动施加层索引 (0-indexed, 表示在第 i 层相位调制前施加抖动)
    JITTER_LAYERS = JITTER["layers"]

    def __init__(self, N=None, num_layers=None, layer_spacings=None,
                 wavelength=None, dx=None, output_distances=None):
        super().__init__()
        N = N or PHYSICS["grid_size"]
        num_layers = num_layers or PHYSICS["num_layers"]
        wavelength = wavelength or PHYSICS["wavelength"]
        dx = dx or PHYSICS["pixel_pitch"]
        if layer_spacings is None:
            layer_spacings = PHYSICS["layer_spacings"]
        if output_distances is None:
            output_distances = CONFIG["output_distances"]

        # 确保层间距列表长度匹配
        assert len(layer_spacings) == num_layers, \
            f"layer_spacings 长度 {len(layer_spacings)} != num_layers {num_layers}"

        self.N = N
        self.num_layers = num_layers
        self.layer_spacings = list(layer_spacings)  # 菲涅尔变间距
        self.wavelength = wavelength
        self.dx = dx
        self.output_distances = output_distances

        # 7 层可学习纯相位片, 初值 Uniform[-π, π]
        self.phase_layers = nn.ParameterList([
            nn.Parameter((torch.rand(N, N) * 2.0 - 1.0) * math.pi)
            for _ in range(num_layers)
        ])

    # ------------------------------------------------------------
    # 内部: 获取第 i 层相位调制 (支持 STE 硬量化)
    # ------------------------------------------------------------
    def _get_phase(self, i, use_ste_quant=False, levels=8):
        """
        获取第 i 层相位调制值, 可选 STE 硬量化.

        STE 直通估计器:
            phase_q = quantize(phase) + (phase - phase.detach())
            - 前向: phase_q = quantize(phase) (离散台阶值)
            - 反向: d(phase_q)/d(phase) = 1 (梯度直通, 恒等映射)

        Parameters
        ----------
        i : int
            层索引.
        use_ste_quant : bool
            是否启用 STE 硬量化.
        levels : int
            量化阶数.

        Returns
        -------
        torch.Tensor
            相位调制因子 exp(1j · phase).
        """
        phase = self.phase_layers[i]
        if use_ste_quant:
            from utils.losses import ste_quantize
            phase = ste_quantize(phase, levels)
        return torch.exp(1j * phase)

    # ------------------------------------------------------------
    # 前向传播 (训练用: STN 横向抖动 + 轴向扰动 + STE量化 + 多深度平面输出)
    # ------------------------------------------------------------
    def forward(self, field_in, dx=0.0, dy=0.0, return_planes=True,
                dz_layers=None, dz_outputs=None, use_ste_quant=False, levels=8):
        """
        训练前向传播 v6: STN 横向抖动 + 轴向距离扰动 + STE量化 + 三维多深度输出.

        流程:
            1. 7 层 [相位调制 ↔ ASM(d_n + dz_n)] 交替
               - d_n 为菲涅尔变间距, dz_n 为轴向扰动 (可选)
               - 第2层前施加 STN 横向抖动
               - use_ste_quant=True 时相位用 STE 硬量化
            2. 末层光场分别传播到 d1+dz1, d2+dz2, d3+dz3
            3. 返回各平面复振幅

        Parameters
        ----------
        field_in : torch.Tensor (complex)
            输入 OAM 光束.
        dx, dy : float
            STN 横向连续抖动位移 (像素).
        return_planes : bool
            True 返回多平面列表; False 仅返回末层光场.
        dz_layers : list[float] or None
            各层间距的轴向扰动 (长度=num_layers), None 表示无扰动.
        dz_outputs : list[float] or None
            输出平面距离的轴向扰动 (长度=3), None 表示无扰动.
        use_ste_quant : bool
            是否启用 STE 硬量化前向.
        levels : int
            量化阶数 (默认 8).

        Returns
        -------
        list[torch.Tensor] 或 torch.Tensor
        """
        field = field_in
        for i in range(self.num_layers):
            # 第 2 层前 (物理 Block 2) 施加 STN 横向抖动
            if i in self.JITTER_LAYERS and self.training and (dx != 0.0 or dy != 0.0):
                field = apply_jitter_stn(field, dx, dy)
            # 相位调制 (可选 STE 硬量化)
            field = field * self._get_phase(i, use_ste_quant, levels)
            # ASM 传播: 菲涅尔变间距 + 轴向扰动
            d_i = self.layer_spacings[i]
            if dz_layers is not None:
                d_i = d_i + dz_layers[i]
            field = asm_propagate(field, d_i, self.wavelength, self.dx)

        if not return_planes:
            return field

        # 末层光场传播到 3 个输出平面 (含轴向扰动)
        planes = []
        for j, d_out in enumerate(self.output_distances):
            if dz_outputs is not None:
                d_out = d_out + dz_outputs[j]
            planes.append(asm_propagate(field, d_out, self.wavelength, self.dx))
        return planes

    # ------------------------------------------------------------
    # 干净前向 (验证理想对准 + 一致性损失教师锚)
    # ------------------------------------------------------------
    def forward_clean(self, field_in, return_planes=True, use_ste_quant=False, levels=8):
        """
        无横向抖动前向传播 (理想对准), 可选 STE 硬量化.

        用途:
            - 验证模块: 理想对准下的解密评估
            - 训练: 一致性损失的干净教师锚 (no_grad)
            - STE 量化评估: use_ste_quant=True 时前向为离散台阶
        """
        field = field_in
        for i in range(self.num_layers):
            field = field * self._get_phase(i, use_ste_quant, levels)
            field = asm_propagate(field, self.layer_spacings[i], self.wavelength, self.dx)

        if not return_planes:
            return field

        return [asm_propagate(field, d_out, self.wavelength, self.dx)
                for d_out in self.output_distances]

    # ------------------------------------------------------------
    # 抖动前向 (验证用: torch.roll 整数错位测试)
    # ------------------------------------------------------------
    def forward_with_jitter(self, field_in, jitter_max=0, return_planes=True,
                            use_ste_quant=False, levels=8):
        """
        验证用前向: torch.roll 整数抖动 (物理最坏对准错位, 忽略 self.training).

        模拟物理实验中最大 ±jitter_max 像素的对准错位,
        用于科学报告系统的鲁棒容差 (16 种子统计).
        """
        field = field_in
        for i in range(self.num_layers):
            if i in self.JITTER_LAYERS and jitter_max > 0:
                field = apply_jitter_roll(field, jitter_max)
            field = field * self._get_phase(i, use_ste_quant, levels)
            field = asm_propagate(field, self.layer_spacings[i], self.wavelength, self.dx)

        if not return_planes:
            return field

        return [asm_propagate(field, d_out, self.wavelength, self.dx)
                for d_out in self.output_distances]

    # ------------------------------------------------------------
    # 量化相位片替换 (评估 3-bit 量化对解密的影响)
    # ------------------------------------------------------------
    def with_quantized_phases(self, levels=8):
        """
        上下文管理器: 临时将相位片替换为量化版本, 评估量化误差影响.

        用法:
            with model.with_quantized_phases(levels=8):
                I_quant = model.forward_clean(beam)
        """
        from utils.losses import quantize_phase
        return _QuantizedPhaseContext(self, levels)


class _QuantizedPhaseContext:
    """量化相位片上下文管理器 (临时替换 + 自动恢复)."""

    def __init__(self, model, levels):
        self.model = model
        self.levels = levels
        self.orig_phases = None

    def __enter__(self):
        self.orig_phases = [pl.detach().clone() for pl in self.model.phase_layers]
        for pl in self.model.phase_layers:
            pl.data.copy_(quantize_phase(pl.detach(), self.levels))
        return self.model

    def __exit__(self, *args):
        for i, pl in enumerate(self.model.phase_layers):
            pl.data.copy_(self.orig_phases[i])

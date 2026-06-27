# -*- coding: utf-8 -*-
"""
models/d2nn.py — 双模式衍射神经网络 (Dual-Mode D²NN)
=====================================================
Dual-Mode D²NN OAM Computing Suite 的核心网络模块.

根据 config.MODE 自动切换前向传播逻辑:
    - "2D_baseline": 5 层均匀衍射 (10mm), 单输出平面 (d1=10mm)
                     原版 D2NNOAM baseline, 仅 key/wrong 双信道
    - "3D_crypto"  : 7 层菲涅尔变间距 (8.0→18.5mm), 3 输出平面 (d1/d2/d3)
                     v6.2 旗舰版, key/decoy/wrong 三信道 × 三平面立体防御

3D 模式 v6 核心升级:
    1. 菲涅尔变间隔层距 (Fresnel-scaled Layer Spacing): d_n = d_base · 1.15^n
    2. 轴向焦深拓宽 (Axial DoF Augmentation): dz_layers + dz_outputs 扰动
    3. STE 硬量化前向 (Straight-Through Estimator): 最后 100 步强制离散凝聚

网络结构 (3D 模式):
    输入 OAM → [相位 φᵢ ↔ ASM(d_n)] ×7 → 末层光场
                                        ├→ ASM(d1) → 平面1 (真明文 A)
                                        ├→ ASM(d2) → 平面2 (诱饵明文 B)
                                        └→ ASM(d3) → 平面3 (散斑)

网络结构 (2D 模式):
    输入 OAM → [相位 φᵢ ↔ ASM(10mm)] ×5 → 末层光场
                                        └→ ASM(d1=10mm) → 单平面 (真明文 A)
"""

import math
import torch
import torch.nn as nn

from config import CONFIG, MODE
from .propagation import asm_propagate, apply_jitter_stn, apply_jitter_roll


PHYSICS = CONFIG["physics"]
JITTER = CONFIG["jitter"]


class D2NN_Decryptor(nn.Module):
    """
    双模式可学习纯相位衍射神经网络.

    根据 MODE 自动配置:
        - 2D_baseline: 5 层, 均匀 10mm, 单平面输出
        - 3D_crypto  : 7 层, 菲涅尔变间距, 3 平面输出, 支持 STE/轴向扰动

    Parameters
    ----------
    N : int
        网格大小 (默认 256).
    num_layers : int
        相位片层数 (2D=5, 3D=7, 默认从 config 读取).
    layer_spacings : list[float]
        各层传播距离 (2D: 均匀 10mm; 3D: 菲涅尔变间距).
    wavelength : float
        波长 (532 nm).
    dx : float
        像素间距 (10 μm).
    output_distances : list[float]
        输出平面距离 (2D: [d1]; 3D: [d1, d2, d3]).

    Attributes
    ----------
    mode : str
        当前运行模式 ("2D_baseline" 或 "3D_crypto").
    phase_layers : nn.ParameterList
        可学习相位片列表 (2D: 5 层; 3D: 7 层), 每层 (N, N), 范围 [-π, π].
    """

    # 横向抖动施加层索引 (两种模式共用, 第2层前=物理 Block 2)
    JITTER_LAYERS = JITTER["layers"]

    def __init__(self, N=None, num_layers=None, layer_spacings=None,
                 wavelength=None, dx=None, output_distances=None):
        super().__init__()
        self.mode = MODE
        N = N or PHYSICS["grid_size"]
        num_layers = num_layers or PHYSICS["num_layers"]
        wavelength = wavelength or PHYSICS["wavelength"]
        dx = dx or PHYSICS["pixel_pitch"]
        if layer_spacings is None:
            layer_spacings = PHYSICS["layer_spacings"]
        if output_distances is None:
            output_distances = CONFIG["output_distances"]

        assert len(layer_spacings) == num_layers, \
            f"layer_spacings 长度 {len(layer_spacings)} != num_layers {num_layers}"

        self.N = N
        self.num_layers = num_layers
        self.layer_spacings = list(layer_spacings)
        self.wavelength = wavelength
        self.dx = dx
        self.output_distances = output_distances

        # 可学习纯相位片, 初值 Uniform[-π, π] (2D=5层, 3D=7层)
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

        STE 直通估计器 (仅 3D 模式有效):
            phase_q = quantize(phase) + (phase - phase.detach())
            - 前向: phase_q = quantize(phase) (离散台阶值)
            - 反向: d(phase_q)/d(phase) = 1 (梯度直通, 恒等映射)

        Parameters
        ----------
        i : int
            层索引.
        use_ste_quant : bool
            是否启用 STE 硬量化 (2D 模式忽略).
        levels : int
            量化阶数.

        Returns
        -------
        torch.Tensor
            相位调制因子 exp(1j · phase).
        """
        phase = self.phase_layers[i]
        if use_ste_quant and self.mode == "3D_crypto":
            from utils.losses import ste_quantize
            phase = ste_quantize(phase, levels)
        return torch.exp(1j * phase)

    # ------------------------------------------------------------
    # 前向传播 (双模式统一入口)
    # ------------------------------------------------------------
    def forward(self, field_in, dx=0.0, dy=0.0, return_planes=True,
                dz_layers=None, dz_outputs=None, use_ste_quant=False, levels=8):
        """
        双模式前向传播.

        2D_baseline 模式:
            5 层 [相位调制 ↔ ASM(10mm)] → ASM(d1=10mm) → 单平面
            (dz_layers/dz_outputs/STE 在 2D 模式下被忽略)

        3D_crypto 模式:
            7 层 [相位调制 ↔ ASM(d_n+dz_n)] → ASM(d1/d2/d3 + dz_out) → 3 平面
            支持 STN 横向抖动 + 轴向扰动 + STE 硬量化

        Parameters
        ----------
        field_in : torch.Tensor (complex)
            输入 OAM 光束.
        dx, dy : float
            STN 横向连续抖动位移 (像素). 2D 模式: 仅 Stage2+ 轻度抖动.
        return_planes : bool
            True 返回平面列表; False 仅返回末层光场.
        dz_layers : list[float] or None
            各层间距的轴向扰动 (仅 3D).
        dz_outputs : list[float] or None
            输出平面距离的轴向扰动 (仅 3D).
        use_ste_quant : bool
            是否启用 STE 硬量化前向 (仅 3D).
        levels : int
            量化阶数 (默认 8).

        Returns
        -------
        list[torch.Tensor] 或 torch.Tensor
            2D: 长度 1 的列表 [plane_d1] 或单个 tensor
            3D: 长度 3 的列表 [plane_d1, plane_d2, plane_d3] 或单个 tensor
        """
        field = field_in
        for i in range(self.num_layers):
            # 横向抖动 (两种模式共用, 2D 仅在 Stage2+ 启用)
            if i in self.JITTER_LAYERS and self.training and (dx != 0.0 or dy != 0.0):
                field = apply_jitter_stn(field, dx, dy)
            # 相位调制 (3D 模式可选 STE 硬量化)
            field = field * self._get_phase(i, use_ste_quant, levels)
            # ASM 传播
            d_i = self.layer_spacings[i]
            if dz_layers is not None and self.mode == "3D_crypto":
                d_i = d_i + dz_layers[i]
            field = asm_propagate(field, d_i, self.wavelength, self.dx)

        if not return_planes:
            return field

        # 输出平面传播
        planes = []
        for j, d_out in enumerate(self.output_distances):
            if dz_outputs is not None and self.mode == "3D_crypto":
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
            - 3D 模式: STE 量化评估 (use_ste_quant=True)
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
        return _QuantizedPhaseContext(self, levels)


class _QuantizedPhaseContext:
    """量化相位片上下文管理器 (临时替换 + 自动恢复)."""

    def __init__(self, model, levels):
        self.model = model
        self.levels = levels
        self.orig_phases = None

    def __enter__(self):
        from utils.losses import quantize_phase
        self.orig_phases = [pl.detach().clone() for pl in self.model.phase_layers]
        for pl in self.model.phase_layers:
            pl.data.copy_(quantize_phase(pl.detach(), self.levels))
        return self.model

    def __exit__(self, *args):
        for i, pl in enumerate(self.model.phase_layers):
            pl.data.copy_(self.orig_phases[i])

# -*- coding: utf-8 -*-
"""
models — 物理模型模块
=====================
    propagation : 角谱传播 (ASM) + 对准容差扰动 + OAM 光束生成
    d2nn        : 7 层衍射神经网络 (多深度平面输出)
"""

from .propagation import (
    asm_propagate,
    apply_jitter_stn,
    apply_jitter_roll,
    generate_oam_beam,
)
from .d2nn import D2NN_Decryptor

__all__ = [
    "asm_propagate",
    "apply_jitter_stn",
    "apply_jitter_roll",
    "generate_oam_beam",
    "D2NN_Decryptor",
]

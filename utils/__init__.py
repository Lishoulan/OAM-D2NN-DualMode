# -*- coding: utf-8 -*-
"""
utils — 工具模块 v6
==================
    losses   : SSIM / TV / 正交化 / 量化约束 / STE硬量化 / 梯度均衡 / 相关系数 / 散斑对比度
    dataset  : PNG/JPG 图像 DataLoader + 文本回退生成器
"""

from .losses import (
    ssim_loss,
    lowfreq_tv,
    phase_tv,
    soft_quant_loss,
    quantize_phase,
    ste_quantize,
    correlation_coef,
    speckle_contrast,
    intensity_norm,
    orthogonality_loss,
    consistency_loss,
    gaussian_blur,
    GradientBalancer,
)
from .dataset import (
    load_target_image,
    make_target_images,
    ImageTargetDataset,
)

__all__ = [
    "ssim_loss", "lowfreq_tv", "phase_tv", "soft_quant_loss", "quantize_phase",
    "ste_quantize", "correlation_coef", "speckle_contrast", "intensity_norm",
    "orthogonality_loss", "consistency_loss", "gaussian_blur", "GradientBalancer",
    "load_target_image", "make_target_images", "ImageTargetDataset",
]

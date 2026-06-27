# -*- coding: utf-8 -*-
"""
utils/dataset.py — 多元化数据集接口
==================================
本模块实现 3D 多深度 OAM-D²NN 系统的目标图像加载与生成:

1. load_target_image  : 读取任意指定路径 PNG/JPG 图像, 自动处理为
                        N×N 灰度图 (归一化 + 高斯平滑), 用于物理实验
                        自定义明文.
2. make_target_images : 文本回退生成器 (图像缺失时用点阵字体渲染
                        "KEY"/"FAKE"), 保证无外部素材也能运行.
3. ImageTargetDataset : PyTorch Dataset 类, 支持多图像批量加载,
                        可接入 torch.utils.data.DataLoader.

设计原则:
    - 优先读取用户提供的物理实验素材 (custom_A.png, custom_B.png)
    - 素材缺失时自动回退到点阵文本, 保证代码可独立运行
    - 所有图像统一为 N_GRID×N_GRID float32 灰度, 归一化到 [0, 1]
"""

import os
import numpy as np
import torch
import torch.nn.functional as F

from config import CONFIG
from .losses import gaussian_blur


PHYSICS = CONFIG["physics"]
DATASET_CFG = CONFIG["dataset"]


# ============================================================
# 1. 图像加载 (Image Loading)
# ============================================================
def load_target_image(path, N=None, invert=False):
    """
    读取 PNG/JPG 图像并处理为 N×N 灰度目标图.

    处理流程:
        1. 读取图像 (PIL) → 转灰度 (L mode)
        2. 中心裁剪为正方形 (保持长宽比)
        3. 双线性缩放到 N×N
        4. 归一化到 [0, 1]
        5. 高斯平滑 (σ=1.0) 模拟物理衍射极限

    Parameters
    ----------
    path : str
        图像文件路径 (PNG/JPG/JPEG/BMP).
    N : int, optional
        输出网格大小, 默认配置值 256.
    invert : bool
        是否反转 (白底黑字 → 黑底白字).

    Returns
    -------
    torch.Tensor (N, N) float32
        归一化灰度目标图.

    Raises
    ------
    FileNotFoundError
        图像文件不存在时抛出.
    """
    if N is None:
        N = PHYSICS["grid_size"]
    if not os.path.exists(path):
        raise FileNotFoundError(f"目标图像不存在: {path}")

    try:
        from PIL import Image
    except ImportError:
        raise ImportError("加载图像需要 Pillow 库: pip install Pillow")

    img = Image.open(path).convert("L")  # 转灰度
    arr = np.array(img, dtype=np.float32) / 255.0

    # 中心裁剪为正方形
    h, w = arr.shape
    side = min(h, w)
    y0 = (h - side) // 2
    x0 = (w - side) // 2
    arr = arr[y0:y0 + side, x0:x0 + side]

    # 双线性缩放到 N×N
    t = torch.from_numpy(arr).unsqueeze(0).unsqueeze(0)  # (1,1,H,W)
    t = F.interpolate(t, size=(N, N), mode="bilinear", align_corners=False)
    arr = t.squeeze().numpy()

    if invert:
        arr = 1.0 - arr

    # 归一化 + 高斯平滑 (模拟物理衍射极限, 避免硬边缘)
    arr = arr / (arr.max() + 1e-12)
    tensor = torch.from_numpy(arr).float()
    tensor = gaussian_blur(tensor, sigma=1.0)
    return tensor / (tensor.max() + 1e-12)


# ============================================================
# 2. 点阵文本回退生成器 (Bitmap Text Fallback)
# ============================================================
_FONT = {
    "K": [[1,0,0,0,1],[1,0,0,1,0],[1,0,1,0,0],[1,1,0,0,0],[1,0,1,0,0],[1,0,0,1,0],[1,0,0,0,1]],
    "E": [[1,1,1,1,1],[1,0,0,0,0],[1,0,0,0,0],[1,1,1,1,0],[1,0,0,0,0],[1,0,0,0,0],[1,1,1,1,1]],
    "Y": [[1,0,0,0,1],[0,1,0,1,0],[0,0,1,0,0],[0,0,1,0,0],[0,0,1,0,0],[0,0,1,0,0],[0,0,1,0,0]],
    "F": [[1,1,1,1,1],[1,0,0,0,0],[1,0,0,0,0],[1,1,1,1,0],[1,0,0,0,0],[1,0,0,0,0],[1,0,0,0,0]],
    "A": [[0,0,1,0,0],[0,1,0,1,0],[1,0,0,0,1],[1,1,1,1,1],[1,0,0,0,1],[1,0,0,0,1],[1,0,0,0,1]],
    "B": [[1,1,1,1,0],[1,0,0,0,1],[1,0,0,0,1],[1,1,1,1,0],[1,0,0,0,1],[1,0,0,0,1],[1,1,1,1,0]],
}


def _render_text(text, N):
    """点阵文本渲染 (5×7 字体) → N×N 灰度图."""
    gw, gh, gap = 5, 7, 1
    total_w = len(text) * gw + (len(text) - 1) * gap
    bitmap = np.zeros((gh, total_w), dtype=np.float32)
    col = 0
    for ch in text:
        if ch not in _FONT:
            ch = "A"  # 未知字符回退
        bitmap[:, col:col + gw] = np.array(_FONT[ch], dtype=np.float32)
        col += gw + gap
    scale = max(1, N // (total_w + 4))
    big = np.kron(bitmap, np.ones((scale, scale), dtype=np.float32))
    H, W = big.shape
    canvas = np.zeros((N, N), dtype=np.float32)
    canvas[(N - H) // 2:(N - H) // 2 + H, (N - W) // 2:(N - W) // 2 + W] = big
    canvas = gaussian_blur(torch.from_numpy(canvas), sigma=1.0)
    return canvas / (canvas.max() + 1e-12)


def make_target_images(N=None, text_a=None, text_b=None):
    """
    生成真明文与诱饵明文目标图像.

    优先从 DATASET 配置路径加载用户素材 (custom_A.png, custom_B.png),
    若文件不存在则回退到点阵文本渲染 ("KEY"/"FAKE").

    Parameters
    ----------
    N : int, optional
        网格大小, 默认配置值.
    text_a, text_b : str, optional
        回退文本 (默认取配置值).

    Returns
    -------
    (target_A, target_B) : tuple of torch.Tensor (N, N)
        真明文 A (正确密钥重建) 与 诱饵明文 B (诱饵密钥重建).
    """
    if N is None:
        N = PHYSICS["grid_size"]
    if text_a is None:
        text_a = DATASET_CFG["fallback_text_a"]
    if text_b is None:
        text_b = DATASET_CFG["fallback_text_b"]

    path_a = DATASET_CFG["target_a_path"]
    path_b = DATASET_CFG["target_b_path"]

    # 优先加载用户素材, 失败则回退文本
    try:
        target_a = load_target_image(path_a, N)
    except (FileNotFoundError, ImportError):
        target_a = _render_text(text_a, N)

    try:
        target_b = load_target_image(path_b, N)
    except (FileNotFoundError, ImportError):
        target_b = _render_text(text_b, N)

    return target_a, target_b


# ============================================================
# 3. PyTorch Dataset 类 (批量图像加载)
# ============================================================
class ImageTargetDataset(torch.utils.data.Dataset):
    """
    多图像目标数据集, 支持批量加载与 torch DataLoader.

    用途: 当需要训练系统对多个不同明文的解密能力时,
    可将多张图像放入同一目录, 本类自动加载并预处理.

    Parameters
    ----------
    image_dir : str
        图像目录路径.
    N : int, optional
        网格大小.
    invert : bool
        是否反转灰度.

    Attributes
    ----------
    paths : list[str]
        所有有效图像路径.
    """

    def __init__(self, image_dir, N=None, invert=False):
        if N is None:
            N = PHYSICS["grid_size"]
        self.N = N
        self.invert = invert
        exts = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")
        self.paths = sorted([
            os.path.join(image_dir, f)
            for f in os.listdir(image_dir)
            if f.lower().endswith(exts)
        ]) if os.path.isdir(image_dir) else []
        if len(self.paths) == 0:
            raise FileNotFoundError(f"目录 {image_dir} 无有效图像")

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        img = load_target_image(self.paths[idx], self.N, invert=self.invert)
        return img, os.path.basename(self.paths[idx])

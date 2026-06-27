# -*- coding: utf-8 -*-
"""
zip_project.py — 一键纯净打包脚本 (学术交付用)
==============================================
自动将 Dual-Mode D²NN OAM Computing Suite 项目核心文件打包为纯净 zip 压缩包.

排除:
    - __pycache__ / .pyc 编译缓存
    - 训练日志 (*_train_log.txt, *.log)
    - 历史版本图片与单文件实验代码
    - 虚拟环境 / IDE 配置 / 操作系统临时文件

用法:
    python zip_project.py

输出:
    OAM_D2NN_DualMode_v6_2.zip  (生成在当前目录)
"""

import os
import zipfile
from pathlib import Path

# ---- 项目版本 ----
VERSION = "v6_2"
OUTPUT_ZIP = f"OAM_D2NN_DualMode_{VERSION}.zip"

# ---- 需要打包的核心文件 (白名单) ----
INCLUDE_FILES = [
    # 根目录
    "config.py",
    "train.py",
    "README.md",
    "LICENSE",
    "CITATION.cff",
    "requirements.txt",
    ".gitignore",
    "zip_project.py",
    # models/
    "models/__init__.py",
    "models/propagation.py",
    "models/d2nn.py",
    # utils/
    "utils/__init__.py",
    "utils/losses.py",
    "utils/dataset.py",
    # docs/
    "docs/ARCHITECTURE.md",
    "docs/FORMULAS.md",
    # examples/
    "examples/run_2d_baseline.md",
    "examples/run_3d_crypto.md",
    # 结果展示图 (docs/results/)
    "docs/results/oam_d2nn_2d_baseline_result.png",
    "docs/results/oam_d2nn_3d_chinese_result.png",
    "docs/results/oam_d2nn_v6_2_result.png",
]

# ---- 需要排除的目录/文件模式 (黑名单, 双重保险) ----
EXCLUDE_PATTERNS = [
    "__pycache__", ".pyc", ".pyo", ".pyd",
    ".log", "_train_log.txt",
    ".venv", "venv", "env", "tradingagents_env",
    ".vscode", ".idea", ".git",
    ".DS_Store", "Thumbs.db", "desktop.ini",
    # 历史版本 (避免压缩包臃肿)
    "oam_d2nn_encryption.py", "oam_d2nn_encryption_v2.py",
    "oam_d2nn_encryption_v3.py", "oam_d2nn_encryption_v4.py",
    "oam_d2nn_encryption_v5.py",
    "oam_d2nn_result.png", "oam_d2nn_v2_result.png",
    "oam_d2nn_v3_result.png", "oam_d2nn_v4_result.png",
    "oam_d2nn_v5_result.png", "oam_d2nn_v6_result.png",
    "oam_d2nn_v6_1_result.png", "oam_d2nn_3d_result.png",
]


def should_exclude(name: str) -> bool:
    """检查文件名是否命中排除模式."""
    name_lower = name.lower()
    for pat in EXCLUDE_PATTERNS:
        if pat.lower() in name_lower:
            return True
    return False


def main():
    root = Path(__file__).parent.resolve()
    zip_path = root / OUTPUT_ZIP

    if zip_path.exists():
        zip_path.unlink()

    added = []
    missing = []

    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for rel in INCLUDE_FILES:
            fpath = root / rel
            if not fpath.exists():
                missing.append(rel)
                continue
            # 白名单文件直接打包 (跳过黑名单, 避免 ".git" 误匹配 ".gitignore")
            arcname = f"OAM-D2NN-DualMode/{rel}"
            zf.write(fpath, arcname)
            added.append(rel)

    # ---- 汇总 ----
    print(f"=== 一键打包完成 ===")
    print(f"输出文件: {zip_path}")
    print(f"压缩包大小: {zip_path.stat().st_size / 1024:.1f} KB")
    print(f"\n已打包文件 ({len(added)}):")
    for f in added:
        print(f"  + {f}")
    if missing:
        print(f"\n警告: 以下文件未找到 ({len(missing)}):")
        for f in missing:
            print(f"  - {f}")
    print(f"\n可直接作为邮件附件发送给导师. ")


if __name__ == "__main__":
    main()

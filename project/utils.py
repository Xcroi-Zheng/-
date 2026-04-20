"""
utils.py — 工具函数
  • ImageNet 预处理 / 反预处理（供 VGG16 输入使用）
  • gram_matrix      计算 Gram 矩阵（用于风格损失）
  • save_image       保存张量为 PNG 图像
  • load_image       加载单张图像并转换为张量
  • get_device       自动检测 DirectML (AMD) / CUDA / MPS / CPU
"""

import torch
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image
import numpy as np
from pathlib import Path

# ──────────────────────────────────────────────
# ImageNet 均值 / 标准差（VGG16 原始训练统计量）
# ──────────────────────────────────────────────
IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406])   # RGB
IMAGENET_STD  = torch.tensor([0.229, 0.224, 0.225])   # RGB


# ──────────────────────────────────────────────
# 设备选择 — 优先 DirectML (AMD GPU) → CUDA → MPS → CPU
# ──────────────────────────────────────────────
def get_device() -> torch.device:
    """自动检测最佳计算设备，支持 AMD DirectML。"""
    # 1. 尝试 DirectML（AMD / Intel / 任意 DX12 GPU）
    try:
        import torch_directml
        dml_device = torch_directml.device()
        n_gpu = torch_directml.device_count()
        print(f"[设备] 使用 DirectML (AMD GPU)，检测到 {n_gpu} 个 GPU 设备")
        return dml_device
    except ImportError:
        pass

    # 2. CUDA (NVIDIA)
    if torch.cuda.is_available():
        dev = torch.device("cuda")
        print(f"[设备] 使用 CUDA: {torch.cuda.get_device_name(0)}")
        return dev

    # 3. MPS (Apple Silicon)
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        dev = torch.device("mps")
        print("[设备] 使用 Apple MPS")
        return dev

    # 4. CPU 兜底
    dev = torch.device("cpu")
    print("[设备] 使用 CPU（训练速度较慢）")
    return dev


def is_directml(device) -> bool:
    """判断设备是否为 DirectML。"""
    return "privateuseone" in str(device)


def normalize_batch(batch: torch.Tensor) -> torch.Tensor:
    """
    将 TransformerNet 输出 [0, 255] 的 RGB 张量标准化为 VGG16 所需格式。

    Args:
        batch: (N, 3, H, W), float32, 范围 [0, 255]

    Returns:
        (N, 3, H, W), float32, ImageNet 归一化
    """
    # [0, 255] → [0, 1]
    x = batch / 255.0
    mean = IMAGENET_MEAN.to(x.device).view(1, 3, 1, 1)
    std  = IMAGENET_STD.to(x.device).view(1, 3, 1, 1)
    return (x - mean) / std


def denormalize_batch(batch: torch.Tensor) -> torch.Tensor:
    """
    将 ImageNet 归一化的张量还原到 [0, 255]。

    Args:
        batch: (N, 3, H, W), float32, ImageNet 归一化

    Returns:
        (N, 3, H, W), float32, 范围 [0, 255]，已 clamp
    """
    mean = IMAGENET_MEAN.to(batch.device).view(1, 3, 1, 1)
    std  = IMAGENET_STD.to(batch.device).view(1, 3, 1, 1)
    x = batch * std + mean           # → [0, 1]
    return (x * 255.0).clamp(0, 255)


# ──────────────────────────────────────────────
# Gram 矩阵
# ──────────────────────────────────────────────

def gram_matrix(y: torch.Tensor) -> torch.Tensor:
    """
    计算特征图的 Gram 矩阵（归一化版本）。

    Args:
        y: (N, C, H, W) 特征图

    Returns:
        (N, C, C) Gram 矩阵，除以 C*H*W 做量级归一化
    """
    n, c, h, w = y.size()
    feat = y.view(n, c, h * w)                   # (N, C, H*W)
    gram = torch.bmm(feat, feat.transpose(1, 2))  # (N, C, C)
    return gram / (c * h * w)


# ──────────────────────────────────────────────
# 图像 I/O
# ──────────────────────────────────────────────

def load_image(path: str | Path, size: int | None = None) -> torch.Tensor:
    """
    加载单张图像，返回 (1, 3, H, W), float32, [0, 255]。

    Args:
        path : 图像路径
        size : 若指定，则将较短边缩放到 size（正方形 crop）
    """
    img = Image.open(path).convert("RGB")
    tf_list = []
    if size is not None:
        tf_list.append(transforms.Resize(size))
        tf_list.append(transforms.CenterCrop(size))
    tf_list.append(transforms.ToTensor())  # → [0, 1]
    tf = transforms.Compose(tf_list)
    tensor = tf(img).unsqueeze(0) * 255.0  # → (1, 3, H, W), [0, 255]
    return tensor


def save_image(tensor: torch.Tensor, path: str | Path) -> None:
    """
    保存张量为图像文件。

    Args:
        tensor: (1, 3, H, W) 或 (3, H, W), float32, [0, 255]
        path  : 保存路径（自动创建父目录；无后缀时默认保存为 PNG）
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    # 无后缀时默认 PNG
    if not path.suffix:
        path = path.with_suffix(".png")

    if tensor.dim() == 4:
        tensor = tensor.squeeze(0)

    arr = tensor.detach().cpu().clamp(0, 255).byte().permute(1, 2, 0).numpy()
    Image.fromarray(arr, "RGB").save(path)

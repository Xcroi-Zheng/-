"""
dataset.py — 内容图像数据集
  • ContentDataset : 读取 ./dataset/content_images/ 下的全部图像
                     Resize(286) + RandomCrop(256) 用于训练数据增强
"""

from pathlib import Path
from PIL import Image
import torch
from torch.utils.data import Dataset
from torchvision import transforms

# 常见图像后缀
_IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tiff"}


class ContentDataset(Dataset):
    """
    从目录中加载内容图像数据集。

    返回 (3, crop_size, crop_size) float32 张量，范围 [0, 255]。

    Args:
        root      : 内容图像根目录，默认 './dataset/content_images'
        crop_size : CenterCrop / RandomCrop 尺寸，默认 256
        augment   : True 时使用 RandomCrop + RandomHorizontalFlip（训练推荐）
                    False 时使用 CenterCrop（评估推荐）
    """

    def __init__(
        self,
        root: str = "./dataset/content_images",
        crop_size: int = 256,
        augment: bool = True,
    ):
        self.root = Path(root)
        if not self.root.exists():
            raise FileNotFoundError(f"内容图像目录不存在: {self.root.resolve()}")

        # 递归收集所有图像文件
        self.paths = sorted(
            p for p in self.root.rglob("*") if p.suffix.lower() in _IMG_EXTS
        )
        if len(self.paths) == 0:
            raise RuntimeError(f"目录 '{self.root}' 中未找到任何图像文件。")

        # 构建 transform 管线
        # 注意：不使用 Lambda，避免 Windows spawn 多进程 pickle 失败
        if augment:
            self.transform = transforms.Compose([
                transforms.Resize(286),                       # 先缩放较短边到 286
                transforms.RandomCrop(crop_size),             # 随机裁剪 256×256
                transforms.RandomHorizontalFlip(),            # 随机水平翻转
                transforms.ToTensor(),                        # → [0.0, 1.0]
            ])
        else:
            self.transform = transforms.Compose([
                transforms.Resize(crop_size),
                transforms.CenterCrop(crop_size),
                transforms.ToTensor(),                        # → [0.0, 1.0]
            ])

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> torch.Tensor:
        img = Image.open(self.paths[idx]).convert("RGB")
        return self.transform(img) * 255.0   # [0,1] → [0,255]

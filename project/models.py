"""
models.py — ECCV 2016 "Perceptual Losses for Real-Time Style Transfer"
  • TransformerNet : 前馈生成网络  (下采样 → 残差块 × 5 → 上采样)
  • Vgg16          : 用于提取感知特征的损失网络 (冻结权重)
"""

import torch
import torch.nn as nn
import torchvision.models as tv_models


# ─────────────────────────────────────────────
# 1.  基础可复用模块
# ─────────────────────────────────────────────

class ConvINReLU(nn.Module):
    """Conv2d + InstanceNorm2d (affine) + ReLU (可选)"""

    def __init__(self, in_ch: int, out_ch: int, kernel_size: int,
                 stride: int = 1, padding: int = 0, relu: bool = True):
        super().__init__()
        layers: list[nn.Module] = [
            nn.ReflectionPad2d(padding),
            nn.Conv2d(in_ch, out_ch, kernel_size, stride=stride, bias=False),
            nn.InstanceNorm2d(out_ch, affine=True),
        ]
        if relu:
            layers.append(nn.ReLU(inplace=True))
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class ResidualBlock(nn.Module):
    """
    标准残差块：Conv-IN-ReLU → Conv-IN，无最后一个 ReLU（与论文一致）。
    使用 ReflectionPad 保持空间尺寸不变。
    """

    def __init__(self, channels: int):
        super().__init__()
        self.block = nn.Sequential(
            ConvINReLU(channels, channels, 3, padding=1, relu=True),
            ConvINReLU(channels, channels, 3, padding=1, relu=False),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.block(x)


class UpsampleConvIN(nn.Module):
    """
    上采样：nn.Upsample (nearest) + Conv2d + InstanceNorm2d
    避免 ConvTranspose2d 的棋盘伪影。
    """

    def __init__(self, in_ch: int, out_ch: int, kernel_size: int,
                 stride: int = 1, upsample: int = 2, relu: bool = True):
        super().__init__()
        padding = kernel_size // 2
        layers: list[nn.Module] = [
            nn.Upsample(scale_factor=upsample, mode='nearest'),
            nn.ReflectionPad2d(padding),
            nn.Conv2d(in_ch, out_ch, kernel_size, stride=stride, bias=False),
            nn.InstanceNorm2d(out_ch, affine=True),
        ]
        if relu:
            layers.append(nn.ReLU(inplace=True))
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


# ─────────────────────────────────────────────
# 2.  Image Transform Net  (生成网络 f_W)
# ─────────────────────────────────────────────

class TransformerNet(nn.Module):
    """
    前馈风格迁移生成网络，输入 / 输出均为 [0, 255] 范围的 RGB 图像张量。

    网络结构（忠实复现论文 Table 1）：
        下采样  : c9s1-32  →  c3s2-64  →  c3s2-128
        残差块  : R128 × 5
        上采样  : u64  →  u32  →  c9s1-3 (tanh 线性映射到 [0,255])
    """

    def __init__(self):
        super().__init__()

        # ── 下采样 ──────────────────────────────────
        self.downsample = nn.Sequential(
            ConvINReLU(3,   32,  9, stride=1, padding=4),   # c9s1-32
            ConvINReLU(32,  64,  3, stride=2, padding=1),   # c3s2-64
            ConvINReLU(64, 128,  3, stride=2, padding=1),   # c3s2-128
        )

        # ── 残差块 × 5 ───────────────────────────────
        self.residuals = nn.Sequential(*[ResidualBlock(128) for _ in range(5)])

        # ── 上采样 ──────────────────────────────────
        self.upsample = nn.Sequential(
            UpsampleConvIN(128, 64, 3, upsample=2),          # u64
            UpsampleConvIN(64,  32, 3, upsample=2),          # u32
        )

        # ── 输出层：c9s1-3，无归一化，tanh 缩放 ─────
        self.output_conv = nn.Sequential(
            nn.ReflectionPad2d(4),
            nn.Conv2d(32, 3, 9, stride=1, bias=False),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 输入归一化到 [-0.5, 0.5]，便于训练稳定
        x = x / 255.0 - 0.5

        x = self.downsample(x)
        x = self.residuals(x)
        x = self.upsample(x)
        x = self.output_conv(x)

        # tanh → 映射到 [-1,1]，再线性缩放到 [0,255]
        x = torch.tanh(x) * 127.5 + 127.5
        return x


# ─────────────────────────────────────────────
# 3.  VGG16 特征提取器  (损失网络 φ)
# ─────────────────────────────────────────────

class Vgg16(nn.Module):
    """
    冻结权重的 VGG16 特征提取器。

    返回字典包含五个层的激活值：
        relu1_2  → 风格层
        relu2_2  → 风格层
        relu3_3  → 风格层 + 内容层
        relu4_3  → 风格层

    VGG16 features 层索引（maxpool 之前）：
        relu1_1 = 1   relu1_2 = 3
        MaxPool = 4
        relu2_1 = 6   relu2_2 = 8
        MaxPool = 9
        relu3_1 = 11  relu3_2 = 13  relu3_3 = 15
        MaxPool = 16
        relu4_1 = 18  relu4_2 = 20  relu4_3 = 22
        MaxPool = 23
        relu5_1 = 25  relu5_2 = 27  relu5_3 = 29
    """

    # 所需截止层（取到最深目标层即可）
    _SLICE_END = 23   # relu4_3 之后的 MaxPool（idx=23）之前，取到 idx=22

    def __init__(self):
        super().__init__()
        vgg = tv_models.vgg16(weights=tv_models.VGG16_Weights.IMAGENET1K_V1)
        features = list(vgg.features.children())

        # 按层段切分，方便逐段 forward
        self.slice1 = nn.Sequential(*features[0:4])    # → relu1_2  (idx 3)
        self.slice2 = nn.Sequential(*features[4:9])    # → relu2_2  (idx 8)
        self.slice3 = nn.Sequential(*features[9:16])   # → relu3_3  (idx 15)
        self.slice4 = nn.Sequential(*features[16:23])  # → relu4_3  (idx 22)

        # 冻结所有参数
        for param in self.parameters():
            param.requires_grad_(False)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        h1 = self.slice1(x)   # relu1_2
        h2 = self.slice2(h1)  # relu2_2
        h3 = self.slice3(h2)  # relu3_3  ← 内容层
        h4 = self.slice4(h3)  # relu4_3

        return {
            "relu1_2": h1,
            "relu2_2": h2,
            "relu3_3": h3,
            "relu4_3": h4,
        }

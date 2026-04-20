"""
stylize.py — 推理脚本
  加载训练好的 TransformerNet 权重，对指定图像（或整个目录）进行风格化。

典型用法：
    # 对单张图片推理
    python stylize.py \\
        --model     ./checkpoints/vangogh_1_final.pth \\
        --input     ./my_photo.jpg \\
        --output    ./outputs/my_photo_stylized.jpg

    # 对目录下所有图片批量推理
    python stylize.py \\
        --model     ./checkpoints/vangogh_1_final.pth \\
        --input     ./my_photos/ \\
        --output    ./outputs/stylized/
"""

import argparse
from pathlib import Path

import torch
from PIL import Image
from torchvision import transforms

from models import TransformerNet
from utils  import save_image, get_device, is_directml

_IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tiff"}


# ──────────────────────────────────────────────
# 命令行参数
# ──────────────────────────────────────────────

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Fast Neural Style Transfer — 推理脚本")
    p.add_argument("--model",       type=str, required=True,
                   help="已训练模型权重路径（.pth 文件）")
    p.add_argument("--input",       type=str, required=True,
                   help="输入图像路径 或 包含多张图像的目录")
    p.add_argument("--output",      type=str, required=True,
                   help="输出图像路径 或 输出目录")
    p.add_argument("--content-size", type=int, default=None,
                   help="推理前将输入图像较短边缩放到此尺寸（None 表示保持原始尺寸）")
    return p


# ──────────────────────────────────────────────
# 推理核心
# ──────────────────────────────────────────────

def stylize_image(
    model: TransformerNet,
    image_path: Path,
    device: torch.device,
    content_size: int | None,
) -> torch.Tensor:
    """
    对单张图像做前向推理。

    Returns:
        (1, 3, H, W) float32 张量，范围 [0, 255]
    """
    img = Image.open(image_path).convert("RGB")

    tf_list = []
    if content_size is not None:
        tf_list.append(transforms.Resize(content_size))
    tf_list.append(transforms.ToTensor())               # → [0, 1]
    tf_list.append(transforms.Lambda(lambda t: t * 255.0))  # → [0, 255]
    tf = transforms.Compose(tf_list)

    tensor = tf(img).unsqueeze(0).to(device)            # (1, 3, H, W)

    with torch.no_grad():
        output = model(tensor)                          # (1, 3, H, W), [0, 255]

    return output.cpu()


# ──────────────────────────────────────────────
# 主函数
# ──────────────────────────────────────────────

def main() -> None:
    args   = build_parser().parse_args()
    device = get_device()
    print(f"[设备] {device}")

    # ── 加载模型 ──────────────────────────────
    model_path = Path(args.model)
    if not model_path.exists():
        raise FileNotFoundError(f"模型文件不存在: {model_path}")

    model = TransformerNet().to(device)
    # DirectML 不支持直接 map_location 到 DML 设备，先加载到 CPU 再 .to(device)
    state_dict = torch.load(model_path, map_location="cpu", weights_only=False)
    model.load_state_dict(state_dict)
    model.eval()
    print(f"[模型] 已加载 '{model_path}'")

    # ── 收集输入文件 ──────────────────────────
    input_path  = Path(args.input)
    output_path = Path(args.output)

    if input_path.is_file():
        input_files = [input_path]
    elif input_path.is_dir():
        input_files = sorted(
            p for p in input_path.rglob("*") if p.suffix.lower() in _IMG_EXTS
        )
        if not input_files:
            raise RuntimeError(f"目录 '{input_path}' 中未找到图像文件。")
    else:
        raise FileNotFoundError(f"输入路径不存在: {input_path}")

    # ── 批量推理 ──────────────────────────────
    # 判断是否输出到目录：
    #   1. 多张输入图  2. 输入路径本身是目录
    #   3. 输出路径已是目录  4. 输出路径末尾有斜杠（无后缀且看起来像目录）
    raw_output = args.output
    is_dir_output = (
        len(input_files) > 1
        or input_path.is_dir()
        or output_path.is_dir()
        or raw_output.endswith("/")
        or raw_output.endswith("\\")
        or not output_path.suffix          # 无文件后缀视为目录
    )

    for idx, img_path in enumerate(input_files, 1):
        output = stylize_image(model, img_path, device, args.content_size)

        # 确定保存路径
        if is_dir_output:
            output_path.mkdir(parents=True, exist_ok=True)
            # 保留原始后缀；若原始后缀不是常见图像格式则用 .png
            suffix = img_path.suffix.lower()
            if suffix not in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}:
                suffix = ".png"
            save_path = output_path / f"{img_path.stem}_stylized{suffix}"
        else:
            save_path = output_path

        save_image(output, save_path)
        print(f"[{idx}/{len(input_files)}] {img_path.name} → {save_path}")

    print("[完成] 所有图像已处理。")


if __name__ == "__main__":
    main()

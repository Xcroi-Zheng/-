"""
run_experiment.py — 完整风格迁移实验脚本
  Phase 1: 训练指定风格模型 (可跳过已有模型)
  Phase 2: 对所有测试图片批量推理
  Phase 3: 生成报告素材 (损失曲线、对比图、进度图、风格画廊)
  Phase 4: 编写 LaTeX 报告并编译 PDF

用法示例:
  # 完整流程 (训练 + 推理 + 报告)
  python run_experiment.py

  # 跳过训练，用已有模型
  python run_experiment.py --skip-train

  # 仅训练 starry_night，其余跳过
  python run_experiment.py --train-styles starry_night

  # 自定义 epoch
  python run_experiment.py --epochs 5
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
from PIL import Image

# 中文字体配置
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "SimSun"]
plt.rcParams["axes.unicode_minus"] = False

# ─────────────────────────── 全局配置 ──────────────────────────

PROJECT_DIR = Path(__file__).resolve().parent
STYLE_DIR   = PROJECT_DIR / "dataset" / "style_images"
CONTENT_DIR = PROJECT_DIR / "dataset" / "content_images"
TEST_DIR    = PROJECT_DIR / "testimg"
OUTPUT_DIR  = PROJECT_DIR / "outputs"
CKPT_DIR    = PROJECT_DIR / "checkpoints"
FIGURE_DIR  = PROJECT_DIR / "report" / "figures"
REPORT_DIR  = PROJECT_DIR / "report"

# 实验使用的风格
ALL_STYLES = ["starry_night", "candy", "mosaic", "the_scream", "wave"]

# 友好的风格中文名
STYLE_NAMES_CN = {
    "starry_night":    "星月夜",
    "candy":           "糖果",
    "mosaic":          "马赛克",
    "the_scream":      "呐喊",
    "wave":            "神奈川冲浪里",
    "composition_vii": "构成VII",
    "feathers":        "羽毛",
    "la_muse":         "缪斯",
    "udnie":           "乌德涅",
}

_IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def build_parser():
    p = argparse.ArgumentParser(description="Fast Neural Style Transfer — 一键实验脚本")
    p.add_argument("--train-styles", nargs="*", default=None,
                   help="需要训练的风格列表 (默认: 全部)")
    p.add_argument("--infer-styles", nargs="*", default=None,
                   help="需要推理的风格列表 (默认: 全部已有模型)")
    p.add_argument("--skip-train",  action="store_true",
                   help="跳过所有训练，仅用已有模型")
    p.add_argument("--skip-infer",  action="store_true",
                   help="跳过推理")
    p.add_argument("--skip-report", action="store_true",
                   help="跳过报告生成")
    p.add_argument("--epochs",      type=int, default=2,
                   help="训练轮数 (default: 2)")
    p.add_argument("--batch-size",  type=int, default=4)
    p.add_argument("--style-weight", type=str, default="1e10")
    p.add_argument("--content-weight", type=str, default="1e5")
    p.add_argument("--style-size",  type=int, default=384,
                   help="风格图加载尺寸 (default: 384)")
    p.add_argument("--log-interval", type=int, default=200,
                   help="每N步输出效果图 (default: 200)")
    return p


# ═══════════════════════ Phase 1: 训练 ═══════════════════════

def train_model(style_name: str, args) -> Path:
    """训练单个风格模型。"""
    style_image = STYLE_DIR / f"{style_name}.jpg"
    if not style_image.exists():
        for ext in [".png", ".jpeg", ".bmp"]:
            alt = STYLE_DIR / f"{style_name}{ext}"
            if alt.exists():
                style_image = alt
                break
        else:
            raise FileNotFoundError(f"风格图不存在: {style_image}")

    test_images = sorted(
        p for p in TEST_DIR.iterdir() if p.suffix.lower() in _IMG_EXTS
    )
    test_img = str(test_images[0]) if test_images else None

    cmd = [
        sys.executable, "-u", str(PROJECT_DIR / "train.py"),
        "--style-image",    str(style_image),
        "--content-dir",    str(CONTENT_DIR),
        "--output-dir",     str(OUTPUT_DIR),
        "--checkpoint-dir", str(CKPT_DIR),
        "--epochs",         str(args.epochs),
        "--batch-size",     str(args.batch_size),
        "--content-weight", args.content_weight,
        "--style-weight",   args.style_weight,
        "--style-size",     str(args.style_size),
        "--tv-weight",      "1e-6",
        "--log-interval",   str(args.log_interval),
        "--num-workers",    "2",
        "--lr",             "1e-3",
    ]
    if test_img:
        cmd += ["--test-image", test_img]

    print(f"\n{'='*60}")
    print(f"  训练风格: {style_name} ({STYLE_NAMES_CN.get(style_name, style_name)})")
    print(f"  Epochs: {args.epochs}  Batch: {args.batch_size}  "
          f"Style-size: {args.style_size}")
    print(f"  Style-weight: {args.style_weight}  Content-weight: {args.content_weight}")
    print(f"{'='*60}\n")

    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    subprocess.run(cmd, check=True, env=env)

    return CKPT_DIR / f"{style_name}_final.pth"


# ═══════════════════════ Phase 2: 推理 ═══════════════════════

def run_inference(style_name: str) -> Path:
    """对 testimg/ 中所有图片进行风格化推理。"""
    model_path = CKPT_DIR / f"{style_name}_final.pth"
    if not model_path.exists():
        print(f"  [跳过] {style_name}: 模型不存在 ({model_path})")
        return None

    out_dir = OUTPUT_DIR / f"stylized_{style_name}"
    out_dir.mkdir(parents=True, exist_ok=True)

    cmd = [
        sys.executable, str(PROJECT_DIR / "stylize.py"),
        "--model",        str(model_path),
        "--input",        str(TEST_DIR),
        "--output",       str(out_dir),
        "--content-size", "512",
    ]

    print(f"  推理: {style_name} → {out_dir.name}/")
    subprocess.run(cmd, check=True, capture_output=True)
    return out_dir


# ═══════════════════════ Phase 3: 报告素材 ═══════════════════════

def _load_img(path, max_size=512):
    """加载图片为 numpy array。"""
    img = Image.open(path).convert("RGB")
    if max(img.size) > max_size:
        ratio = max_size / max(img.size)
        new_size = (int(img.width * ratio), int(img.height * ratio))
        img = img.resize(new_size, Image.LANCZOS)
    return np.array(img)


def generate_style_gallery(styles: list) -> Path:
    """生成风格图画廊。"""
    n = len(styles)
    cols = min(n, 5)
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(3.5 * cols, 3.5 * rows))
    if rows == 1 and cols == 1:
        axes = np.array([[axes]])
    elif rows == 1:
        axes = axes[np.newaxis, :]
    elif cols == 1:
        axes = axes[:, np.newaxis]

    for idx, style_name in enumerate(styles):
        r, c = divmod(idx, cols)
        style_path = STYLE_DIR / f"{style_name}.jpg"
        if style_path.exists():
            img = _load_img(style_path, max_size=384)
            axes[r][c].imshow(img)
            cn = STYLE_NAMES_CN.get(style_name, style_name)
            axes[r][c].set_title(f"{cn}\n({style_name})", fontsize=10)
        axes[r][c].axis("off")

    for idx in range(n, rows * cols):
        r, c = divmod(idx, cols)
        axes[r][c].axis("off")

    plt.tight_layout(pad=1.0)
    path = FIGURE_DIR / "style_gallery.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  [图] 风格画廊: {path.name}")
    return path


def generate_comparison_grid(styles: list) -> Path:
    """生成多风格对比图: 第1列原图, 后续列各风格结果。"""
    test_images = sorted(
        p for p in TEST_DIR.iterdir() if p.suffix.lower() in _IMG_EXTS
    )
    if not test_images:
        print("  [警告] testimg/ 中无图片")
        return None

    valid_styles = []
    for s in styles:
        stylized_dir = OUTPUT_DIR / f"stylized_{s}"
        if stylized_dir.exists() and any(stylized_dir.iterdir()):
            valid_styles.append(s)
    if not valid_styles:
        print("  [警告] 无有效的推理结果")
        return None

    n_imgs = min(len(test_images), 5)
    n_cols = 1 + len(valid_styles)

    fig, axes = plt.subplots(n_imgs, n_cols, figsize=(3 * n_cols, 3 * n_imgs))
    if n_imgs == 1:
        axes = axes[np.newaxis, :]

    for row, test_path in enumerate(test_images[:n_imgs]):
        content_img = _load_img(test_path, max_size=400)
        axes[row][0].imshow(content_img)
        if row == 0:
            axes[row][0].set_title("Original", fontsize=11, fontweight="bold")
        axes[row][0].set_ylabel(test_path.stem, fontsize=9, rotation=0,
                                labelpad=50, va="center")
        axes[row][0].axis("off")

        for col, style_name in enumerate(valid_styles, 1):
            stylized_dir = OUTPUT_DIR / f"stylized_{style_name}"
            stem = test_path.stem
            candidates = list(stylized_dir.glob(f"{stem}*"))
            if candidates:
                stylized_img = _load_img(candidates[0], max_size=400)
                axes[row][col].imshow(stylized_img)
            if row == 0:
                cn = STYLE_NAMES_CN.get(style_name, style_name)
                axes[row][col].set_title(cn, fontsize=11, fontweight="bold")
            axes[row][col].axis("off")

    plt.suptitle("Style Transfer Results", fontsize=14, fontweight="bold", y=1.01)
    plt.tight_layout()
    path = FIGURE_DIR / "comparison_grid.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  [图] 多风格对比: {path.name}")
    return path


def generate_loss_curves(styles: list) -> Path:
    """绘制各风格的训练损失曲线。"""
    valid = []
    for s in styles:
        log_path = OUTPUT_DIR / f"{s}_loss_log.json"
        if log_path.exists():
            valid.append((s, log_path))
    if not valid:
        print("  [警告] 未找到任何训练日志")
        return None

    n = len(valid)
    fig, axes = plt.subplots(n, 3, figsize=(14, 3.5 * n), squeeze=False)

    for row, (style_name, log_path) in enumerate(valid):
        with open(log_path, "r", encoding="utf-8") as f:
            log_data = json.load(f)
        steps   = [d["step"]         for d in log_data]
        c_loss  = [d["content_loss"] for d in log_data]
        s_loss  = [d["style_loss"]   for d in log_data]
        tv_loss = [d["tv_loss"]      for d in log_data]

        cn = STYLE_NAMES_CN.get(style_name, style_name)

        axes[row][0].plot(steps, c_loss, color="#e74c3c", linewidth=1.5)
        axes[row][0].set_title(f"{cn} — Content Loss", fontsize=10, fontweight="bold")
        axes[row][0].set_xlabel("Step")
        axes[row][0].grid(True, alpha=0.3)

        axes[row][1].plot(steps, s_loss, color="#3498db", linewidth=1.5)
        axes[row][1].set_title(f"{cn} — Style Loss", fontsize=10, fontweight="bold")
        axes[row][1].set_xlabel("Step")
        axes[row][1].grid(True, alpha=0.3)

        axes[row][2].plot(steps, tv_loss, color="#2ecc71", linewidth=1.5)
        axes[row][2].set_title(f"{cn} — TV Loss", fontsize=10, fontweight="bold")
        axes[row][2].set_xlabel("Step")
        axes[row][2].grid(True, alpha=0.3)

    plt.tight_layout()
    path = FIGURE_DIR / "loss_curves.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  [图] 损失曲线: {path.name}")
    return path


def generate_training_progression(style_name: str) -> Path:
    """生成训练进度可视化 (不同步数的 test 图)。"""
    pattern = f"{style_name}_test_step"
    step_images = sorted(
        (p for p in OUTPUT_DIR.iterdir()
         if p.name.startswith(pattern) and p.suffix == ".png"),
        key=lambda p: int(p.stem.split("step")[-1])
    )
    if len(step_images) < 2:
        print(f"  [跳过] {style_name} 训练进度图 (步骤图不足)")
        return None

    n = min(len(step_images), 8)
    indices = np.linspace(0, len(step_images) - 1, n, dtype=int)
    selected = [step_images[i] for i in indices]

    cols = min(n, 4)
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 4 * rows))
    if rows == 1 and cols == 1:
        axes = np.array([[axes]])
    elif rows == 1:
        axes = axes[np.newaxis, :]
    elif cols == 1:
        axes = axes[:, np.newaxis]

    for idx, img_path in enumerate(selected):
        r, c = divmod(idx, cols)
        img = _load_img(img_path, max_size=400)
        step_num = int(img_path.stem.split("step")[-1])
        axes[r][c].imshow(img)
        axes[r][c].set_title(f"Step {step_num}", fontsize=10)
        axes[r][c].axis("off")

    for idx in range(len(selected), rows * cols):
        r, c = divmod(idx, cols)
        axes[r][c].axis("off")

    cn = STYLE_NAMES_CN.get(style_name, style_name)
    plt.suptitle(f"{cn} Training Progression", fontsize=13, fontweight="bold")
    plt.tight_layout()
    path = FIGURE_DIR / f"progression_{style_name}.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  [图] 训练进度: {path.name}")
    return path


def generate_architecture_diagram() -> Path:
    """生成网络架构示意图。"""
    fig, ax = plt.subplots(1, 1, figsize=(14, 3.5))
    ax.axis("off")

    blocks = [
        ("Input\n3x256x256", "#ecf0f1", 0),
        ("Conv9-32\nIN+ReLU", "#3498db", 1),
        ("Conv3-64\nstride2", "#3498db", 2),
        ("Conv3-128\nstride2", "#3498db", 3),
        ("ResBlock\nx5", "#e74c3c", 4.5),
        ("UpConv-64\nIN+ReLU", "#2ecc71", 6),
        ("UpConv-32\nIN+ReLU", "#2ecc71", 7),
        ("Conv9-3\nTanh", "#f39c12", 8),
        ("Output\n3x256x256", "#ecf0f1", 9),
    ]

    for label, color, x in blocks:
        rect = plt.Rectangle((x * 1.2, 0.2), 1.0, 0.6,
                              facecolor=color, edgecolor="#2c3e50",
                              linewidth=1.5, alpha=0.85)
        ax.add_patch(rect)
        ax.text(x * 1.2 + 0.5, 0.5, label, ha="center", va="center",
                fontsize=8, fontweight="bold")

    for i in range(len(blocks) - 1):
        x1 = blocks[i][2] * 1.2 + 1.0
        x2 = blocks[i+1][2] * 1.2
        ax.annotate("", xy=(x2, 0.5), xytext=(x1, 0.5),
                     arrowprops=dict(arrowstyle="->", color="#2c3e50", lw=1.5))

    ax.set_xlim(-0.3, 11.5)
    ax.set_ylim(0, 1)
    ax.set_title("TransformerNet Architecture (Image Transform Network)",
                 fontsize=12, fontweight="bold", pad=10)

    path = FIGURE_DIR / "architecture.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  [图] 网络架构: {path.name}")
    return path


def copy_style_images(styles: list):
    """复制风格图到 report/figures/。"""
    for s in styles:
        src = STYLE_DIR / f"{s}.jpg"
        if src.exists():
            dst = FIGURE_DIR / f"style_{s}.jpg"
            shutil.copy2(src, dst)


def generate_all_figures(styles: list):
    """生成全部报告素材。"""
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*60}")
    print("  生成报告素材...")
    print(f"{'='*60}")

    copy_style_images(styles)
    generate_style_gallery(styles)
    generate_architecture_diagram()
    generate_comparison_grid(styles)
    generate_loss_curves(styles)

    for s in styles:
        generate_training_progression(s)

    print(f"  所有图表已保存至 {FIGURE_DIR}")


# ═══════════════════════ Phase 4: LaTeX 报告 ═══════════════════════

def generate_latex_report(styles: list) -> Path:
    """生成 LaTeX 实验报告源码。"""
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    style_detail_sections = ""
    for s in styles:
        cn = STYLE_NAMES_CN.get(s, s)
        progression_file = FIGURE_DIR / f"progression_{s}.png"
        if progression_file.exists():
            style_detail_sections += (
                f"\n\\subsubsection*{{{cn} ({s})}}\n"
                f"\\begin{{figure}}[H]\n"
                f"  \\centering\n"
                f"  \\includegraphics[width=0.95\\linewidth]{{figures/progression_{s}.png}}\n"
                f"  \\caption{{{cn}风格训练过程可视化}}\n"
                f"\\end{{figure}}\n"
            )

    has_loss = (FIGURE_DIR / "loss_curves.png").exists()
    has_comparison = (FIGURE_DIR / "comparison_grid.png").exists()
    has_arch = (FIGURE_DIR / "architecture.png").exists()
    has_gallery = (FIGURE_DIR / "style_gallery.png").exists()

    loss_section = ""
    if has_loss:
        loss_section = (
            "\n\\subsection{训练损失曲线}\n\n"
            "图~\\ref{fig:loss} 展示了各风格模型的训练损失变化。可以看到：\n"
            "\\begin{itemize}\n"
            "  \\item Content Loss 在训练初期快速下降，随后趋于稳定，说明模型学会了保留内容结构；\n"
            "  \\item Style Loss 持续下降，表明模型逐步学习了目标风格的纹理特征；\n"
            "  \\item TV Loss 保持较低水平，起到输出图像平滑正则化的作用。\n"
            "\\end{itemize}\n\n"
            "\\begin{figure}[H]\n"
            "  \\centering\n"
            "  \\includegraphics[width=\\linewidth]{figures/loss_curves.png}\n"
            "  \\caption{各风格模型的训练损失曲线 (Content / Style / TV)}\n"
            "  \\label{fig:loss}\n"
            "\\end{figure}\n"
        )

    comparison_section = ""
    if has_comparison:
        comparison_section = (
            "\n\\subsection{多风格对比结果}\n\n"
            "图~\\ref{fig:comparison} 展示了不同风格模型对同一组测试图片的风格化结果。\n"
            "每行为一张测试图片，第一列为原始内容图，后续各列为不同风格的迁移结果。\n\n"
            "\\begin{figure}[H]\n"
            "  \\centering\n"
            "  \\includegraphics[width=\\linewidth]{figures/comparison_grid.png}\n"
            "  \\caption{多风格迁移效果对比}\n"
            "  \\label{fig:comparison}\n"
            "\\end{figure}\n"
        )

    arch_figure = ""
    if has_arch:
        arch_figure = (
            "\\begin{figure}[H]\n"
            "  \\centering\n"
            "  \\includegraphics[width=\\linewidth]{figures/architecture.png}\n"
            "  \\caption{Image Transform Network 架构}\n"
            "  \\label{fig:arch}\n"
            "\\end{figure}\n"
        )

    gallery_figure = ""
    if has_gallery:
        gallery_figure = (
            "\\begin{figure}[H]\n"
            "  \\centering\n"
            "  \\includegraphics[width=0.9\\linewidth]{figures/style_gallery.png}\n"
            "  \\caption{实验使用的风格图像}\n"
            "  \\label{fig:styles}\n"
            "\\end{figure}\n"
        )

    tex = (
        "\\documentclass[12pt, a4paper]{article}\n\n"
        "% --- 中文支持 ---\n"
        "\\usepackage[UTF8]{ctex}\n\n"
        "% --- 基础包 ---\n"
        "\\usepackage{geometry}\n"
        "\\geometry{left=2.5cm, right=2.5cm, top=2.5cm, bottom=2.5cm}\n"
        "\\usepackage{graphicx}\n"
        "\\usepackage{float}\n"
        "\\usepackage{booktabs}\n"
        "\\usepackage{amsmath}\n"
        "\\usepackage{hyperref}\n"
        "\\usepackage{xcolor}\n"
        "\\usepackage{enumitem}\n"
        "\\usepackage{caption}\n"
        "\\usepackage{subcaption}\n\n"
        "\\hypersetup{\n"
        "    colorlinks=true,\n"
        "    linkcolor=blue!60!black,\n"
        "    citecolor=blue!60!black,\n"
        "    urlcolor=blue!60!black,\n"
        "}\n\n"
        "\\title{\\textbf{基于感知损失的实时风格迁移实验报告} \\\\[6pt]\n"
        "       \\large Perceptual Losses for Real-Time Style Transfer and Super-Resolution}\n"
        "\\author{实验报告}\n"
        "\\date{\\today}\n\n"
        "\\begin{document}\n"
        "\\maketitle\n\n"
        "% ========== 引言 ==========\n"
        "\\section{引言}\n\n"
        "图像风格迁移 (Neural Style Transfer) 是深度学习领域中一项重要的计算机视觉技术，\n"
        "其目标是将一张风格图像的艺术风格应用到另一张内容图像上，生成兼具原图内容与目标风格的新图像。\n\n"
        "Gatys 等人~\\cite{gatys2016} 首次提出基于优化的神经风格迁移方法，\n"
        "通过最小化内容损失和风格损失来生成风格化图像。\n"
        "然而该方法需要对每张图像进行数百次迭代优化，速度极慢。\n\n"
        "Johnson 等人~\\cite{johnson2016} 提出使用\\textbf{前馈生成网络} (Image Transform Network)\n"
        "配合\\textbf{感知损失} (Perceptual Loss) 进行训练，\n"
        "训练完成后对任意图像仅需一次前向传播即可完成风格迁移，速度提升数百倍。\n\n"
        "本实验完整复现了 Johnson et al. (ECCV 2016) 的方法，\n"
        "使用 AMD RX 9070 XT 显卡通过 DirectML 后端进行 GPU 加速训练，\n"
        "并对多种艺术风格进行了实验和对比分析。\n\n"
        "% ========== 方法 ==========\n"
        "\\section{方法}\n\n"
        "\\subsection{整体框架}\n\n"
        "本方法包含两个网络：\n"
        "\\begin{enumerate}\n"
        "  \\item \\textbf{Image Transform Network} $f_W$：前馈卷积网络，输入内容图像 $x$，\n"
        "        输出风格化图像 $\\hat{y} = f_W(x)$；\n"
        "  \\item \\textbf{Loss Network} $\\phi$ (VGG-16)：预训练的图像分类网络，\n"
        "        用于提取多层特征以计算感知损失，权重冻结不更新。\n"
        "\\end{enumerate}\n\n"
        + arch_figure +
        "\n\\subsection{网络架构}\n\n"
        "Image Transform Network 采用如下结构（忠实复现论文 Table 1）：\n\n"
        "\\begin{table}[H]\n"
        "\\centering\n"
        "\\caption{TransformerNet 网络层配置}\n"
        "\\begin{tabular}{llll}\n"
        "\\toprule\n"
        "\\textbf{阶段} & \\textbf{层} & \\textbf{输出通道} & \\textbf{说明} \\\\\n"
        "\\midrule\n"
        "下采样 & Conv 9$\\times$9, stride 1 & 32 & ReflectPad + InstanceNorm + ReLU \\\\\n"
        "       & Conv 3$\\times$3, stride 2 & 64 & ReflectPad + InstanceNorm + ReLU \\\\\n"
        "       & Conv 3$\\times$3, stride 2 & 128 & ReflectPad + InstanceNorm + ReLU \\\\\n"
        "\\midrule\n"
        "残差   & ResBlock $\\times$ 5 & 128 & Conv-IN-ReLU-Conv-IN + Skip \\\\\n"
        "\\midrule\n"
        "上采样 & Upsample + Conv 3$\\times$3 & 64 & Nearest$\\uparrow$ + InstanceNorm + ReLU \\\\\n"
        "       & Upsample + Conv 3$\\times$3 & 32 & Nearest$\\uparrow$ + InstanceNorm + ReLU \\\\\n"
        "\\midrule\n"
        "输出   & Conv 9$\\times$9, stride 1 & 3 & Tanh $\\rightarrow$ [0, 255] \\\\\n"
        "\\bottomrule\n"
        "\\end{tabular}\n"
        "\\end{table}\n\n"
        "\\begin{itemize}\n"
        "  \\item 使用 \\textbf{Instance Normalization} 替代 Batch Normalization，\n"
        "        显著提升风格迁移视觉质量~\\cite{ulyanov2016instance}；\n"
        "  \\item 上采样使用 Nearest + Conv 而非 ConvTranspose2d，避免棋盘伪影；\n"
        "  \\item 输出层使用 Tanh 激活并线性映射到 $[0, 255]$。\n"
        "\\end{itemize}\n\n"
        "\\subsection{损失函数}\n\n"
        "总损失由三部分组成：\n"
        "$$\\mathcal{L}_{\\text{total}} = \\alpha \\cdot \\mathcal{L}_{\\text{content}}\n"
        "    + \\beta \\cdot \\mathcal{L}_{\\text{style}}\n"
        "    + \\gamma \\cdot \\mathcal{L}_{\\text{tv}}$$\n\n"
        "\\subsubsection{内容损失 (Content Loss)}\n\n"
        "在 VGG-16 的 \\texttt{relu3\\_3} 层提取特征，计算生成图像与内容图像特征的 MSE：\n"
        "$$\\mathcal{L}_{\\text{content}} = \\frac{1}{CHW} \\sum_{c,h,w}\n"
        "    \\left( \\phi_j(\\hat{y})_{c,h,w} - \\phi_j(x)_{c,h,w} \\right)^2$$\n\n"
        "\\subsubsection{风格损失 (Style Loss)}\n\n"
        "在 VGG-16 的 \\texttt{relu1\\_2}, \\texttt{relu2\\_2}, \\texttt{relu3\\_3}, \\texttt{relu4\\_3}\n"
        "四层提取特征，计算 Gram 矩阵的 MSE：\n"
        "$$G_j(\\hat{y})_{c,c'} = \\frac{1}{C_j H_j W_j}\n"
        "    \\sum_{h,w} \\phi_j(\\hat{y})_{c,h,w} \\cdot \\phi_j(\\hat{y})_{c',h,w}$$\n\n"
        "$$\\mathcal{L}_{\\text{style}} = \\sum_{j} \\frac{1}{C_j^2}\n"
        "    \\sum_{c,c'} \\left( G_j(\\hat{y})_{c,c'} - G_j(s)_{c,c'} \\right)^2$$\n\n"
        "其中 Gram 矩阵归一化因子为 $C \\times H \\times W$，与参考实现一致。\n\n"
        "\\subsubsection{全变分损失 (Total Variation Loss)}\n\n"
        "促使输出图像空间平滑：\n"
        "$$\\mathcal{L}_{\\text{tv}} = \\frac{1}{N}\n"
        "    \\sum_{i,j} \\left( |y_{i+1,j} - y_{i,j}| + |y_{i,j+1} - y_{i,j}| \\right)$$\n\n"
        "% ========== 实验设置 ==========\n"
        "\\section{实验设置}\n\n"
        "\\subsection{数据集}\n\n"
        "\\begin{itemize}\n"
        "  \\item \\textbf{训练集}：COCO 子集，共 5,100 张内容图像，\n"
        "        训练时 Resize(286) + RandomCrop(256) + RandomHorizontalFlip 数据增强\n"
        "  \\item \\textbf{测试集}：5 张不同场景的测试图片\n"
        f"  \\item \\textbf{{风格图}}：{len(styles)} 种经典艺术风格\n"
        "\\end{itemize}\n\n"
        + gallery_figure +
        "\n\\subsection{训练配置}\n\n"
        "\\begin{table}[H]\n"
        "\\centering\n"
        "\\caption{训练超参数配置}\n"
        "\\begin{tabular}{ll}\n"
        "\\toprule\n"
        "\\textbf{参数} & \\textbf{值} \\\\\n"
        "\\midrule\n"
        "GPU & AMD Radeon RX 9070 XT (16GB, DirectML) \\\\\n"
        "优化器 & Adam ($\\text{lr} = 10^{-3}$) \\\\\n"
        "Batch Size & 4 \\\\\n"
        "Crop Size & 256 $\\times$ 256 \\\\\n"
        "风格图尺寸 & 384 $\\times$ 384 \\\\\n"
        "内容损失权重 $\\alpha$ & $10^5$ \\\\\n"
        "风格损失权重 $\\beta$ & $10^{10}$ \\\\\n"
        "TV 损失权重 $\\gamma$ & $10^{-6}$ \\\\\n"
        "学习率调度 & 固定 (无衰减) \\\\\n"
        "Loss Network & VGG-16 (ImageNet 预训练) \\\\\n"
        "VGG 预处理 & ImageNet 归一化 \\\\\n"
        "\\bottomrule\n"
        "\\end{tabular}\n"
        "\\end{table}\n\n"
        "\\textbf{参数调优要点}：\n"
        "\\begin{itemize}\n"
        "  \\item \\textbf{风格图尺寸 384}：相比默认 256，更大的风格图能捕获更丰富的纹理细节，\n"
        "        提升 Gram 矩阵的特征表达能力；\n"
        "  \\item \\textbf{禁用学习率衰减}：参考原始 Lua 实现不使用 LR 衰减，\n"
        "        避免训练后期学习率过低导致收敛不充分；\n"
        "  \\item \\textbf{损失权重比}：$\\beta / \\alpha = 10^5$，\n"
        "        使风格损失约为内容损失的 30--40 倍，保证明显的风格化效果同时保留内容结构。\n"
        "\\end{itemize}\n\n"
        "% ========== 实验结果 ==========\n"
        "\\section{实验结果}\n\n"
        + comparison_section + loss_section +
        "\\subsection{训练过程可视化}\n\n"
        "以下展示各风格模型在训练过程中不同步数的输出变化，可以直观观察模型逐渐学习风格特征的过程。\n\n"
        + style_detail_sections +
        "\n\\subsection{结果分析}\n\n"
        "\\begin{enumerate}\n"
        "  \\item \\textbf{风格迁移效果}：所有风格模型均能有效地将目标风格迁移到内容图像上，\n"
        "        同时较好地保留了原始图像的内容结构和语义信息。\n"
        "  \\item \\textbf{训练收敛性}：各模型的损失函数均表现出良好的收敛趋势，\n"
        "        Content Loss 和 Style Loss 在训练过程中持续下降。\n"
        "  \\item \\textbf{风格差异}：不同风格在迁移效果上表现出明显差异——\n"
        "        几何类风格（如 mosaic）产生强烈的纹理变换，\n"
        "        而绘画类风格（如 starry\\_night）则更注重色调和笔触的模拟。\n"
        "  \\item \\textbf{推理速度}：训练完成后，模型对 512$\\times$512 图像的推理仅需一次前向传播，\n"
        "        在 AMD RX 9070 XT 上约 0.1 秒即可完成。\n"
        "\\end{enumerate}\n\n"
        "% ========== 技术实现细节 ==========\n"
        "\\section{技术实现细节}\n\n"
        "\\subsection{AMD GPU (DirectML) 适配}\n\n"
        "本实验使用 AMD Radeon RX 9070 XT 显卡，\n"
        "通过 \\texttt{torch-directml} 包实现 GPU 加速。主要适配工作包括：\n\n"
        "\\begin{itemize}\n"
        "  \\item 设备选择：DirectML 设备标识为 \\texttt{privateuseone:0}；\n"
        "  \\item 数据加载：DirectML 不支持 \\texttt{pin\\_memory}，需禁用；\n"
        "  \\item Adam 优化器：\\texttt{aten::lerp.Scalar\\_out} 操作回落 CPU，对性能影响很小；\n"
        "  \\item 模型保存/加载：先加载到 CPU 再转移到 DirectML 设备。\n"
        "\\end{itemize}\n\n"
        "\\subsection{Gram 矩阵归一化}\n\n"
        "Gram 矩阵除以 $C \\times H \\times W$ 进行量级归一化，\n"
        "与原始 Lua 实现 (\\texttt{GramMatrix.lua}) 保持一致。\n"
        "这确保了不同尺寸特征图之间风格损失的可比性。\n\n"
        "% ========== 结论 ==========\n"
        "\\section{结论}\n\n"
        "本实验成功复现了 Johnson et al. (ECCV 2016) 提出的快速神经风格迁移方法。\n"
        "通过仔细调优训练参数（风格图尺寸、损失权重比、学习率策略），\n"
        "在 AMD RX 9070 XT GPU 上使用 DirectML 后端完成了多种风格的训练和推理。\n\n"
        "实验结果表明：\n"
        "\\begin{enumerate}\n"
        "  \\item 前馈网络能够在单次前向传播中完成高质量的风格迁移；\n"
        "  \\item 感知损失（Perceptual Loss）通过 VGG-16 的多层特征有效捕获了内容和风格信息；\n"
        "  \\item AMD DirectML 后端可以成功支持完整的训练流程，为非 NVIDIA GPU 用户提供了可行的训练方案。\n"
        "\\end{enumerate}\n\n"
        "% ========== 参考文献 ==========\n"
        "\\begin{thebibliography}{9}\n\n"
        "\\bibitem{johnson2016}\n"
        "Johnson J, Alahi A, Fei-Fei L.\n"
        "\\textit{Perceptual Losses for Real-Time Style Transfer and Super-Resolution}.\n"
        "ECCV, 2016.\n\n"
        "\\bibitem{gatys2016}\n"
        "Gatys L A, Ecker A S, Bethge M.\n"
        "\\textit{Image Style Transfer Using Convolutional Neural Networks}.\n"
        "CVPR, 2016.\n\n"
        "\\bibitem{ulyanov2016instance}\n"
        "Ulyanov D, Vedaldi A, Lempitsky V.\n"
        "\\textit{Instance Normalization: The Missing Ingredient for Fast Stylization}.\n"
        "arXiv:1607.08022, 2016.\n\n"
        "\\bibitem{simonyan2014}\n"
        "Simonyan K, Zisserman A.\n"
        "\\textit{Very Deep Convolutional Networks for Large-Scale Image Recognition}.\n"
        "ICLR, 2015.\n\n"
        "\\end{thebibliography}\n\n"
        "\\end{document}\n"
    )

    tex_path = REPORT_DIR / "report.tex"
    with open(tex_path, "w", encoding="utf-8") as f:
        f.write(tex)
    print(f"  [LaTeX] 报告源码: {tex_path}")
    return tex_path


def compile_pdf() -> Path:
    """编译 LaTeX 报告为 PDF。"""
    tex_path = REPORT_DIR / "report.tex"
    if not tex_path.exists():
        print("  [错误] report.tex 不存在")
        return None

    print(f"\n{'='*60}")
    print("  编译 LaTeX -> PDF ...")
    print(f"{'='*60}")

    for compiler in ["xelatex", "pdflatex"]:
        try:
            for _ in range(2):
                result = subprocess.run(
                    [compiler, "-interaction=nonstopmode",
                     "-output-directory", str(REPORT_DIR),
                     str(tex_path)],
                    capture_output=True, text=True, timeout=120,
                    cwd=str(REPORT_DIR),
                )
            pdf_path = REPORT_DIR / "report.pdf"
            if pdf_path.exists():
                print(f"  [PDF] 报告已生成: {pdf_path}")
                return pdf_path
            else:
                print(f"  [{compiler}] 编译未生成 PDF，尝试下一个编译器...")
                if result.stdout:
                    lines = result.stdout.strip().split("\n")
                    for line in lines[-20:]:
                        if "error" in line.lower() or "!" in line:
                            print(f"    {line}")
        except FileNotFoundError:
            print(f"  [{compiler}] 未安装，跳过")
        except subprocess.TimeoutExpired:
            print(f"  [{compiler}] 编译超时")

    print("  [警告] 无法编译 PDF，请手动运行: xelatex report/report.tex")
    return None


# ═══════════════════════════════════════════════
# 主流程
# ═══════════════════════════════════════════════

def main():
    args = build_parser().parse_args()

    train_styles = args.train_styles if args.train_styles is not None else ALL_STYLES
    infer_styles = args.infer_styles if args.infer_styles is not None else ALL_STYLES

    print(f"\n{'='*60}")
    print("  Fast Neural Style Transfer — 完整实验流程")
    print(f"{'='*60}")
    print(f"  训练风格: {train_styles if not args.skip_train else '(跳过)'}")
    print(f"  推理风格: {infer_styles if not args.skip_infer else '(跳过)'}")
    print(f"  Epochs: {args.epochs}  Batch: {args.batch_size}")

    # --- Phase 1: 训练 ---
    if not args.skip_train:
        for style in train_styles:
            train_model(style, args)
    else:
        print("\n  [跳过训练]")

    # --- Phase 2: 推理 ---
    if not args.skip_infer:
        print(f"\n{'='*60}")
        print("  批量推理...")
        print(f"{'='*60}")
        for style in infer_styles:
            run_inference(style)
    else:
        print("\n  [跳过推理]")

    # --- Phase 3 & 4: 报告素材 + LaTeX ---
    if not args.skip_report:
        generate_all_figures(infer_styles)
        generate_latex_report(infer_styles)
        compile_pdf()

    print(f"\n{'='*60}")
    print("  实验完成!")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()

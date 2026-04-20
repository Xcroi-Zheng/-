"""
gen_figures.py — 生成实验报告所需的所有图片
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import FancyArrowPatch
import numpy as np
from pathlib import Path
from PIL import Image
import json

# 中文字体
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "SimSun"]
plt.rcParams["axes.unicode_minus"] = False

PROJECT = Path(__file__).resolve().parent
TESTIMG = PROJECT / "testimg"
STYLE_DIR = PROJECT / "dataset" / "style_images"
REPORT_IMG = PROJECT / "outputs" / "report"
FIGURES = PROJECT / "report" / "figures"
OUTPUT_DIR = PROJECT / "outputs"
FIGURES.mkdir(parents=True, exist_ok=True)


def load_img(path, max_size=None):
    img = Image.open(path).convert("RGB")
    if max_size and max(img.size) > max_size:
        r = max_size / max(img.size)
        img = img.resize((int(img.width * r), int(img.height * r)), Image.LANCZOS)
    return np.array(img)


# ── 1. 风格图画廊 ────────────────────────────────────────────────
def fig_style_gallery():
    styles = [
        ("starry_night", "星月夜\n(Van Gogh, 1889)"),
        ("mosaic",        "马赛克\n(彩色镶嵌艺术)"),
        ("candy",         "糖果\n(抽象色彩)"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.5))
    for ax, (name, label) in zip(axes, styles):
        img = load_img(STYLE_DIR / f"{name}.jpg", max_size=512)
        ax.imshow(img)
        ax.set_title(label, fontsize=13, fontweight="bold", pad=8)
        ax.axis("off")
    plt.tight_layout(pad=1.5)
    out = FIGURES / "style_gallery.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  [√] {out.name}")


# ── 2. 网络架构图 ────────────────────────────────────────────────
def fig_architecture():
    fig, ax = plt.subplots(figsize=(16, 4))
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 4)
    ax.axis("off")

    blocks = [
        (0.3,  "Input\n3×256×256",     "#ecf0f1", "#7f8c8d"),
        (2.0,  "Conv 9×9\nstride1\nIN+ReLU\n→32ch",  "#aed6f1", "#2980b9"),
        (3.7,  "Conv 3×3\nstride2\nIN+ReLU\n→64ch",  "#aed6f1", "#2980b9"),
        (5.4,  "Conv 3×3\nstride2\nIN+ReLU\n→128ch", "#aed6f1", "#2980b9"),
        (7.1,  "ResBlock×5\n128ch",                   "#f1948a", "#c0392b"),
        (8.8,  "Up×2\nConv 3×3\nIN+ReLU\n→64ch",     "#a9dfbf", "#27ae60"),
        (10.5, "Up×2\nConv 3×3\nIN+ReLU\n→32ch",     "#a9dfbf", "#27ae60"),
        (12.2, "Conv 9×9\nstride1\nTanh\n→3ch",       "#f9e79f", "#d4ac0d"),
        (13.9, "Output\n3×256×256",    "#ecf0f1", "#7f8c8d"),
    ]
    W, H, Y = 1.5, 3.2, 0.4
    for x, label, fc, ec in blocks:
        rect = plt.Rectangle((x, Y), W, H, facecolor=fc, edgecolor=ec,
                              linewidth=2, alpha=0.9, zorder=2)
        ax.add_patch(rect)
        ax.text(x + W/2, Y + H/2, label, ha="center", va="center",
                fontsize=8.5, fontweight="bold", zorder=3)

    for i in range(len(blocks) - 1):
        x1 = blocks[i][0] + W
        x2 = blocks[i+1][0]
        ax.annotate("", xy=(x2, Y + H/2), xytext=(x1, Y + H/2),
                    arrowprops=dict(arrowstyle="-|>", color="#2c3e50",
                                   lw=2, mutation_scale=18), zorder=4)

    # 标注 VGG Loss Network 位于下方
    ax.text(8.0, 0.1, "↑ Perceptual Loss (VGG-16 frozen, 提取 relu1_2 / relu2_2 / relu3_3 / relu4_3 特征)",
            ha="center", va="bottom", fontsize=9, color="#7f8c8d", style="italic")
    ax.set_title("Image Transform Network — TransformerNet 架构",
                 fontsize=13, fontweight="bold", pad=10)

    out = FIGURES / "architecture.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  [√] {out.name}")


# ── 3. 结果对比图（3组：cat×2, wenzhou×1, tower×1）────────────────
def fig_results():
    rows = [
        # (内容图, 风格图, 结果图, 内容标签, 风格标签)
        (TESTIMG / "cat.jpg",     STYLE_DIR / "mosaic.jpg",        REPORT_IMG / "cat_mosaic.jpg",     "猫 (内容图)", "马赛克 (风格图)", "cat + mosaic"),
        (TESTIMG / "cat.jpg",     STYLE_DIR / "starry_night.jpg",  REPORT_IMG / "cat_starry.jpg",     "猫 (内容图)", "星月夜 (风格图)", "cat + starry night"),
        (TESTIMG / "wenzhou.jpg", STYLE_DIR / "mosaic.jpg",        REPORT_IMG / "wenzhou_mosaic.jpg", "温州 (内容图)", "马赛克 (风格图)", "wenzhou + mosaic"),
        (TESTIMG / "tower.png",   STYLE_DIR / "candy.jpg",         REPORT_IMG / "tower_candy.jpg",    "塔楼 (内容图)", "糖果 (风格图)", "tower + candy"),
    ]

    fig, axes = plt.subplots(4, 3, figsize=(13, 18))
    col_titles = ["内容图 (Content)", "风格图 (Style)", "迁移结果 (Output)"]
    for j, ct in enumerate(col_titles):
        axes[0][j].set_title(ct, fontsize=13, fontweight="bold", pad=10)

    for i, (content, style, result, cl, sl, rl) in enumerate(rows):
        for j, (path, label) in enumerate([(content, cl), (style, sl), (result, rl)]):
            img = load_img(path, max_size=400)
            axes[i][j].imshow(img)
            axes[i][j].axis("off")
            if j == 0:
                axes[i][j].set_ylabel(label, fontsize=10, rotation=0,
                                      labelpad=60, va="center")

    plt.suptitle("风格迁移结果展示", fontsize=15, fontweight="bold", y=1.005)
    plt.tight_layout(h_pad=2.0)
    out = FIGURES / "results_grid.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  [√] {out.name}")


# ── 4. starry_night 训练进度图 ──────────────────────────────────
def fig_progression_starry():
    steps = [200, 400, 600, 800, 1000, 1200, 1400, 1600, 1800, 2000, 2200, 2400, 2550]
    # 查找实际存在的文件
    found = []
    for s in steps:
        p = OUTPUT_DIR / f"starry_night_test_step{s}.png"
        if p.exists():
            found.append((s, p))
    if len(found) < 2:
        print("  [跳过] starry_night 进度图（图片不足）")
        return

    n = min(len(found), 8)
    idx = np.linspace(0, len(found) - 1, n, dtype=int)
    selected = [found[i] for i in idx]

    cols = 4
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(4.5 * cols, 4.5 * rows))
    axes = np.array(axes).reshape(rows, cols)

    for k, (step, path) in enumerate(selected):
        r, c = divmod(k, cols)
        img = load_img(path, max_size=400)
        axes[r][c].imshow(img)
        axes[r][c].set_title(f"Step {step}", fontsize=11, fontweight="bold")
        axes[r][c].axis("off")
    for k in range(len(selected), rows * cols):
        r, c = divmod(k, cols)
        axes[r][c].axis("off")

    plt.suptitle("星月夜 (starry_night) 训练过程可视化", fontsize=14, fontweight="bold")
    plt.tight_layout()
    out = FIGURES / "progression_starry.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  [√] {out.name}")


# ── 5. 训练损失曲线（三个风格）────────────────────────────────
def fig_loss_curves():
    styles = [
        ("starry_night", "星月夜", "#3498db"),
        ("mosaic",       "马赛克", "#e74c3c"),
        ("candy",        "糖果",   "#2ecc71"),
    ]
    valid = []
    for name, cn, color in styles:
        p = OUTPUT_DIR / f"{name}_loss_log.json"
        if p.exists():
            with open(p, "r", encoding="utf-8") as f:
                data = json.load(f)
            valid.append((cn, color, data))
        else:
            print(f"  [跳过] {name} 损失日志不存在")

    if not valid:
        print("  [跳过] 无损失日志")
        return

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    loss_keys = [("content_loss", "Content Loss"), ("style_loss", "Style Loss"), ("tv_loss", "TV Loss")]
    ax_colors = ["#e74c3c", "#3498db", "#2ecc71"]

    for (cn, color, data) in valid:
        steps = [d["step"] for d in data]
        for j, (key, label) in enumerate(loss_keys):
            vals = [d[key] for d in data]
            axes[j].plot(steps, vals, label=cn, color=color, linewidth=1.8, alpha=0.85)

    for j, (key, label) in enumerate(loss_keys):
        axes[j].set_title(label, fontsize=12, fontweight="bold")
        axes[j].set_xlabel("训练步数", fontsize=10)
        axes[j].legend(fontsize=9)
        axes[j].grid(True, alpha=0.3)
        axes[j].spines[["top", "right"]].set_visible(False)

    plt.suptitle("训练损失曲线（三种风格）", fontsize=13, fontweight="bold")
    plt.tight_layout()
    out = FIGURES / "loss_curves.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  [√] {out.name}")


if __name__ == "__main__":
    print("生成报告图片...")
    fig_style_gallery()
    fig_architecture()
    fig_results()
    fig_progression_starry()
    fig_loss_curves()
    print(f"\n所有图片已保存至 {FIGURES}")

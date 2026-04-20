# Fast Neural Style Transfer (PyTorch)

本项目是 ECCV 2016 经典论文 [Perceptual Losses for Real-Time Style Transfer and Super-Resolution](https://arxiv.org/abs/1603.08155) 的轻量级 PyTorch 复现版本。

本项目已完整完成端到端的训练与推理流程，针对星月夜、马赛克、糖果三种风格训练了独立模型，并在单图推理上展现出高帧率表现（基于 AMD DirectML 硬件加速环境）。所有相关实验结果和代码剖析均整理在项目报告中。

## 核心特性
- **前馈生成网络**：一次前向传播即可实时生成风格化图像，推理速度极快。
- **多目标感知损失**：联合内容损失、风格损失（Gram 矩阵）和全变分正则化，提取语义特征优化。
- **架构优化**：
  - 全面使用实例归一化（Instance Normalization）替代批量归一化，极大提升单图风格化效果。
  - 使用插值上采样架构减轻由于反卷积造成的棋盘伪影。

## 文件结构
```text
project/
├── dataset/                     # 数据集目录
│   ├── content_images/          # 训练用内容图(如 COCO 数据集)
│   └── style_images/            # 目标风格图
├── checkpoints/                 # 训练好的模型权重存放处 (包含 candy_final.pth, mosaic_final.pth 等)
├── outputs/                     # 推理和训练中间结果的输出目录
├── testimg/                     # 测试用原图 (cat.jpg, tower.png, wenzhou.jpg 等)
├── report/                      # 实验报告目录
│   ├── figures/                 # 报告所用图表 (如 style_gallery.png, loss_curves.png 等)
│   ├── report.tex               # 完整实验报告 LaTeX 源码
│   └── report.pdf               # 编译好的最终实验报告
├── models.py                    # 定义 TransformerNet (生成网络) 和 VGG-16 (损失网络)
├── dataset.py                   # 训练数据加载与数据增强
├── utils.py                     # Gram 矩阵计算、ImageNet 归一化等工具函数
├── train.py                     # 核心训练脚本
├── stylize.py                   # 风格化推理脚本
├── run_experiment.py            # 一键式自动化训练脚本
├── gen_figures.py               # 自动生成实验结果对比矩阵和结构图脚本
└── plot_loss.py                 # 绘制模型训练期感官损失收敛曲线脚本
```

## 环境依赖
* Python 3.10+
* PyTorch 2.x + torchvision (含 `torch-directml` 支持 AMD 加速)
* Pillow
* Matplotlib (绘图依赖)

## 如何运行

### 1. 训练模型
可以使用封装好的脚本直接启动对应风格训练：
```bash
python run_experiment.py
```
或者使用基础脚本手动指定：
```bash
python train.py \
    --style-image ./dataset/style_images/starry_night.jpg \
    --content-dir ./dataset/content_images \
    --epochs 2 \
    --batch-size 4 \
    --content-weight 1e5 \
    --style-weight 1e10 \
    --log-interval 500
```
> **提示**：训练过程中的模型会保存在 `checkpoints/`，中间效果图会保存在 `outputs/`。

### 2. 推理 (图像风格化)
使用训练好的模型对单张图片进行推理，支持设置输出的尺寸：
```bash
# 单张图片推理
python stylize.py \
    --model ./checkpoints/starry_night_final.pth \
    --input ./testimg/cat.jpg \
    --output ./outputs/report/cat_starry.png \
    --content-size 512
```

### 3. 生成报告与图表
```bash
# 1. 组合输出图表
python gen_figures.py
# 2. 生成损失曲线
python plot_loss.py
# 3. 编译 PDF (需安装 xeLaTeX 环境)
cd report 
xelatex report.tex
```

## 实验图示
具体的视觉推理对比矩阵（包含马赛克长宽处理、星月夜梵高笔触以及糖果抽象滤镜）及损失收敛分析参考 `report/report.pdf`。

import codecs
import re

file_path = r'c:\Users\Xcroi\Desktop\nerual_style\project\report\report.tex'
with codecs.open(file_path, 'r', 'utf-8') as f:
    content = f.read()

replacements = [
    (r'\s*\(Image Transform Network, \\$\)', r' ($)'),
    (r'\s*\(Image Transform Network\)', ''),
    (r'\s*\(Perceptual Loss\)', ''),
    (r'\s*\(Fully-Connected Layers\)', ''),
    (r'\s*\(Receptive Field\)', ''),
    (r'\s*\(Shortcut\)', ''),
    (r'\s*\(Checkerboard Artifacts\)', ''),
    (r'\s*\(TV Loss\)', ''),
    (r'\s*\(Fast Neural Style Transfer\)', ''),
    (r'\s*\(Backpropagation\)', ''),
    (r'\s*\(Forward Pass\)', ''),
    (r'\s*\(MSE\)', ''),
    (r'\s*\(Batch\)', ''),
    (r'\s*\(Iteration\)', ''),
    (r'\s*\(Content Loss\)', ''),
    (r'\s*\(Style Loss\)', ''),
    (r'\s*\(Downsampling\)', ''),
    (r'\s*\(Upsampling\)', ''),
    (r'\s*\(Residual Blocks\)', ''),
    (r'\s*\(Training Phase\)', ''),
    (r'\s*\(Stylization Phase / Inference\)', ''),
    (r'\s*\(Lack of Semantic Alignment\)', ''),
    (r'\s*\(Fixed Hyperparameter Trade-off\)', ''),
    (r'\s*\(Single-style Limitation\)', ''),
    (r'\s*\(Bilinear Interpolate\)', ''),
    (r'星月夜 \(Starry Night, 充满流动笔触\)', '星月夜（充满流动笔触）'),
    (r'马赛克 \(Mosaic, 具有结构化的块状特征\)', '马赛克（具有结构化的块状特征）'),
    (r'糖果 \(Candy, 抽象鲜艳的大胆用色\)', '糖果（抽象鲜艳的大胆用色）'),
    (r'\(经过平滑处理\)', '（经过平滑处理）'),
    (r'\(如梵高的笔触、马赛克的几何纹理\)', '（如梵高的笔触、马赛克的几何纹理）'),
    (r'\(通常约定俗成地使用 VGG-16\)', '（通常约定俗成地使用 VGG-16）'),
    (r'\(步长 \=2\$\)', '（步长 =2$）'),
    (r'\(包含跳跃连接或称 Shortcut\)', '（包含跳跃连接）'),
    (r'\(即代码中的生成器 \\$\)', '（即代码中的生成器 $）'),
    (r'\(如 \texttt\{starry\_night\_final\.pth\}\)', '（如 \texttt{starry\_night\_final.pth}）'),
    (r'\(例如猫、温州江景、塔楼等\)', '（例如猫、温州江景、塔楼等）'),
    (r'\(如 \texttt\{relu3\_3\}\)', '（如 \texttt{relu3\_3}）'),
    (r'\(用于之后同生成组图核对\)', '（用于之后同生成组图核对）'),
    (r'\(即推理阶段\)', '（即推理阶段）'),
    (r'猫 \(cat\)', '猫'),
    (r'塔楼 \(tower\)', '塔楼'),
    (r'温州江景 \(wenzhou\)', '温州江景')
]

for old, new in replacements:
    # Use re.sub for ones with regex, but watch out, most above are regular strings if we escape.
    # Actually let's just make them safe literal substitutions where possible, but we used r''
    content = re.sub(old, new, content)

with codecs.open(file_path, 'w', 'utf-8') as f:
    f.write(content)
print('Tex fully cleaned')

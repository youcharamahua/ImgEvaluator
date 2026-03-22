# DINOscore 图像质量评估

## 功能说明

DINOscore 基于 DINO (Self-Distillation with No Labels) 自监督学习模型，用于评估图像的质量和特征丰富程度。该指标通过分析图像在 DINO 特征空间中的特征分布和注意力图来评估图像的视觉质量。

### 核心特性

- **自动模型下载**: 首次运行时自动下载 DINO 模型到 `models/` 目录
- **GPU 加速**: 支持 NVIDIA GPU 加速计算（已验证支持 RTX 3060）
- **批量处理**: 支持批量读取文件夹中的 PNG 图像
- **多维度评估**: 
  - **DINOscore**: 综合质量评分
  - **Feature Norm**: 特征强度
  - **Feature Diversity**: 特征多样性
  - **Attention Entropy**: 注意力熵（仅 ViT 模型）
- **结果输出**: 支持 CSV 格式保存和控制台打印

## 环境要求

### Python 环境
- Python 3.8+
- 使用指定的 Anaconda 环境：`F:\Anaconda3\envs\pytorch\python.exe`

### 依赖库
```
pillow 11.0.0
torch 2.7.1+cu126
torchaudio 2.7.1+cu126
torchvision 0.22.1+cu126
numpy
```

### 安装依赖
```bash
# 激活 conda 环境
conda activate pytorch

# 确保 numpy 已安装
pip install numpy
```

## 使用步骤

### 1. 基本用法

评估文件夹中所有图像的 DINOscore：

```bash
cd F:\ProgrammingWorkplace\ImgEvaluator
F:\Anaconda3\envs\pytorch\python.exe DINOscore/evaluate_dino_score.py --input_dir ./test_images --output_dir ./results
```

### 2. 指定模型

使用不同的 DINO 模型：

```bash
F:\Anaconda3\envs\pytorch\python.exe DINOscore/evaluate_dino_score.py \
  --input_dir ./test_images \
  --model dino_vitb16 \
  --output_dir ./results
```

### 3. 调整图像尺寸

使用不同的输入图像尺寸：

```bash
F:\Anaconda3\envs\pytorch\python.exe DINOscore/evaluate_dino_score.py \
  --input_dir ./test_images \
  --image_size 224 \
  --output_dir ./results
```

## 参数配置

### 命令行参数

| 参数 | 类型 | 必填 | 默认值 | 说明 |
|------|------|------|--------|------|
| `--input_dir` | str | 是 | - | 输入图像文件夹路径 |
| `--output_dir` | str | 是 | - | 输出结果文件夹路径 |
| `--model` | str | 否 | dino_vits16 | DINO 模型名称 |
| `--image_size` | int | 否 | 512 | 输入图像尺寸 |
| `--log_level` | str | 否 | INFO | 日志级别 |

### 可用 DINO 模型

- `dino_vits16`: ViT-Small/16（推荐，速度与精度平衡）
- `dino_vitb16`: ViT-Base/16（更高精度，更慢）
- `dino_resnet50`: ResNet-50（更快，较低精度）

## 输出格式

### CSV 输出示例

```csv
image,dino_score,feature_norm,feature_diversity,attention_entropy
image_001,1.234567,0.987654,0.123456,0.012345
image_002,1.345678,0.876543,0.234567,0.023456
image_003,1.456789,0.765432,0.345678,0.034567
```

### 指标说明

#### DINOscore
- **含义**: 综合图像质量评分
- **计算**: `feature_norm * (1 + feature_diversity) * (1 + attention_entropy * 0.1)`
- **解释**: 分数越高表示图像质量越好，特征越丰富

#### Feature Norm (特征范数)
- **含义**: 特征向量的 L2 范数，表示特征强度
- **范围**: 0 到正无穷
- **解释**: 值越大表示图像包含的视觉信息越丰富

#### Feature Diversity (特征多样性)
- **含义**: 特征向量各维度的方差，表示特征的多样性
- **范围**: 0 到正无穷
- **解释**: 值越大表示特征分布越分散，图像内容越复杂

#### Attention Entropy (注意力熵)
- **含义**: 注意力图的熵值，表示注意力分布的均匀程度
- **范围**: 0 到正无穷
- **解释**: 值越大表示注意力分布越均匀，图像内容越分散；值越小表示注意力越集中
- **注意**: 仅对 ViT 模型有效，ResNet 模型该值为 0

## 示例说明

### 示例 1: 评估生成图像质量

```bash
# 目录结构
test_images/
  generated_001.png
  generated_002.png
  generated_003.png

# 运行评估
F:\Anaconda3\envs\pytorch\python.exe DINOscore/evaluate_dino_score.py \
  --input_dir ./test_images \
  --output_dir ./results
```

### 示例 2: 比较不同模型的质量

```bash
# 使用 ViT-Small 模型
F:\Anaconda3\envs\pytorch\python.exe DINOscore/evaluate_dino_score.py \
  --input_dir ./dataset/images \
  --model dino_vits16 \
  --output_dir ./results/vits16

# 使用 ViT-Base 模型
F:\Anaconda3\envs\pytorch\python.exe DINOscore/evaluate_dino_score.py \
  --input_dir ./dataset/images \
  --model dino_vitb16 \
  --output_dir ./results/vitb16
```

### 示例 3: 批量评估多个数据集

```bash
# 评估不同数据集的图像质量
F:\Anaconda3\envs\pytorch\python.exe DINOscore/evaluate_dino_score.py \
  --input_dir ./datasets/real_images \
  --output_dir ./results/real \
  --log_level DEBUG

F:\Anaconda3\envs\pytorch\python.exe DINOscore/evaluate_dino_score.py \
  --input_dir ./datasets/generated_images \
  --output_dir ./results/generated \
  --log_level DEBUG
```

## 日志文件

运行日志保存在 `logs/` 目录下，文件名格式为 `evaluation_YYYYMMDD_HHMMSS.log`。

日志包含：
- 模型加载信息
- 图像加载进度
- 特征提取状态
- DINOscore 计算结果
- 统计信息（平均值、最小值、最大值）
- GPU 显存使用情况
- 错误和异常信息

## 常见问题

### Q1: DINOscore 分数范围是多少？
**A**: DINOscore 没有固定的上限，通常在 0.5-2.0 之间。分数越高表示图像质量越好。

### Q2: 为什么注意力熵总是 0？
**A**: 注意力熵仅对 ViT 模型有效。如果使用 ResNet 模型，该值将为 0。

### Q3: GPU 显存不足？
**A**: 
- 使用较小的模型（如 dino_vits16）
- 减小图像尺寸（--image_size 224）
- 关闭其他 GPU 占用程序

### Q4: DINOscore 与图像质量的关系？
**A**: DINOscore 综合考虑特征强度、多样性和注意力分布。一般来说：
- 高质量图像：DINOscore 较高，特征丰富
- 模糊图像：DINOscore 较低，特征弱
- 简单图像：特征多样性低
- 复杂图像：特征多样性高

## 文件结构

```
DINOscore/
├── evaluate_dino_score.py    # 主评估脚本
└── README.md                 # 本文档
```

## 应用场景

1. **图像生成质量评估**: 评估 GAN、Diffusion 等生成模型的质量
2. **图像选择**: 从大量图像中筛选高质量图像
3. **数据清洗**: 识别低质量或异常图像
4. **模型比较**: 比较不同生成模型的输出质量

## 引用

如果使用了本工具，请引用 DINO 论文：

```
@article{caron2021emerging,
  title={Emerging properties in self-supervised vision transformers},
  author={Caron, Mathilde and Touvron, Hugo and Misra, Ishan and J{\'e}gou, Herv{\'e} and Mairal, Julien and Bojanowski, Piotr and Joulin, Armand},
  journal={ICCV},
  year={2021}
}
```

## 技术细节

### 特征提取
DINO 模型通过自监督学习训练，能够提取高质量的视觉特征。我们使用模型的最后一层输出作为图像特征表示。

### 注意力分析
对于 ViT 模型，我们可以获取自注意力层的注意力权重，分析模型关注图像的哪些区域。注意力熵反映了注意力分布的均匀程度。

### 综合评分
DINOscore 综合考虑多个因素：
- 特征强度：表示图像包含的视觉信息量
- 特征多样性：表示特征的丰富程度
- 注意力分布：表示图像内容的分布情况

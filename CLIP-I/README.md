# CLIP-I 图像相似度评估

## 功能说明

CLIP-I (CLIP Image Similarity) 用于计算两张图像之间的相似度，基于 CLIP(Contrastive Language-Image Pre-training) 模型的图像编码器。该指标通过比较图像在 CLIP 特征空间中的余弦相似度来评估图像的相似性。

### 核心特性

- **自动模型下载**: 首次运行时自动下载 CLIP 模型到 `models/` 目录
- **GPU 加速**: 支持 NVIDIA GPU 加速计算（已验证支持 RTX 3060）
- **批量处理**: 支持批量读取文件夹中的 PNG 图像
- **灵活评估模式**: 
  - 两两相似度评估：计算文件夹中所有图像对的相似度
  - 参考图像评估：计算所有图像与指定参考图像的相似度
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
openai-clip  # 需要额外安装
```

### 安装依赖
```bash
# 激活 conda 环境
conda activate pytorch

# 安装 openai-clip
pip install openai-clip
```

## 使用步骤

### 1. 基本用法 - 两两相似度评估

评估文件夹中所有图像的两两相似度：

```bash
cd F:\ProgrammingWorkplace\ImgEvaluator
F:\Anaconda3\envs\pytorch\python.exe CLIP-I/evaluate_clip_i.py --input_dir ./test_images --output_dir ./results
```

### 2. 使用参考图像

计算所有图像与参考图像的相似度：

```bash
F:\Anaconda3\envs\pytorch\python.exe CLIP-I/evaluate_clip_i.py \
  --input_dir ./test_images \
  --reference ./reference.png \
  --output_dir ./results
```

### 3. 指定模型

使用不同的 CLIP 模型：

```bash
F:\Anaconda3\envs\pytorch\python.exe CLIP-I/evaluate_clip_i.py \
  --input_dir ./test_images \
  --model ViT-B/16 \
  --output_dir ./results
```

## 参数配置

### 命令行参数

| 参数 | 类型 | 必填 | 默认值 | 说明 |
|------|------|------|--------|------|
| `--input_dir` | str | 是 | - | 输入图像文件夹路径 |
| `--output_dir` | str | 是 | - | 输出结果文件夹路径 |
| `--reference` | str | 否 | None | 参考图像路径 |
| `--model` | str | 否 | ViT-B/32 | CLIP 模型名称 |
| `--image_size` | int | 否 | 512 | 输入图像尺寸 |
| `--log_level` | str | 否 | INFO | 日志级别 |

### 可用 CLIP 模型

- `ViT-B/32`: Vision Transformer Base/32（推荐，速度与精度平衡）
- `ViT-B/16`: Vision Transformer Base/16（更高精度，更慢）
- `RN50`: ResNet-50（更快，较低精度）
- `RN101`: ResNet-101
- `ViT-L/14`: Vision Transformer Large/14（最高精度）

## 输出格式

### CSV 输出示例

#### 两两评估模式
```csv
image1,image2,similarity
image_001,image_002,0.876543
image_001,image_003,0.654321
image_002,image_003,0.765432
```

#### 参考图像模式
```csv
image,similarity
image_001,0.876543
image_002,0.654321
image_003,0.765432
```

### 相似度分数说明

- **范围**: 0 到 1 之间
- **含义**: 
  - 1.0: 完全相同
  - 0.8-1.0: 非常相似
  - 0.6-0.8: 较为相似
  - 0.4-0.6: 中等相似
  - 0.2-0.4: 较低相似
  - 0.0-0.2: 非常不同

## 示例说明

### 示例 1: 评估生成图像与原始图像的相似度

```bash
# 目录结构
test_images/
  original.png    # 原始图像
  generated_001.png
  generated_002.png
  generated_003.png

# 运行评估
F:\Anaconda3\envs\pytorch\python.exe CLIP-I/evaluate_clip_i.py \
  --input_dir ./test_images \
  --reference ./test_images/original.png \
  --output_dir ./results
```

### 示例 2: 批量评估图像集

```bash
# 评估整个图像集的两两相似度
F:\Anaconda3\envs\pytorch\python.exe CLIP-I/evaluate_clip_i.py \
  --input_dir ./dataset/images \
  --output_dir ./results \
  --model ViT-B/16 \
  --log_level DEBUG
```

## 日志文件

运行日志保存在 `logs/` 目录下，文件名格式为 `evaluation_YYYYMMDD_HHMMSS.log`。

日志包含：
- 模型加载信息
- 图像加载进度
- 特征提取状态
- 相似度计算结果
- GPU 显存使用情况
- 错误和异常信息

## 常见问题

### Q1: 首次运行下载模型失败？
**A**: 检查网络连接，或手动下载模型后放入 `models/` 目录。

### Q2: GPU 显存不足？
**A**: 
- 使用较小的模型（如 RN50）
- 减少批量大小
- 关闭其他 GPU 占用程序

### Q3: 图像格式不支持？
**A**: 支持 PNG、JPG、JPEG、BMP、WEBP 格式，确保图像为 RGB 模式。

## 文件结构

```
CLIP-I/
├── evaluate_clip_i.py    # 主评估脚本
└── README.md             # 本文档
```

## 引用

如果使用了本工具，请引用 CLIP 论文：

```
@article{radford2021learning,
  title={Learning transferable visual models from natural language supervision},
  author={Radford, Alec and Kim, Jong Wook and Hallacy, Chris and Ramesh, Aditya and Goh, Gabriel and Agarwal, Sandhini and Sastry, Girish and Askell, Amanda and Mishkin, Pamela and Clark, Jack and others},
  journal={ICML},
  year={2021}
}
```

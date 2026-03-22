# CLIP-T 图文相似度评估

## 功能说明

CLIP-T (CLIP Text-Image Similarity) 用于计算图像与文本描述之间的相似度，基于 CLIP(Contrastive Language-Image Pre-training) 模型的双编码器架构。该指标通过比较图像特征和文本特征在共享特征空间中的余弦相似度来评估图文匹配程度。

### 核心特性

- **自动模型下载**: 首次运行时自动下载 CLIP 模型到 `models/` 目录
- **GPU 加速**: 支持 NVIDIA GPU 加速计算（已验证支持 RTX 3060）
- **批量处理**: 支持批量读取文件夹中的 PNG 图像
- **灵活文本输入**: 
  - 单个文本：评估所有图像与同一文本的相似度
  - 多个文本：从文件读取多个文本，评估最佳匹配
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

### 1. 基本用法 - 单个文本描述

评估所有图像与单个文本描述的相似度：

```bash
cd F:\ProgrammingWorkplace\ImgEvaluator
F:\Anaconda3\envs\pytorch\python.exe CLIP-T/evaluate_clip_t.py --input_dir ./test_images --text "a beautiful landscape" --output_dir ./results
```

### 2. 使用文本文件

从文件读取多个文本描述，评估每张图像的最佳匹配文本：

```bash
F:\Anaconda3\envs\pytorch\python.exe CLIP-T/evaluate_clip_t.py \
  --input_dir ./test_images \
  --text_file ./descriptions.txt \
  --output_dir ./results
```

### 3. 指定模型

使用不同的 CLIP 模型：

```bash
F:\Anaconda3\envs\pytorch\python.exe CLIP-T/evaluate_clip_t.py \
  --input_dir ./test_images \
  --text "a cat sitting on a chair" \
  --model ViT-B/16 \
  --output_dir ./results
```

## 参数配置

### 命令行参数

| 参数 | 类型 | 必填 | 默认值 | 说明 |
|------|------|------|--------|------|
| `--input_dir` | str | 是 | - | 输入图像文件夹路径 |
| `--output_dir` | str | 是 | - | 输出结果文件夹路径 |
| `--text` | str | 二选一 | - | 单个文本描述 |
| `--text_file` | str | 二选一 | - | 文本文件路径（每行一个文本） |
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

#### 单个文本模式
```csv
image,text,similarity
image_001,a beautiful landscape,0.876543
image_002,a beautiful landscape,0.654321
image_003,a beautiful landscape,0.765432
```

#### 多个文本模式
```csv
image,best_match_text,best_similarity,text_1_sim,text_2_sim,text_3_sim
image_001,a sunset over mountains,0.876543,0.765432,0.876543,0.654321
image_002,a river in the forest,0.765432,0.654321,0.765432,0.543210
```

### 相似度分数说明

- **范围**: 0 到 1 之间
- **含义**: 
  - 1.0: 完美匹配
  - 0.8-1.0: 非常匹配
  - 0.6-0.8: 较为匹配
  - 0.4-0.6: 中等匹配
  - 0.2-0.4: 较低匹配
  - 0.0-0.2: 非常不匹配

## 示例说明

### 示例 1: 评估生成图像与文本提示的匹配度

```bash
# 目录结构
test_images/
  generated_001.png
  generated_002.png
  generated_003.png

# 文本描述
"A cat sitting on a windowsill looking outside"

# 运行评估
F:\Anaconda3\envs\pytorch\python.exe CLIP-T/evaluate_clip_t.py \
  --input_dir ./test_images \
  --text "A cat sitting on a windowsill looking outside" \
  --output_dir ./results
```

### 示例 2: 多文本描述最佳匹配

```bash
# descriptions.txt 内容：
a beautiful sunset over the ocean
a cat playing with yarn
a modern city skyline at night
a forest path in autumn

# 运行评估
F:\Anaconda3\envs\pytorch\python.exe CLIP-T/evaluate_clip_t.py \
  --input_dir ./generated_images \
  --text_file ./descriptions.txt \
  --output_dir ./results
```

### 示例 3: 批量评估不同提示词的效果

```bash
# 评估同一组图像与多个文本的匹配度
F:\Anaconda3\envs\pytorch\python.exe CLIP-T/evaluate_clip_t.py \
  --input_dir ./dataset/images \
  --text_file ./prompts.txt \
  --output_dir ./results \
  --model ViT-B/16 \
  --log_level DEBUG
```

## 文本文件格式

文本文件应为 UTF-8 编码，每行一个文本描述：

```
a beautiful landscape with mountains and a lake
a cat sitting on a couch
a modern kitchen with stainless steel appliances
an abstract painting with bold colors
```

## 日志文件

运行日志保存在 `logs/` 目录下，文件名格式为 `evaluation_YYYYMMDD_HHMMSS.log`。

日志包含：
- 模型加载信息
- 图像加载进度
- 文本读取状态
- 特征提取过程
- 相似度计算结果
- GPU 显存使用情况
- 错误和异常信息

## 常见问题

### Q1: 文本长度有限制吗？
**A**: CLIP 模型支持最多 77 个 token 的文本，超出部分会被截断。建议文本描述简洁明了。

### Q2: 支持中文文本吗？
**A**: CLIP 模型主要支持英文，中文效果可能不佳。建议使用英文文本描述。

### Q3: GPU 显存不足？
**A**: 
- 使用较小的模型（如 RN50）
- 减少图像数量
- 关闭其他 GPU 占用程序

### Q4: 相似度分数都很低怎么办？
**A**: 
- 检查文本描述是否准确
- 尝试使用更具体的描述
- 确认图像内容是否与文本相关

## 文件结构

```
CLIP-T/
├── evaluate_clip_t.py    # 主评估脚本
└── README.md             # 本文档
```

## 应用场景

1. **文本到图像生成评估**: 评估生成图像与文本提示的匹配程度
2. **图像检索**: 根据文本描述检索最匹配的图像
3. **图像标注验证**: 验证图像标签或描述的准确性
4. **多模态质量评估**: 评估图文对的整体质量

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

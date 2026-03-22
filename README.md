# 图像评估工具 (ImgEvaluator)

一个用于计算 CLIP-I、CLIP-T 和 DINOscore 指标的 Python 程序，专门处理 512×512 像素的方形 PNG 格式图像。

## 项目简介

本项目提供了三个独立的图像评估指标，基于先进的深度学习模型：

- **CLIP-I**: 图像 - 图像相似度评估
- **CLIP-T**: 图像 - 文本相似度评估  
- **DINOscore**: 图像质量评估（基于自监督学习）

## 项目结构

```
ImgEvaluator/
├── CLIP-I/                     # CLIP-I 图像相似度评估
│   ├── evaluate_clip_i.py      # CLIP-I 评估脚本
│   └── README.md               # CLIP-I 使用说明
├── CLIP-T/                     # CLIP-T 图文相似度评估
│   ├── evaluate_clip_t.py      # CLIP-T 评估脚本
│   └── README.md               # CLIP-T 使用说明
├── DINOscore/                  # DINOscore 图像质量评估
│   ├── evaluate_dino_score.py  # DINOscore 评估脚本
│   └── README.md               # DINOscore 使用说明
├── utils/                      # 共享工具模块
│   ├── __init__.py
│   ├── model_manager.py        # 模型管理（自动下载、加载）
│   ├── image_utils.py          # 图像处理、日志、结果保存
│   └── README.md
├── models/                     # 模型文件存储目录（自动创建）
├── logs/                       # 日志文件存储目录（自动创建）
└── README.md                   # 本文件
```

## 环境要求

### 系统要求
- **操作系统**: Windows 10/11
- **GPU**: NVIDIA GPU（推荐 RTX 3060 或更高）
- **CUDA**: 12.6

### Python 环境
- **Python**: 3.8+
- **Conda 环境**: `F:\Anaconda3\envs\pytorch\python.exe`

### 依赖库
```
pillow 11.0.0
torch 2.7.1+cu126
torchaudio 2.7.1+cu126
torchvision 0.22.1+cu126
numpy
openai-clip  # 需要额外安装
```

## 快速开始

### 1. 安装依赖

```bash
# 激活 conda 环境
conda activate pytorch

# 安装 openai-clip（CLIP-I 和 CLIP-T 需要）
pip install openai-clip

# 确保 numpy 已安装
pip install numpy
```

### 2. 准备图像

将待评估的图像（512×512 PNG 格式）放入一个文件夹，例如：
```
test_images/
  image_001.png
  image_002.png
  image_003.png
```

### 3. 运行评估

#### CLIP-I（图像相似度）
```bash
F:\Anaconda3\envs\pytorch\python.exe CLIP-I/evaluate_clip_i.py \
  --input_dir ./test_images \
  --output_dir ./results
```

#### CLIP-T（图文相似度）
```bash
F:\Anaconda3\envs\pytorch\python.exe CLIP-T/evaluate_clip_t.py \
  --input_dir ./test_images \
  --text "a beautiful landscape" \
  --output_dir ./results
```

#### DINOscore（图像质量）
```bash
F:\Anaconda3\envs\pytorch\python.exe DINOscore/evaluate_dino_score.py \
  --input_dir ./test_images \
  --output_dir ./results
```

## 各指标详细说明

### CLIP-I (CLIP Image Similarity)

**用途**: 计算两张图像之间的相似度

**输入**: 
- 图像文件夹
- （可选）参考图像

**输出**: 
- 图像对的相似度分数（0-1）

**使用场景**:
- 比较生成图像与原始图像的相似度
- 评估图像之间的视觉相似性
- 图像检索和匹配

**详细文档**: [CLIP-I/README.md](CLIP-I/README.md)

### CLIP-T (CLIP Text-Image Similarity)

**用途**: 计算图像与文本描述之间的相似度

**输入**:
- 图像文件夹
- 文本描述（单个或文件）

**输出**:
- 图像与文本的匹配分数（0-1）

**使用场景**:
- 评估文本到图像生成质量
- 验证图像标注准确性
- 图文检索

**详细文档**: [CLIP-T/README.md](CLIP-T/README.md)

### DINOscore

**用途**: 评估图像质量和特征丰富程度

**输入**:
- 图像文件夹

**输出**:
- DINOscore（综合评分）
- Feature Norm（特征强度）
- Feature Diversity（特征多样性）
- Attention Entropy（注意力熵）

**使用场景**:
- 图像生成质量评估
- 图像筛选和清洗
- 模型输出质量比较

**详细文档**: [DINOscore/README.md](DINOscore/README.md)

## 完整使用示例

### 示例 1: 评估文本到图像生成质量

```bash
# 1. 准备生成图像
test_images/
  generated_001.png
  generated_002.png
  generated_003.png

# 2. 计算与文本提示的匹配度（CLIP-T）
F:\Anaconda3\envs\pytorch\python.exe CLIP-T/evaluate_clip_t.py \
  --input_dir ./test_images \
  --text "A cat sitting on a windowsill looking outside" \
  --output_dir ./results/clip_t

# 3. 计算图像质量分数（DINOscore）
F:\Anaconda3\envs\pytorch\python.exe DINOscore/evaluate_dino_score.py \
  --input_dir ./test_images \
  --output_dir ./results/dino
```

### 示例 2: 比较不同模型的生成结果

```bash
# 评估模型 A 的结果
F:\Anaconda3\envs\pytorch\python.exe CLIP-I/evaluate_clip_i.py \
  --input_dir ./model_a_results \
  --reference ./original_image.png \
  --output_dir ./comparison/model_a

# 评估模型 B 的结果
F:\Anaconda3\envs\pytorch\python.exe CLIP-I/evaluate_clip_i.py \
  --input_dir ./model_b_results \
  --reference ./original_image.png \
  --output_dir ./comparison/model_b
```

### 示例 3: 批量评估多个文本提示

```bash
# 创建文本文件 prompts.txt
# 内容：
# a beautiful sunset over mountains
# a peaceful lake at dawn
# a forest path in autumn

# 评估所有图像与多个文本的匹配
F:\Anaconda3\envs\pytorch\python.exe CLIP-T/evaluate_clip_t.py \
  --input_dir ./generated_images \
  --text_file ./prompts.txt \
  --output_dir ./results/multi_text
```

## 输出格式

所有评估结果都保存为 CSV 格式，包含：

- **图像名称**: 识别图像
- **指标分数**: 各项评估指标
- **统计信息**: 平均值、最小值、最大值（在日志中）

### CSV 示例

```csv
image,similarity
image_001,0.876543
image_002,0.654321
image_003,0.765432
```

## 日志系统

运行日志自动保存在 `logs/` 目录下，文件名格式：`evaluation_YYYYMMDD_HHMMSS.log`

日志包含：
- ✅ 模型加载信息
- ✅ 图像加载进度
- ✅ 评估过程状态
- ✅ GPU 显存使用情况
- ✅ 错误和异常信息

## 模型管理

### 自动下载
首次运行时，程序会自动下载所需模型到 `models/` 目录：
- CLIP 模型（ViT-B/32, ViT-B/16, 等）
- DINO 模型（dino_vits16, dino_vitb16, 等）

### 模型缓存
下载的模型会自动缓存，后续运行无需重复下载。

### 手动下载（可选）
如果自动下载失败，可以手动下载模型并放入 `models/` 目录。

## 错误处理

程序包含完善的错误处理机制：

- ❌ **文件读取错误**: 检测无效文件路径和格式
- ❌ **模型加载失败**: 提示缺失的依赖和网络问题
- ❌ **GPU 内存不足**: 自动检测并提供解决方案
- ❌ **图像格式错误**: 验证图像尺寸和格式

## GPU 优化

程序已针对 NVIDIA RTX 3060 优化：

- ✅ 自动检测并使用 GPU
- ✅ 支持 CUDA 12.6
- ✅ 显存管理和自动清理
- ✅ 批量处理优化

## 常见问题

### Q1: 首次运行下载模型失败？
**A**: 检查网络连接，或手动下载模型后放入 `models/` 目录。

### Q2: 提示找不到 openai-clip？
**A**: 运行 `pip install openai-clip` 安装。

### Q3: GPU 显存不足？
**A**: 
- 使用较小的模型（如 ViT-B/32 或 dino_vits16）
- 减小图像尺寸
- 关闭其他 GPU 占用程序

### Q4: 图像尺寸不是 512×512？
**A**: 程序会自动调整图像尺寸，但建议使用原生 512×512 图像以获得最佳效果。

### Q5: 支持哪些图像格式？
**A**: PNG、JPG、JPEG、BMP、WEBP。推荐使用 PNG 格式。

## 性能参考

在 RTX 3060 (12GB) 上的测试：

| 模型 | 图像尺寸 | 单张图像耗时 | 100 张图像耗时 |
|------|---------|-------------|--------------|
| CLIP ViT-B/32 | 512×512 | ~0.1s | ~10s |
| CLIP ViT-B/16 | 512×512 | ~0.2s | ~20s |
| DINO ViT-S/16 | 512×512 | ~0.15s | ~15s |

## 技术栈

- **深度学习框架**: PyTorch 2.7.1
- **图像处理**: Pillow 11.0.0
- **CLIP 模型**: OpenAI CLIP
- **DINO 模型**: Facebook DINO
- **日志系统**: Python logging

## 许可证

本项目仅供学习和研究使用。

## 引用

如果使用了本工具，请引用相关论文：

### CLIP
```
@article{radford2021learning,
  title={Learning transferable visual models from natural language supervision},
  author={Radford, Alec and Kim, Jong Wook and Hallacy, Chris and Ramesh, Aditya and Goh, Gabriel and Agarwal, Sandhini and Sastry, Girish and Askell, Amanda and Mishkin, Pamela and Clark, Jack and others},
  journal={ICML},
  year={2021}
}
```

### DINO
```
@article{caron2021emerging,
  title={Emerging properties in self-supervised vision transformers},
  author={Caron, Mathilde and Touvron, Hugo and Misra, Ishan and J{\'e}gou, Herv{\'e} and Mairal, Julien and Bojanowski, Piotr and Joulin, Armand},
  journal={ICCV},
  year={2021}
}
```

## 更新日志

- **v1.0.0** (2026-03-08)
  - 初始版本
  - 实现 CLIP-I、CLIP-T、DINOscore 三个指标
  - 支持自动模型下载
  - 完善的日志和错误处理
  - GPU 优化支持

## 联系方式

如有问题或建议，请查阅各模块的详细文档：
- [CLIP-I 使用文档](CLIP-I/README.md)
- [CLIP-T 使用文档](CLIP-T/README.md)
- [DINOscore 使用文档](DINOscore/README.md)

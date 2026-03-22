# 快速开始指南

## 5 分钟快速上手

### 1. 环境准备

```bash
# 1. 激活 conda 环境
conda activate pytorch

# 2. 进入项目目录
cd F:\ProgrammingWorkplace\ImgEvaluator

# 3. 安装 CLIP 依赖（如果还未安装）
pip install openai-clip
```

### 2. 准备图像

创建一个测试图像文件夹（或使用现有文件夹）：

```
test_images/
  image_001.png
  image_002.png
  image_003.png
```

**注意**: 图像应为 512×512 像素的 PNG 格式（程序会自动调整非标准尺寸的图像）。

### 3. 运行评估

#### 方法 1: 运行所有评估（推荐）

```bash
F:\Anaconda3\envs\pytorch\python.exe run_all_evals.py \
  --input_dir ./test_images \
  --output_dir ./results \
  --text "a beautiful landscape"
```

#### 方法 2: 单独运行每个评估

**CLIP-I（图像相似度）**:
```bash
F:\Anaconda3\envs\pytorch\python.exe CLIP-I/evaluate_clip_i.py \
  --input_dir ./test_images \
  --output_dir ./results/clip_i
```

**CLIP-T（图文相似度）**:
```bash
F:\Anaconda3\envs\pytorch\python.exe CLIP-T/evaluate_clip_t.py \
  --input_dir ./test_images \
  --text "a beautiful landscape" \
  --output_dir ./results/clip_t
```

**DINOscore（图像质量）**:
```bash
F:\Anaconda3\envs\pytorch\python.exe DINOscore/evaluate_dino_score.py \
  --input_dir ./test_images \
  --output_dir ./results/dino
```

### 4. 查看结果

评估完成后，结果保存在输出目录：

```
results/
├── clip_i/
│   └── clip_i_results.csv      # CLIP-I 结果
├── clip_t/
│   └── clip_t_results.csv      # CLIP-T 结果
└── dino/
    └── dino_score_results.csv  # DINOscore 结果
```

日志文件保存在 `logs/` 目录。

## 常用命令

### 使用参考图像进行 CLIP-I 评估

```bash
F:\Anaconda3\envs\pytorch\python.exe CLIP-I/evaluate_clip_i.py \
  --input_dir ./generated_images \
  --reference ./original.png \
  --output_dir ./results
```

### 使用文本文件进行 CLIP-T 评估

```bash
F:\Anaconda3\envs\pytorch\python.exe CLIP-T/evaluate_clip_t.py \
  --input_dir ./images \
  --text_file ./example_texts.txt \
  --output_dir ./results
```

### 使用不同的模型

```bash
# CLIP 使用更大的模型
F:\Anaconda3\envs\pytorch\python.exe CLIP-T/evaluate_clip_t.py \
  --input_dir ./images \
  --text "a cat" \
  --model ViT-B/16 \
  --output_dir ./results

# DINO 使用不同的模型
F:\Anaconda3\envs\pytorch\python.exe DINOscore/evaluate_dino_score.py \
  --input_dir ./images \
  --model dino_vitb16 \
  --output_dir ./results
```

### 调试模式（详细日志）

```bash
F:\Anaconda3\envs\pytorch\python.exe run_all_evals.py \
  --input_dir ./images \
  --output_dir ./results \
  --text "a landscape" \
  --log_level DEBUG
```

## 结果解读

### CLIP-I 结果
- **similarity**: 0-1 之间，越接近 1 表示图像越相似
- 0.8-1.0: 非常相似
- 0.6-0.8: 较为相似
- 0.4-0.6: 中等相似

### CLIP-T 结果
- **similarity**: 0-1 之间，越接近 1 表示图文匹配度越高
- 0.8-1.0: 完美匹配
- 0.6-0.8: 良好匹配
- 0.4-0.6: 一般匹配

### DINOscore 结果
- **dino_score**: 综合质量评分，越高越好
- **feature_norm**: 特征强度
- **feature_diversity**: 特征多样性
- **attention_entropy**: 注意力熵（仅 ViT 模型）

## 常见问题

### Q: 首次运行很慢？
A: 首次运行会下载模型文件（约 500MB），请耐心等待。后续运行会使用缓存的模型。

### Q: 提示找不到模块？
A: 确保使用正确的 Python 解释器：`F:\Anaconda3\envs\pytorch\python.exe`

### Q: GPU 显存不足？
A: 使用较小的模型（ViT-B/32 或 dino_vits16），或减小图像尺寸。

### Q: 如何批量处理大量图像？
A: 程序天然支持批量处理，只需将所有图像放入同一文件夹即可。

## 下一步

- 查看 [README.md](README.md) 了解更多功能
- 查看各模块的详细文档：
  - [CLIP-I 文档](CLIP-I/README.md)
  - [CLIP-T 文档](CLIP-T/README.md)
  - [DINOscore 文档](DINOscore/README.md)

## 获取帮助

如遇问题，请检查：
1. `logs/` 目录下的日志文件
2. 控制台输出的错误信息
3. 各模块文档的"常见问题"部分

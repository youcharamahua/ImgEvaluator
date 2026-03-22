# 使用示例

本文档提供详细的使用示例，帮助您快速上手 ImgEvaluator。

## 示例 1: 评估文本到图像生成质量

### 场景
您使用 Stable Diffusion 生成了一组图像，想评估这些图像与文本提示的匹配程度。

### 目录结构
```
project/
├── generated_images/
│   ├── sd_output_001.png
│   ├── sd_output_002.png
│   └── sd_output_003.png
└── ImgEvaluator/
```

### 步骤

#### 1. 评估图文匹配度（CLIP-T）

```bash
cd F:\ProgrammingWorkplace\ImgEvaluator

F:\Anaconda3\envs\pytorch\python.exe CLIP-T/evaluate_clip_t.py ^
  --input_dir ../generated_images ^
  --text "A cyberpunk cat with neon eyes sitting on a futuristic city rooftop" ^
  --output_dir ./results/clip_t ^
  --model ViT-B/32
```

#### 2. 评估图像质量（DINOscore）

```bash
F:\Anaconda3\envs\pytorch\python.exe DINOscore/evaluate_dino_score.py ^
  --input_dir ../generated_images ^
  --output_dir ./results/dino ^
  --model dino_vits16
```

#### 3. 查看结果

**CLIP-T 结果** (`results/clip_t/clip_t_results.csv`):
```csv
image,text,similarity
sd_output_001,A cyberpunk cat with neon eyes...,0.823456
sd_output_002,A cyberpunk cat with neon eyes...,0.765432
sd_output_003,A cyberpunk cat with neon eyes...,0.891234
```

**DINOscore 结果** (`results/dino/dino_score_results.csv`):
```csv
image,dino_score,feature_norm,feature_diversity,attention_entropy
sd_output_001,1.234567,0.987654,0.123456,0.012345
sd_output_002,1.123456,0.876543,0.234567,0.023456
sd_output_003,1.345678,0.765432,0.345678,0.034567
```

#### 4. 解读结果

- **sd_output_003** 有最高的 CLIP-T 相似度 (0.89)，说明与文本提示最匹配
- **sd_output_003** 也有最高的 DINOscore (1.35)，说明图像质量最好
- **结论**: sd_output_003 是最佳结果

---

## 示例 2: 比较不同模型的生成结果

### 场景
您想比较 Midjourney、DALL-E 3 和 Stable Diffusion 生成同一提示词的效果。

### 目录结构
```
comparison/
├── midjourney/
│   ├── mj_001.png
│   └── mj_002.png
├── dalle3/
│   ├── dalle_001.png
│   └── dalle_002.png
├── stable_diffusion/
│   ├── sd_001.png
│   └── sd_002.png
└── reference.png  # 参考图像
```

### 步骤

#### 1. 与参考图像比较（CLIP-I）

```bash
# Midjourney
F:\Anaconda3\envs\pytorch\python.exe CLIP-I/evaluate_clip_i.py ^
  --input_dir ./comparison/midjourney ^
  --reference ./comparison/reference.png ^
  --output_dir ./results/mj_comparison

# DALL-E 3
F:\Anaconda3\envs\pytorch\python.exe CLIP-I/evaluate_clip_i.py ^
  --input_dir ./comparison/dalle3 ^
  --reference ./comparison/reference.png ^
  --output_dir ./results/dalle_comparison

# Stable Diffusion
F:\Anaconda3\envs\pytorch\python.exe CLIP-I/evaluate_clip_i.py ^
  --input_dir ./comparison/stable_diffusion ^
  --reference ./comparison/reference.png ^
  --output_dir ./results/sd_comparison
```

#### 2. 查看相似度

```
Midjourney 结果:
  mj_001.png: 0.856
  mj_002.png: 0.823

DALL-E 3 结果:
  dalle_001.png: 0.789
  dalle_002.png: 0.812

Stable Diffusion 结果:
  sd_001.png: 0.834
  sd_002.png: 0.845
```

#### 3. 结论
- Midjourney 生成的图像与参考图像最相似（平均 0.840）
- Stable Diffusion 次之（平均 0.840）
- DALL-E 3 相对较低（平均 0.801）

---

## 示例 3: 批量评估多个文本提示

### 场景
您想评估一组图像与多个文本提示的匹配度，找出最佳描述。

### 准备文本文件

创建 `prompts.txt`:
```
a beautiful sunset over mountains
a peaceful lake at dawn
a forest path in autumn
a modern city skyline at night
a cozy cabin in the woods
```

### 运行评估

```bash
F:\Anaconda3\envs\pytorch\python.exe CLIP-T/evaluate_clip_t.py ^
  --input_dir ./landscape_images ^
  --text_file ./prompts.txt ^
  --output_dir ./results/multi_prompt ^
  --model ViT-B/16
```

### 结果解读

输出 CSV 会显示每张图像与每个文本的相似度，以及最佳匹配：

```csv
image,best_match_text,best_similarity,text_1_sim,text_2_sim,text_3_sim,text_4_sim,text_5_sim
landscape_001,a beautiful sunset over mountains,0.876,0.876,0.654,0.543,0.432,0.567
landscape_002,a peaceful lake at dawn,0.823,0.654,0.823,0.567,0.456,0.543
```

---

## 示例 4: 使用统一入口运行所有评估

### 场景
您想一次性运行所有三个指标评估。

### 命令

```bash
F:\Anaconda3\envs\pytorch\python.exe run_all_evals.py ^
  --input_dir ./my_images ^
  --output_dir ./comprehensive_results ^
  --text "A serene mountain landscape with a crystal clear lake" ^
  --clip_model ViT-B/32 ^
  --dino_model dino_vits16 ^
  --log_level INFO
```

### 输出结构

```
comprehensive_results/
├── clip_i/
│   └── clip_i_results.csv      # 图像相似度
├── clip_t/
│   └── clip_t_results.csv      # 图文相似度
└── dino/
    └── dino_score_results.csv  # 图像质量
```

---

## 示例 5: 图像数据集质量筛选

### 场景
您有一个大型图像数据集，想筛选出高质量的图像用于训练。

### 步骤

#### 1. 评估所有图像

```bash
F:\Anaconda3\envs\pytorch\python.exe DINOscore/evaluate_dino_score.py ^
  --input_dir ./large_dataset ^
  --output_dir ./dataset_evaluation ^
  --model dino_vits16 ^
  --log_level WARNING
```

#### 2. 使用 Python 筛选结果

```python
import csv

# 读取结果
scores = []
with open('./dataset_evaluation/dino/dino_score_results.csv', 'r') as f:
    reader = csv.DictReader(f)
    for row in reader:
        scores.append({
            'image': row['image'],
            'dino_score': float(row['dino_score'])
        })

# 排序
scores.sort(key=lambda x: x['dino_score'], reverse=True)

# 选择前 100 个高质量图像
top_100 = scores[:100]

# 选择后 100 个低质量图像（用于检查）
bottom_100 = scores[-100:]

print("高质量图像:")
for item in top_100[:10]:
    print(f"  {item['image']}: {item['dino_score']:.4f}")

print("\n低质量图像:")
for item in bottom_100[:10]:
    print(f"  {item['image']}: {item['dino_score']:.4f}")
```

---

## 示例 6: 调试模式运行

### 场景
遇到问题或想了解详细运行信息。

### 命令

```bash
F:\Anaconda3\envs\pytorch\python.exe run_all_evals.py ^
  --input_dir ./test_images ^
  --output_dir ./debug_results ^
  --text "test prompt" ^
  --log_level DEBUG
```

### 输出

DEBUG 模式会显示：
- 模型下载进度
- 每张图像的加载信息
- 特征提取详情
- GPU 显存使用情况
- 详细的计算过程

日志文件保存在 `logs/evaluation_YYYYMMDD_HHMMSS.log`

---

## 示例 7: 使用不同模型对比

### 场景
比较不同模型对评估结果的影响。

### 步骤

#### 1. 使用 ViT-B/32 评估

```bash
F:\Anaconda3\envs\pytorch\python.exe CLIP-T/evaluate_clip_t.py ^
  --input_dir ./images ^
  --text "a cat" ^
  --model ViT-B/32 ^
  --output_dir ./results/vitb32
```

#### 2. 使用 ViT-B/16 评估

```bash
F:\Anaconda3\envs\pytorch\python.exe CLIP-T/evaluate_clip_t.py ^
  --input_dir ./images ^
  --text "a cat" ^
  --model ViT-B/16 ^
  --output_dir ./results/vitb16
```

#### 3. 比较结果

通常：
- **ViT-B/16**: 更高精度，更慢速度
- **ViT-B/32**: 平衡速度和精度（推荐）
- **RN50**: 最快速度，较低精度

---

## 性能优化技巧

### 1. 选择合适的模型

```bash
# 快速评估（测试用）
--model RN50  # CLIP
--model dino_resnet50  # DINO

# 平衡模式（推荐）
--model ViT-B/32  # CLIP
--model dino_vits16  # DINO

# 高精度模式（最终评估）
--model ViT-B/16  # CLIP
--model dino_vitb16  # DINO
```

### 2. 调整图像尺寸

```bash
# 快速处理
--image_size 224

# 标准尺寸
--image_size 512

# 高精度
--image_size 768
```

### 3. 批量处理

```bash
# 一次性处理多个文件夹
for dir in dataset_1 dataset_2 dataset_3; do
  F:\Anaconda3\envs\pytorch\python.exe DINOscore/evaluate_dino_score.py ^
    --input_dir ./$dir ^
    --output_dir ./results/$dir
done
```

---

## 故障排除示例

### 问题：GPU 显存不足

```bash
# 解决方案 1: 使用较小的模型
--model dino_vits16  # 而不是 dino_vitb16

# 解决方案 2: 减小图像尺寸
--image_size 224  # 而不是 512

# 解决方案 3: 分批处理
# 将大文件夹分成多个小文件夹
```

### 问题：CLIP 未安装

```bash
# 安装 CLIP
conda activate pytorch
pip install git+https://github.com/openai/CLIP.git

# 验证安装
F:\Anaconda3\envs\pytorch\python.exe test_installation.py
```

---

## 最佳实践

1. **首次运行**: 使用小数据集测试
2. **生产环境**: 使用 ViT-B/32 和 dino_vits16 平衡性能
3. **最终评估**: 使用 ViT-B/16 和 dino_vitb16 获取最高精度
4. **日志管理**: 定期清理 `logs/` 目录
5. **结果备份**: 重要结果及时备份

---

更多示例请参考各模块的详细文档：
- [CLIP-I 文档](CLIP-I/README.md)
- [CLIP-T 文档](CLIP-T/README.md)
- [DINOscore 文档](DINOscore/README.md)

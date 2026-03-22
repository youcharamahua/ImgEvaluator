"""
验证模型下载和加载
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from imgeval_utils.model_manager import ModelManager

print("="*60)
print("验证模型下载")
print("="*60)

manager = ModelManager()

print(f"\n模型目录：{manager.model_dir.absolute()}")
print(f"模型目录存在：{manager.model_dir.exists()}")

if manager.model_dir.exists():
    print("\n已下载的模型:")
    for file in manager.model_dir.glob("*"):
        size_mb = file.stat().st_size / (1024 * 1024)
        print(f"  - {file.name} ({size_mb:.1f} MB)")

print("\n" + "="*60)
print("测试模型加载")
print("="*60)

# 测试 CLIP 模型
print("\n测试 CLIP ViT-B/32...")
try:
    model, preprocess = manager.load_clip_model("ViT-B/32")
    print("✓ CLIP ViT-B/32 加载成功")
    del model
except Exception as e:
    print(f"✗ CLIP 加载失败：{e}")

# 测试 DINO 模型
print("\n测试 DINO dino_vits16...")
try:
    model, preprocess = manager.load_dino_model("dino_vits16")
    print("✓ DINO dino_vits16 加载成功")
    del model
except Exception as e:
    print(f"✗ DINO 加载失败：{e}")

print("\n" + "="*60)
print("验证完成")
print("="*60)

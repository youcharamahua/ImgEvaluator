"""
快速下载 DINO 模型
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from imgeval_utils.model_manager import ModelManager

print("="*60)
print("下载 DINO 模型")
print("="*60)

manager = ModelManager()

print(f"\n模型保存位置：{manager.model_dir.absolute()}\n")

# 下载推荐的 DINO 模型
model_name = "dino_vits16"
print(f"正在下载 {model_name}...")

try:
    model, preprocess = manager.load_dino_model(model_name)
    print(f"✓ {model_name} 下载成功！")
    print(f"  模型文件保存在：{manager.model_dir}")
    del model
    print("\n✓ DINO 模型下载完成！")
except Exception as e:
    print(f"✗ 下载失败：{e}")
    print("\n请检查网络连接或尝试手动下载")

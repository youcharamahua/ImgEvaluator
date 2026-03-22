"""
模型下载脚本
用于手动下载所有需要的模型文件

使用方法:
    F:\Anaconda3\envs\pytorch\python.exe download_models.py
"""

import sys
from pathlib import Path

# 添加项目根目录到路径
sys.path.insert(0, str(Path(__file__).parent))

from imgeval_utils.model_manager import ModelManager


def download_dino_models():
    """下载 DINO 系列模型"""
    print("\n" + "="*60)
    print("下载 DINO 模型")
    print("="*60)
    
    manager = ModelManager()
    
    dino_models = [
        "dino_vits16",    # ViT-Small/16 (推荐)
        "dino_vitb16",    # ViT-Base/16
        "dino_resnet50",  # ResNet-50
    ]
    
    for model_name in dino_models:
        print(f"\n正在下载：{model_name}")
        try:
            model, preprocess = manager.load_dino_model(model_name)
            print(f"✓ {model_name} 下载成功")
            del model
        except Exception as e:
            print(f"✗ {model_name} 下载失败：{e}")
    
    print("\n✓ DINO 模型下载完成")


def download_clip_models():
    """下载 CLIP 系列模型"""
    print("\n" + "="*60)
    print("下载 CLIP 模型")
    print("="*60)
    
    # 检查是否安装了 clip
    try:
        import clip
    except ImportError:
        print("⚠ 未安装 openai-clip 库")
        print("请先运行：pip install git+https://github.com/openai/CLIP.git")
        return
    
    manager = ModelManager()
    
    clip_models = [
        "ViT-B/32",  # Vision Transformer Base/32 (推荐)
        "ViT-B/16",  # Vision Transformer Base/16
        "RN50",      # ResNet-50
    ]
    
    for model_name in clip_models:
        print(f"\n正在下载：{model_name}")
        try:
            model, preprocess = manager.load_clip_model(model_name)
            print(f"✓ {model_name} 下载成功")
            del model
        except Exception as e:
            print(f"✗ {model_name} 下载失败：{e}")
    
    print("\n✓ CLIP 模型下载完成")


def main():
    """主函数"""
    print("\n" + "="*60)
    print(" " * 20 + "模型下载工具")
    print(" " * 25 + "v1.0.0")
    print("="*60)
    
    manager = ModelManager()
    print(f"\n模型保存目录：{manager.model_dir}")
    print(f"当前设备：{manager.device}")
    
    # 选择下载内容
    print("\n请选择要下载的模型:")
    print("1. 仅下载 DINO 模型")
    print("2. 仅下载 CLIP 模型")
    print("3. 下载所有模型")
    print("4. 下载推荐模型（dino_vits16 + ViT-B/32）")
    
    choice = input("\n请输入选项 (1-4): ").strip()
    
    if choice == "1":
        download_dino_models()
    elif choice == "2":
        download_clip_models()
    elif choice == "3":
        download_dino_models()
        download_clip_models()
    elif choice == "4":
        # 下载推荐模型
        print("\n" + "="*60)
        print("下载推荐模型")
        print("="*60)
        
        print("\n下载 DINO ViT-Small/16...")
        try:
            model, _ = manager.load_dino_model("dino_vits16")
            print("✓ dino_vits16 下载成功")
            del model
        except Exception as e:
            print(f"✗ dino_vits16 下载失败：{e}")
        
        # 检查 CLIP
        try:
            import clip
            print("\n下载 CLIP ViT-B/32...")
            model, _ = manager.load_clip_model("ViT-B/32")
            print("✓ ViT-B/32 下载成功")
            del model
        except ImportError:
            print("\n⚠ CLIP 未安装，跳过")
        except Exception as e:
            print(f"\n✗ CLIP 下载失败：{e}")
        
        print("\n✓ 推荐模型下载完成")
    else:
        print("无效的选项")
    
    print("\n" + "="*60)
    print("下载完成！")
    print("="*60)
    print(f"\n模型文件保存在：{manager.model_dir.absolute()}")
    print("\n提示:")
    print("  - 首次下载可能需要较长时间（约 500MB）")
    print("  - 后续运行会自动使用缓存的模型")
    print("  - 如需重新下载，请删除 models/ 文件夹")


if __name__ == "__main__":
    main()

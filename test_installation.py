"""
测试脚本 - 验证安装和基本功能

该脚本用于验证：
1. 所有依赖是否正确安装
2. 模型是否可以正常加载
3. 基本功能是否正常工作
"""

import sys
from pathlib import Path

# 添加项目根目录到路径
sys.path.insert(0, str(Path(__file__).parent))


def test_imports():
    """测试依赖导入"""
    print("=" * 60)
    print("测试依赖导入")
    print("=" * 60)
    
    errors = []
    
    # 测试基础依赖
    try:
        import torch
        print(f"✓ PyTorch: {torch.__version__}")
        print(f"  CUDA 可用：{torch.cuda.is_available()}")
        if torch.cuda.is_available():
            print(f"  CUDA 版本：{torch.version.cuda}")
            print(f"  GPU: {torch.cuda.get_device_name(0)}")
    except ImportError as e:
        print(f"✗ PyTorch: {e}")
        errors.append("torch")
    
    try:
        from PIL import Image
        import PIL
        print(f"✓ Pillow: {PIL.__version__}")
    except ImportError as e:
        print(f"✗ Pillow: {e}")
        errors.append("pillow")
    
    try:
        import numpy
        print(f"✓ NumPy: {numpy.__version__}")
    except ImportError as e:
        print(f"✗ NumPy: {e}")
        errors.append("numpy")
    
    try:
        import torchvision
        print(f"✓ Torchvision: {torchvision.__version__}")
    except ImportError as e:
        print(f"✗ Torchvision: {e}")
        errors.append("torchvision")
    
    # 测试 CLIP
    try:
        import clip
        print(f"✓ OpenAI CLIP: 已安装")
    except ImportError as e:
        print(f"⚠ OpenAI CLIP: 未安装 ({e})")
        print("  提示：CLIP-I 和 CLIP-T 需要此库")
    
    print()
    
    if errors:
        print(f"✗ 缺少依赖：{', '.join(errors)}")
        print("请运行：pip install " + " ".join(errors))
        return False
    else:
        print("✓ 所有基础依赖已正确安装")
        return True


def test_model_manager():
    """测试模型管理器"""
    print("\n" + "=" * 60)
    print("测试模型管理器")
    print("=" * 60)
    
    try:
        from imgeval_utils.model_manager import ModelManager
        
        print("创建模型管理器...")
        manager = ModelManager()
        
        print(f"✓ 模型目录：{manager.model_dir}")
        print(f"✓ 设备：{manager.device}")
        
        # 测试 GPU 检测
        import torch
        if torch.cuda.is_available():
            print(f"✓ GPU 已启用：{torch.cuda.get_device_name(0)}")
        else:
            print("⚠ 未检测到 GPU，将使用 CPU")
        
        print("\n✓ 模型管理器测试通过")
        return True
        
    except Exception as e:
        print(f"✗ 模型管理器测试失败：{e}")
        return False


def test_utils():
    """测试工具函数"""
    print("\n" + "=" * 60)
    print("测试工具函数")
    print("=" * 60)
    
    try:
        from imgeval_utils.image_utils import (
            setup_logging,
            load_image,
            get_gpu_memory_info
        )
        
        # 测试日志设置
        print("测试日志系统...")
        logger = setup_logging()
        print(f"✓ 日志系统已初始化")
        
        # 测试 GPU 信息
        print("获取 GPU 信息...")
        gpu_info = get_gpu_memory_info()
        if gpu_info.get('available'):
            print(f"✓ GPU: {gpu_info['device_name']}")
            print(f"  显存：{gpu_info['total_memory']:.2f} GB")
        else:
            print("⚠ 未检测到 GPU")
        
        print("\n✓ 工具函数测试通过")
        return True
        
    except Exception as e:
        print(f"✗ 工具函数测试失败：{e}")
        return False


def test_model_loading():
    """测试模型加载（可选，耗时）"""
    print("\n" + "=" * 60)
    print("测试模型加载（可选，首次运行会下载模型）")
    print("=" * 60)
    
    response = input("\n是否测试模型加载？(y/n): ").strip().lower()
    if response != 'y':
        print("⊘ 跳过模型加载测试")
        return True
    
    try:
        import torch
        from imgeval_utils.model_manager import ModelManager
        
        manager = ModelManager()
        
        # 测试 DINO 模型加载
        print("\n测试 DINO 模型加载...")
        try:
            dino_model, dino_preprocess = manager.load_dino_model("dino_vits16")
            print(f"✓ DINO 模型加载成功")
            del dino_model
        except Exception as e:
            print(f"⚠ DINO 模型加载失败：{e}")
        
        # 测试 CLIP 模型加载
        print("\n测试 CLIP 模型加载...")
        try:
            import clip
            clip_model, clip_preprocess = manager.load_clip_model("ViT-B/32")
            print(f"✓ CLIP 模型加载成功")
            del clip_model
        except ImportError:
            print("⚠ CLIP 未安装，跳过")
        except Exception as e:
            print(f"⚠ CLIP 模型加载失败：{e}")
        
        # 清理 GPU 显存
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        
        print("\n✓ 模型加载测试完成")
        return True
        
    except Exception as e:
        print(f"✗ 模型加载测试失败：{e}")
        return False


def print_summary():
    """打印总结"""
    print("\n" + "=" * 60)
    print("测试总结")
    print("=" * 60)
    print()
    print("✓ 所有测试已完成")
    print()
    print("下一步:")
    print("1. 准备测试图像（512×512 PNG 格式）")
    print("2. 运行评估:")
    print("   F:\\Anaconda3\\envs\\pytorch\\python.exe run_all_evals.py \\")
    print("     --input_dir ./test_images \\")
    print("     --output_dir ./results \\")
    print("     --text \"a beautiful landscape\"")
    print()
    print("详细使用说明请查看 README.md 和 QUICKSTART.md")
    print("=" * 60)


def main():
    """主函数"""
    print("\n" + "=" * 60)
    print(" " * 15 + "ImgEvaluator 测试脚本")
    print(" " * 20 + "v1.0.0")
    print("=" * 60)
    print()
    
    # 测试 1: 依赖导入
    if not test_imports():
        print("\n✗ 依赖测试失败，请先安装缺失的依赖")
        return
    
    # 测试 2: 模型管理器
    test_model_manager()
    
    # 测试 3: 工具函数
    test_utils()
    
    # 测试 4: 模型加载（可选）
    test_model_loading()
    
    # 总结
    print_summary()


if __name__ == "__main__":
    main()

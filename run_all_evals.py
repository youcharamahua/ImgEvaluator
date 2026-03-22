"""
图像评估工具 - 统一入口脚本

该脚本提供统一的命令行接口，可以运行所有三种评估指标：
- CLIP-I: 图像相似度
- CLIP-T: 图文相似度
- DINOscore: 图像质量

使用方法:
    python run_all_evals.py --input_dir <图像文件夹> --output_dir <输出文件夹> [选项]
"""

import os
import sys
import argparse
import logging
import subprocess
from pathlib import Path
from datetime import datetime

# 添加项目根目录到路径
sys.path.insert(0, str(Path(__file__).parent))

from imgeval_utils.image_utils import setup_logging, get_gpu_memory_info


def print_banner():
    """打印欢迎横幅"""
    print("=" * 70)
    print(" " * 20 + "图像评估工具 (ImgEvaluator)")
    print(" " * 25 + "v1.0.0")
    print("=" * 70)
    print()


def check_dependencies():
    """检查依赖项"""
    missing = []
    
    # 检查基础依赖
    try:
        import torch
        print(f"✓ PyTorch: {torch.__version__}")
    except ImportError:
        missing.append("torch")
    
    try:
        import PIL
        print(f"✓ Pillow: {PIL.__version__}")
    except ImportError:
        missing.append("pillow")
    
    try:
        import numpy
        print(f"✓ NumPy: {numpy.__version__}")
    except ImportError:
        missing.append("numpy")
    
    # 检查 CLIP（可选）
    try:
        import clip
        print("✓ OpenAI CLIP: 已安装")
        clip_available = True
    except ImportError:
        print("⚠ OpenAI CLIP: 未安装（CLIP-I 和 CLIP-T 将无法使用）")
        clip_available = False
    
    print()
    
    if missing:
        print(f"✗ 缺少依赖项：{', '.join(missing)}")
        print("请运行：pip install " + " ".join(missing))
        return False
    
    return True


def run_clip_i(input_dir, output_dir, args):
    """运行 CLIP-I 评估"""
    print("\n" + "=" * 70)
    print("运行 CLIP-I 图像相似度评估")
    print("=" * 70)
    
    cmd = [
        sys.executable,
        str(Path(__file__).parent / "CLIP-I" / "evaluate_clip_i.py"),
        "--input_dir", str(input_dir),
        "--output_dir", str(output_dir / "clip_i"),
        "--model", args.clip_model,
        "--image_size", str(args.image_size),
        "--log_level", args.log_level
    ]
    
    if args.reference:
        cmd.extend(["--reference", str(args.reference)])
    
    try:
        subprocess.run(cmd, check=True)
        print("✓ CLIP-I 评估完成")
        return True
    except subprocess.CalledProcessError as e:
        print(f"✗ CLIP-I 评估失败：{e}")
        return False
    except Exception as e:
        print(f"✗ CLIP-I 评估异常：{e}")
        return False


def run_clip_t(input_dir, output_dir, args):
    """运行 CLIP-T 评估"""
    print("\n" + "=" * 70)
    print("运行 CLIP-T 图文相似度评估")
    print("=" * 70)
    
    cmd = [
        sys.executable,
        str(Path(__file__).parent / "CLIP-T" / "evaluate_clip_t.py"),
        "--input_dir", str(input_dir),
        "--output_dir", str(output_dir / "clip_t"),
        "--model", args.clip_model,
        "--image_size", str(args.image_size),
        "--log_level", args.log_level
    ]
    
    if args.text:
        cmd.extend(["--text", args.text])
    elif args.text_file:
        cmd.extend(["--text_file", str(args.text_file)])
    else:
        print("⚠ 未提供文本描述，跳过 CLIP-T 评估")
        return True
    
    try:
        subprocess.run(cmd, check=True)
        print("✓ CLIP-T 评估完成")
        return True
    except subprocess.CalledProcessError as e:
        print(f"✗ CLIP-T 评估失败：{e}")
        return False
    except Exception as e:
        print(f"✗ CLIP-T 评估异常：{e}")
        return False


def run_dino(input_dir, output_dir, args):
    """运行 DINOscore 评估"""
    print("\n" + "=" * 70)
    print("运行 DINOscore 图像质量评估")
    print("=" * 70)
    
    cmd = [
        sys.executable,
        str(Path(__file__).parent / "DINOscore" / "evaluate_dino_score.py"),
        "--input_dir", str(input_dir),
        "--output_dir", str(output_dir / "dino"),
        "--model", args.dino_model,
        "--image_size", str(args.image_size),
        "--log_level", args.log_level
    ]
    
    try:
        subprocess.run(cmd, check=True)
        print("✓ DINOscore 评估完成")
        return True
    except subprocess.CalledProcessError as e:
        print(f"✗ DINOscore 评估失败：{e}")
        return False
    except Exception as e:
        print(f"✗ DINOscore 评估异常：{e}")
        return False


def generate_summary(output_dir, results):
    """生成评估摘要"""
    print("\n" + "=" * 70)
    print("评估摘要")
    print("=" * 70)
    
    print(f"\n输出目录：{output_dir}")
    print(f"评估时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    print("\n评估结果:")
    for metric, status in results.items():
        symbol = "✓" if status else "✗"
        print(f"  {symbol} {metric}: {'成功' if status else '失败'}")
    
    # 检查生成的文件
    print("\n生成的文件:")
    for root, dirs, files in os.walk(output_dir):
        level = root.replace(str(output_dir), '').count(os.sep)
        indent = ' ' * 2 * level
        print(f'{indent}{os.path.basename(root)}/')
        subindent = ' ' * 2 * (level + 1)
        for file in files:
            if file.endswith('.csv'):
                filepath = os.path.join(root, file)
                size = os.path.getsize(filepath)
                print(f'{subindent}{file} ({size} bytes)')
    
    print("\n" + "=" * 70)


def parse_arguments():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(
        description='图像评估工具 - 统一入口',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例用法:
  # 运行所有评估
  python run_all_evals.py --input_dir ./images --output_dir ./results --text "a beautiful landscape"
  
  # 只运行 CLIP-I 和 DINOscore
  python run_all_evals.py --input_dir ./images --output_dir ./results --skip_clip_t
  
  # 指定模型
  python run_all_evals.py --input_dir ./images --output_dir ./results --text "a cat" --clip_model ViT-B/16
        """
    )
    
    parser.add_argument(
        '--input_dir', 
        type=str, 
        required=True,
        help='输入图像文件夹路径'
    )
    
    parser.add_argument(
        '--output_dir', 
        type=str, 
        required=True,
        help='输出结果文件夹路径'
    )
    
    # CLIP-T 相关
    text_group = parser.add_mutually_exclusive_group()
    text_group.add_argument(
        '--text', 
        type=str, 
        default=None,
        help='单个文本描述（用于 CLIP-T 评估）'
    )
    text_group.add_argument(
        '--text_file', 
        type=str, 
        default=None,
        help='文本文件路径（用于 CLIP-T 评估）'
    )
    
    # 模型选择
    parser.add_argument(
        '--clip_model', 
        type=str, 
        default="ViT-B/32",
        help='CLIP 模型名称，默认：ViT-B/32'
    )
    
    parser.add_argument(
        '--dino_model', 
        type=str, 
        default="dino_vits16",
        choices=["dino_vits16", "dino_vitb16", "dino_resnet50"],
        help='DINO 模型名称，默认：dino_vits16'
    )
    
    # 其他参数
    parser.add_argument(
        '--image_size', 
        type=int, 
        default=512,
        help='输入图像尺寸，默认：512'
    )
    
    parser.add_argument(
        '--reference', 
        type=str, 
        default=None,
        help='参考图像路径（用于 CLIP-I 评估）'
    )
    
    parser.add_argument(
        '--skip_clip_i', 
        action='store_true',
        help='跳过 CLIP-I 评估'
    )
    
    parser.add_argument(
        '--skip_clip_t', 
        action='store_true',
        help='跳过 CLIP-T 评估'
    )
    
    parser.add_argument(
        '--skip_dino', 
        action='store_true',
        help='跳过 DINOscore 评估'
    )
    
    parser.add_argument(
        '--log_level', 
        type=str, 
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help='日志级别，默认：INFO'
    )
    
    return parser.parse_args()


def main():
    """主函数"""
    print_banner()
    
    # 解析参数
    args = parse_arguments()
    
    # 设置日志
    log_level = getattr(logging, args.log_level)
    logger = setup_logging(log_level=log_level)
    
    logger.info("=" * 70)
    logger.info("图像评估工具启动")
    logger.info("=" * 70)
    
    # 显示 GPU 信息
    gpu_info = get_gpu_memory_info()
    if gpu_info.get('available'):
        logger.info(f"GPU: {gpu_info['device_name']}")
        logger.info(f"显存总量：{gpu_info['total_memory']:.2f} GB")
        print(f"\n✓ 检测到 GPU: {gpu_info['device_name']}")
        print(f"  显存总量：{gpu_info['total_memory']:.2f} GB")
    else:
        logger.warning("未检测到 GPU，使用 CPU 运行")
        print("\n⚠ 未检测到 GPU，将使用 CPU 运行（速度较慢）")
    
    # 检查依赖
    print("\n检查依赖项...")
    if not check_dependencies():
        print("\n✗ 依赖检查失败，请先安装缺失的依赖")
        return
    
    # 验证输入目录
    input_dir = Path(args.input_dir)
    if not input_dir.exists():
        logger.error(f"输入目录不存在：{args.input_dir}")
        print(f"\n✗ 输入目录不存在：{args.input_dir}")
        return
    
    # 创建输出目录
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"\n输入目录：{input_dir}")
    print(f"输出目录：{output_dir}")
    print()
    
    # 运行评估
    results = {}
    
    # CLIP-I
    if not args.skip_clip_i:
        results['CLIP-I'] = run_clip_i(input_dir, output_dir, args)
    else:
        print("\n⊘ 跳过 CLIP-I 评估")
        results['CLIP-I'] = None
    
    # CLIP-T
    if not args.skip_clip_t and (args.text or args.text_file):
        results['CLIP-T'] = run_clip_t(input_dir, output_dir, args)
    else:
        print("\n⊘ 跳过 CLIP-T 评估")
        results['CLIP-T'] = None
    
    # DINOscore
    if not args.skip_dino:
        results['DINOscore'] = run_dino(input_dir, output_dir, args)
    else:
        print("\n⊘ 跳过 DINOscore 评估")
        results['DINOscore'] = None
    
    # 生成摘要
    generate_summary(output_dir, results)
    
    print("\n✓ 所有评估完成！")
    print(f"\n详细日志请查看：logs/ 目录")
    print(f"评估结果请查看：{output_dir} 目录")


if __name__ == "__main__":
    main()

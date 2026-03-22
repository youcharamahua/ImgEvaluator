"""
工具函数模块
提供图像加载、日志配置、结果保存等通用功能
"""

import os
import csv
import logging
from pathlib import Path
from datetime import datetime
from typing import List, Dict, Any, Optional
from PIL import Image
import torch


def setup_logging(log_dir: str = "logs", log_level: int = logging.INFO) -> logging.Logger:
    """
    配置日志系统
    
    参数:
        log_dir: 日志文件保存目录
        log_level: 日志级别
        
    返回:
        logging.Logger: 配置好的日志记录器
    """
    # 创建日志目录
    Path(log_dir).mkdir(parents=True, exist_ok=True)
    
    # 生成日志文件名
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = Path(log_dir) / f"evaluation_{timestamp}.log"
    
    # 创建 logger
    logger = logging.getLogger("ImgEvaluator")
    logger.setLevel(log_level)
    
    # 清除已有的 handlers
    logger.handlers.clear()
    
    # 创建控制台 handler
    console_handler = logging.StreamHandler()
    console_handler.setLevel(log_level)
    console_format = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
    console_handler.setFormatter(console_format)
    logger.addHandler(console_handler)
    
    # 创建文件 handler
    file_handler = logging.FileHandler(log_file, encoding='utf-8')
    file_handler.setLevel(log_level)
    file_format = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    file_handler.setFormatter(file_format)
    logger.addHandler(file_handler)
    
    logger.info(f"日志系统已初始化，日志文件：{log_file}")
    return logger


def load_image(image_path: str, image_size: int = 512) -> Optional[Image.Image]:
    """
    加载并验证图像
    
    参数:
        image_path: 图像文件路径
        image_size: 期望的图像尺寸（正方形）
        
    返回:
        Image.Image: 加载的 PIL 图像对象，失败返回 None
    """
    try:
        # 检查文件是否存在
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"图像文件不存在：{image_path}")
        
        # 检查文件扩展名
        valid_extensions = ['.png', '.jpg', '.jpeg', '.bmp', '.webp']
        if Path(image_path).suffix.lower() not in valid_extensions:
            raise ValueError(f"不支持的图像格式：{Path(image_path).suffix}")
        
        # 加载图像
        img = Image.open(image_path)
        
        # 转换为 RGB 模式（处理 RGBA 等）
        if img.mode != 'RGB':
            img = img.convert('RGB')
        
        # 验证尺寸
        if img.width != img.height:
            logging.warning(f"图像不是正方形：{image_path} ({img.width}x{img.height})")
        
        if img.width != image_size or img.height != image_size:
            logging.warning(f"图像尺寸不是{image_size}x{image_size}：{image_path}，将自动调整")
        
        return img
        
    except Exception as e:
        logging.error(f"加载图像失败 [{image_path}]: {str(e)}")
        return None


def load_images_from_folder(folder_path: str, image_size: int = 512) -> List[Dict[str, Any]]:
    """
    批量加载文件夹中的图像
    
    参数:
        folder_path: 图像文件夹路径
        image_size: 期望的图像尺寸
        
    返回:
        list: 包含图像信息的字典列表，每项包含：
              - path: 图像路径
              - image: PIL 图像对象
              - name: 文件名
    """
    images = []
    folder = Path(folder_path)
    
    if not folder.exists():
        logging.error(f"文件夹不存在：{folder_path}")
        return images
    
    # 支持的图像格式
    valid_extensions = {'.png', '.jpg', '.jpeg', '.bmp', '.webp'}
    
    # 遍历文件夹
    for file_path in folder.iterdir():
        if file_path.suffix.lower() in valid_extensions:
            img = load_image(str(file_path), image_size)
            if img is not None:
                images.append({
                    'path': str(file_path),
                    'image': img,
                    'name': file_path.stem
                })
                logging.info(f"已加载图像：{file_path.name}")
    
    logging.info(f"共加载 {len(images)} 张图像")
    return images


def save_results_to_csv(results: List[Dict[str, Any]], output_path: str):
    """
    将评估结果保存到 CSV 文件
    
    参数:
        results: 评估结果列表，每个元素是包含指标数据的字典
        output_path: 输出 CSV 文件路径
    """
    try:
        if not results:
            logging.warning("没有结果需要保存")
            return
        
        # 确保输出目录存在
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        
        # 获取所有字段名
        fieldnames = list(results[0].keys())
        
        with open(output_path, 'w', newline='', encoding='utf-8') as csvfile:
            writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(results)
        
        logging.info(f"结果已保存到：{output_path}")
        
    except Exception as e:
        logging.error(f"保存 CSV 失败：{str(e)}")
        raise


def print_results(results: List[Dict[str, Any]], metric_name: str):
    """
    在控制台打印评估结果
    
    参数:
        results: 评估结果列表
        metric_name: 指标名称
    """
    print("\n" + "="*60)
    print(f"{metric_name} 评估结果")
    print("="*60)
    
    if not results:
        print("没有评估结果")
        return
    
    # 打印表头
    headers = list(results[0].keys())
    print(f"\n{'图像名称':<30}", end="")
    for header in headers[1:]:
        print(f"{header:<20}", end="")
    print()
    print("-" * 60)
    
    # 打印每行数据
    for result in results:
        values = list(result.values())
        print(f"{str(values[0]):<30}", end="")
        for value in values[1:]:
            if isinstance(value, float):
                print(f"{value:<20.6f}", end="")
            else:
                print(f"{str(value):<20}", end="")
        print()
    
    print("="*60 + "\n")


def get_gpu_memory_info() -> Dict[str, Any]:
    """
    获取 GPU 显存信息
    
    返回:
        dict: 包含 GPU 显存信息的字典
    """
    if not torch.cuda.is_available():
        return {'available': False}
    
    return {
        'available': True,
        'device_name': torch.cuda.get_device_name(0),
        'total_memory': torch.cuda.get_device_properties(0).total_memory / (1024**3),  # GB
        'allocated_memory': torch.cuda.memory_allocated(0) / (1024**2),  # MB
        'cached_memory': torch.cuda.memory_reserved(0) / (1024**2),  # MB
    }


def clear_gpu_memory():
    """清理 GPU 显存"""
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()

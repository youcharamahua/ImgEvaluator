"""
CLIP-I (CLIP Image Similarity) 指标计算模块

CLIP-I 用于计算两张图像之间的相似度，基于 CLIP 模型的图像编码器。
该指标通过比较图像在 CLIP 特征空间中的余弦相似度来评估图像的相似性。

使用方法:
    python evaluate_clip_i.py --input_dir <图像文件夹> --output_dir <输出文件夹>
"""

import os
import sys
import argparse
import logging
from pathlib import Path
from typing import List, Dict, Any
from PIL import Image
import torch
import torch.nn.functional as F
from torchvision import transforms

# 添加项目根目录到路径
sys.path.insert(0, str(Path(__file__).parent.parent))

from imgeval_utils.model_manager import ModelManager
from imgeval_utils.image_utils import (
    setup_logging,
    load_images_from_folder,
    save_results_to_csv,
    print_results,
    get_gpu_memory_info,
    clear_gpu_memory
)


class CLIPIEvaluator:
    """CLIP-I 图像相似度评估器"""
    
    def __init__(self, model_name: str = "ViT-B/32", image_size: int = 512):
        """
        初始化 CLIP-I 评估器
        
        参数:
            model_name: CLIP 模型名称，可选："ViT-B/32", "ViT-B/16", "RN50" 等
            image_size: 输入图像尺寸，默认为 512
        """
        self.logger = logging.getLogger("ImgEvaluator")
        self.model_name = model_name
        self.image_size = image_size
        
        # 初始化模型管理器
        self.model_manager = ModelManager()
        
        # 加载 CLIP 模型
        self.model, self.preprocess = self._load_model()
        
        self.logger.info(f"CLIP-I 评估器初始化完成，使用模型：{model_name}")
    
    def _load_model(self):
        """
        加载 CLIP 模型
        
        返回:
            tuple: (CLIP 模型对象，预处理变换)
        """
        try:
            import clip
            
            self.logger.info(f"正在加载 CLIP 模型：{self.model_name}")
            model, preprocess = clip.load(
                self.model_name, 
                device=self.model_manager.device, 
                download_root=str(self.model_manager.model_dir)
            )
            model.eval()
            
            self.logger.info(f"CLIP 模型加载成功")
            return model, preprocess
            
        except ImportError:
            self.logger.error("未安装 openai-clip 库")
            self.logger.error("请使用以下命令安装：pip install openai-clip")
            raise
        except Exception as e:
            self.logger.error(f"CLIP 模型加载失败：{str(e)}")
            raise
    
    def extract_image_features(self, image: Image.Image) -> torch.Tensor:
        """
        提取单张图像的特征向量
        
        参数:
            image: PIL 图像对象
            
        返回:
            torch.Tensor: 归一化的图像特征向量
        """
        try:
            # 预处理图像
            input_tensor = self.preprocess(image).unsqueeze(0).to(self.model_manager.device)
            
            # 提取特征
            with torch.no_grad():
                if hasattr(self.model, 'encode_image'):
                    image_features = self.model.encode_image(input_tensor)
                else:
                    image_features = self.model(input_tensor)
                
                # L2 归一化
                image_features = F.normalize(image_features, p=2, dim=1)
            
            return image_features
            
        except Exception as e:
            self.logger.error(f"图像特征提取失败：{str(e)}")
            raise
    
    def calculate_similarity(self, image1: Image.Image, image2: Image.Image) -> float:
        """
        计算两张图像之间的相似度
        
        参数:
            image1: 第一张 PIL 图像
            image2: 第二张 PIL 图像
            
        返回:
            float: 相似度分数（0-1 之间，越接近 1 表示越相似）
        """
        try:
            # 提取特征
            features1 = self.extract_image_features(image1)
            features2 = self.extract_image_features(image2)
            
            # 计算余弦相似度
            similarity = torch.mm(features1, features2.T).item()
            
            # 将相似度转换到 0-1 范围（原始范围是 -1 到 1）
            similarity = (similarity + 1) / 2
            
            return similarity
            
        except Exception as e:
            self.logger.error(f"相似度计算失败：{str(e)}")
            raise
    
    def evaluate_pairwise(self, images: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        对所有图像进行两两相似度评估
        
        参数:
            images: 图像信息列表，每项包含 path, image, name
            
        返回:
            list: 评估结果列表，每项包含 image1, image2, similarity
        """
        results = []
        n_images = len(images)
        
        self.logger.info(f"开始评估 {n_images} 张图像的两两相似度")
        
        # 提取所有图像的特征
        self.logger.info("正在提取图像特征...")
        features_list = []
        for i, img_info in enumerate(images):
            try:
                features = self.extract_image_features(img_info['image'])
                features_list.append(features)
                self.logger.info(f"已提取 {i+1}/{n_images} 张图像特征")
            except Exception as e:
                self.logger.error(f"图像 {img_info['name']} 特征提取失败：{str(e)}")
                continue
        
        # 计算两两相似度
        self.logger.info("正在计算两两相似度...")
        for i in range(len(features_list)):
            for j in range(i + 1, len(features_list)):
                try:
                    similarity = torch.mm(features_list[i], features_list[j].T).item()
                    similarity = (similarity + 1) / 2  # 转换到 0-1 范围
                    
                    results.append({
                        'image1': images[i]['name'],
                        'image2': images[j]['name'],
                        'similarity': similarity
                    })
                except Exception as e:
                    self.logger.error(f"计算 {images[i]['name']} 和 {images[j]['name']} 的相似度失败：{str(e)}")
        
        self.logger.info(f"完成 {len(results)} 对图像的相似度计算")
        return results
    
    def evaluate_with_reference(self, images: List[Dict[str, Any]], 
                               reference_image: Image.Image) -> List[Dict[str, Any]]:
        """
        计算所有图像与参考图像的相似度
        
        参数:
            images: 待评估的图像列表
            reference_image: 参考图像（PIL 对象）
            
        返回:
            list: 评估结果列表，每项包含 image_name 和 similarity
        """
        results = []
        
        self.logger.info(f"计算 {len(images)} 张图像与参考图像的相似度")
        
        # 提取参考图像特征
        ref_features = self.extract_image_features(reference_image)
        
        # 计算每张图像与参考图像的相似度
        for i, img_info in enumerate(images):
            try:
                img_features = self.extract_image_features(img_info['image'])
                similarity = torch.mm(img_features, ref_features.T).item()
                similarity = (similarity + 1) / 2  # 转换到 0-1 范围
                
                results.append({
                    'image': img_info['name'],
                    'similarity': similarity
                })
                
                self.logger.info(f"[{i+1}/{len(images)}] {img_info['name']}: {similarity:.6f}")
                
            except Exception as e:
                self.logger.error(f"图像 {img_info['name']} 评估失败：{str(e)}")
        
        return results
    
    def cleanup(self):
        """清理 GPU 显存"""
        clear_gpu_memory()
        self.logger.info("已清理 GPU 显存")


def parse_arguments():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(
        description='CLIP-I 图像相似度评估工具',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例用法:
  # 评估文件夹中所有图像的两两相似度
  python evaluate_clip_i.py --input_dir ./images --output_dir ./results
  
  # 使用参考图像进行评估
  python evaluate_clip_i.py --input_dir ./images --reference ./ref.png --output_dir ./results
  
  # 指定模型
  python evaluate_clip_i.py --input_dir ./images --model ViT-B/16 --output_dir ./results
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
    
    parser.add_argument(
        '--reference', 
        type=str, 
        default=None,
        help='参考图像路径（可选，用于计算所有图像与参考图像的相似度）'
    )
    
    parser.add_argument(
        '--model', 
        type=str, 
        default="ViT-B/32",
        help='CLIP 模型名称，默认：ViT-B/32'
    )
    
    parser.add_argument(
        '--image_size', 
        type=int, 
        default=512,
        help='输入图像尺寸，默认：512'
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
    # 解析参数
    args = parse_arguments()
    
    # 设置日志
    log_level = getattr(logging, args.log_level)
    logger = setup_logging(log_level=log_level)
    
    logger.info("="*60)
    logger.info("CLIP-I 图像相似度评估开始")
    logger.info("="*60)
    
    # 显示 GPU 信息
    gpu_info = get_gpu_memory_info()
    if gpu_info.get('available'):
        logger.info(f"GPU: {gpu_info['device_name']}")
        logger.info(f"显存总量：{gpu_info['total_memory']:.2f} GB")
    else:
        logger.warning("未检测到 GPU，使用 CPU 运行")
    
    try:
        # 验证输入目录
        input_dir = Path(args.input_dir)
        if not input_dir.exists():
            logger.error(f"输入目录不存在：{args.input_dir}")
            return
        
        # 创建输出目录
        output_dir = Path(args.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # 初始化评估器
        logger.info(f"初始化 CLIP-I 评估器，使用模型：{args.model}")
        evaluator = CLIPIEvaluator(
            model_name=args.model,
            image_size=args.image_size
        )
        
        # 加载图像
        logger.info(f"从 {input_dir} 加载图像...")
        images = load_images_from_folder(str(input_dir), args.image_size)
        
        if len(images) == 0:
            logger.error("未找到任何图像文件")
            return
        
        logger.info(f"成功加载 {len(images)} 张图像")
        
        # 执行评估
        results = []
        
        if args.reference:
            # 使用参考图像进行评估
            logger.info(f"使用参考图像：{args.reference}")
            reference_img = Image.open(args.reference)
            if reference_img.mode != 'RGB':
                reference_img = reference_img.convert('RGB')
            
            results = evaluator.evaluate_with_reference(images, reference_img)
        else:
            # 两两评估
            results = evaluator.evaluate_pairwise(images)
        
        # 打印结果
        print_results(results, "CLIP-I")
        
        # 保存结果
        output_file = output_dir / "clip_i_results.csv"
        save_results_to_csv(results, str(output_file))
        
        logger.info("="*60)
        logger.info("CLIP-I 评估完成")
        logger.info("="*60)
        
    except Exception as e:
        logger.error(f"评估过程发生错误：{str(e)}", exc_info=True)
        raise
    
    finally:
        # 清理
        if 'evaluator' in locals():
            evaluator.cleanup()


if __name__ == "__main__":
    main()

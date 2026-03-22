"""
DINOscore 图像质量评估模块

DINOscore 基于 DINO (Self-Distillation with No Labels) 自监督学习模型，
用于评估图像的质量和特征丰富程度。该指标通过分析图像在 DINO 特征空间中的
特征分布和注意力图来评估图像的视觉质量。

使用方法:
    python evaluate_dino_score.py --input_dir <图像文件夹> --output_dir <输出文件夹>
"""

import os
import sys
import argparse
import logging
from pathlib import Path
from typing import List, Dict, Any, Tuple
from PIL import Image
import torch
import torch.nn.functional as F
import numpy as np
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


class DINOscoreEvaluator:
    """DINOscore 图像质量评估器"""
    
    def __init__(self, model_name: str = "dino_vits16", image_size: int = 512):
        """
        初始化 DINOscore 评估器
        
        参数:
            model_name: DINO 模型名称，可选："dino_vits16", "dino_vitb16", "dino_resnet50" 等
            image_size: 输入图像尺寸，默认为 512
        """
        self.logger = logging.getLogger("ImgEvaluator")
        self.model_name = model_name
        self.image_size = image_size
        
        # 初始化模型管理器
        self.model_manager = ModelManager()
        
        # 加载 DINO 模型
        self.model, self.preprocess = self._load_model()
        
        self.logger.info(f"DINOscore 评估器初始化完成，使用模型：{model_name}")
    
    def _load_model(self):
        """
        加载 DINO 模型
        
        返回:
            tuple: (DINO 模型对象，预处理变换)
        """
        try:
            self.logger.info(f"正在加载 DINO 模型：{self.model_name}")
            
            # 从 torch hub 加载 DINO 模型
            model = torch.hub.load(
                'facebookresearch/dino:main', 
                self.model_name,
                cache_dir=str(self.model_manager.model_dir)
            )
            model.to(self.model_manager.device)
            model.eval()
            
            # 定义预处理
            preprocess = transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
            ])
            
            self.logger.info(f"DINO 模型加载成功")
            return model, preprocess
            
        except Exception as e:
            self.logger.error(f"DINO 模型加载失败：{str(e)}")
            raise
    
    def extract_features(self, image: Image.Image) -> torch.Tensor:
        """
        提取图像特征
        
        参数:
            image: PIL 图像对象
            
        返回:
            torch.Tensor: 图像特征向量
        """
        try:
            # 预处理图像
            input_tensor = self.preprocess(image).unsqueeze(0).to(self.model_manager.device)
            
            # 提取特征
            with torch.no_grad():
                # DINO 模型直接前向传播获取特征
                features = model_forward(self.model, input_tensor)
            
            return features
            
        except Exception as e:
            self.logger.error(f"图像特征提取失败：{str(e)}")
            raise
    
    def calculate_attention_entropy(self, image: Image.Image) -> float:
        """
        计算注意力图的熵值（衡量注意力分布的均匀程度）
        
        参数:
            image: PIL 图像对象
            
        返回:
            float: 注意力熵值
        """
        try:
            # 预处理
            input_tensor = self.preprocess(image).unsqueeze(0).to(self.model_manager.device)
            
            # 获取注意力权重（仅对 ViT 模型有效）
            with torch.no_grad():
                if 'vit' in self.model_name:
                    # 获取注意力图
                    attentions = get_attention(self.model, input_tensor)
                    
                    # 计算平均注意力熵
                    if attentions is not None:
                        # 确保注意力值在有效范围内
                        attentions = torch.clamp(attentions, min=1e-10)
                        # 归一化
                        attentions = attentions / attentions.sum(dim=-1, keepdim=True)
                        # 计算熵
                        entropy = -torch.sum(attentions * torch.log(attentions), dim=-1)
                        # 返回平均熵
                        return entropy.mean().item()
            
            # 如果不是 ViT 模型或获取失败，返回默认值
            return 0.0
            
        except Exception as e:
            self.logger.warning(f"注意力熵计算失败：{str(e)}")
            return 0.0
    
    def calculate_feature_diversity(self, features: torch.Tensor) -> float:
        """
        计算特征多样性（特征向量各维度的方差）
        
        参数:
            features: 图像特征向量
            
        返回:
            float: 特征多样性分数
        """
        try:
            # 计算特征向量的方差
            variance = torch.var(features, dim=1)
            # 返回平均方差
            return variance.mean().item()
            
        except Exception as e:
            self.logger.error(f"特征多样性计算失败：{str(e)}")
            return 0.0
    
    def calculate_dino_score(self, image: Image.Image) -> Dict[str, float]:
        """
        计算单张图像的 DINOscore
        
        参数:
            image: PIL 图像对象
            
        返回:
            dict: 包含各项指标的字典
        """
        try:
            # 提取特征
            features = self.extract_features(image)
            
            # 计算特征范数（表示特征强度）
            feature_norm = torch.norm(features, p=2, dim=1).mean().item()
            
            # 计算特征多样性
            feature_diversity = self.calculate_feature_diversity(features)
            
            # 计算注意力熵
            attention_entropy = self.calculate_attention_entropy(image)
            
            # 计算综合 DINOscore
            # 综合评分 = 特征强度 * 特征多样性 * (1 + 注意力熵)
            dino_score = feature_norm * (1 + feature_diversity) * (1 + attention_entropy * 0.1)
            
            return {
                'dino_score': dino_score,
                'feature_norm': feature_norm,
                'feature_diversity': feature_diversity,
                'attention_entropy': attention_entropy
            }
            
        except Exception as e:
            self.logger.error(f"DINOscore 计算失败：{str(e)}")
            raise
    
    def evaluate_images(self, images: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        批量评估图像的 DINOscore
        
        参数:
            images: 图像信息列表，每项包含 path, image, name
            
        返回:
            list: 评估结果列表，每项包含图像名称和各项指标
        """
        results = []
        
        self.logger.info(f"开始评估 {len(images)} 张图像的 DINOscore")
        
        for i, img_info in enumerate(images):
            try:
                scores = self.calculate_dino_score(img_info['image'])
                
                result = {
                    'image': img_info['name'],
                    'dino_score': scores['dino_score'],
                    'feature_norm': scores['feature_norm'],
                    'feature_diversity': scores['feature_diversity'],
                    'attention_entropy': scores['attention_entropy']
                }
                
                results.append(result)
                
                self.logger.info(
                    f"[{i+1}/{len(images)}] {img_info['name']}: "
                    f"DINOscore={scores['dino_score']:.6f}"
                )
                
            except Exception as e:
                self.logger.error(f"图像 {img_info['name']} 评估失败：{str(e)}")
        
        # 计算统计信息
        if results:
            dino_scores = [r['dino_score'] for r in results]
            avg_score = sum(dino_scores) / len(dino_scores)
            min_score = min(dino_scores)
            max_score = max(dino_scores)
            
            self.logger.info(f"评估完成 - 平均：{avg_score:.6f}, 最小：{min_score:.6f}, 最大：{max_score:.6f}")
        
        return results
    
    def cleanup(self):
        """清理 GPU 显存"""
        clear_gpu_memory()
        self.logger.info("已清理 GPU 显存")


def model_forward(model, input_tensor):
    """
    模型前向传播的兼容包装函数
    
    参数:
        model: DINO 模型
        input_tensor: 输入张量
        
    返回:
        torch.Tensor: 特征向量
    """
    try:
        # 尝试使用不同的前向传播方式
        if hasattr(model, 'forward_features'):
            return model.forward_features(input_tensor)
        else:
            # 对于某些 DINO 模型，直接调用 forward
            return model(input_tensor)
    except Exception as e:
        # 如果都失败，尝试获取中间层特征
        return model(input_tensor)


def get_attention(model, input_tensor):
    """
    获取注意力权重的兼容包装函数
    
    参数:
        model: DINO 模型
        input_tensor: 输入张量
        
    返回:
        torch.Tensor: 注意力权重
    """
    try:
        # 尝试获取注意力
        if hasattr(model, 'get_last_selfattention'):
            return model.get_last_selfattention(input_tensor)
        else:
            # 对于 ViT 模型，尝试从 forward 中获取
            with torch.no_grad():
                output = model(input_tensor)
                # 如果输出是 tuple，可能包含注意力
                if isinstance(output, tuple) and len(output) > 1:
                    return output[-1]
            return None
    except Exception:
        return None


def parse_arguments():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(
        description='DINOscore 图像质量评估工具',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例用法:
  # 评估文件夹中所有图像的 DINOscore
  python evaluate_dino_score.py --input_dir ./images --output_dir ./results
  
  # 指定模型
  python evaluate_dino_score.py --input_dir ./images --model dino_vitb16 --output_dir ./results
  
  # 使用不同的图像尺寸
  python evaluate_dino_score.py --input_dir ./images --image_size 224 --output_dir ./results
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
        '--model', 
        type=str, 
        default="dino_vits16",
        choices=["dino_vits16", "dino_vitb16", "dino_resnet50"],
        help='DINO 模型名称，默认：dino_vits16'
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
    logger.info("DINOscore 图像质量评估开始")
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
        logger.info(f"初始化 DINOscore 评估器，使用模型：{args.model}")
        evaluator = DINOscoreEvaluator(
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
        results = evaluator.evaluate_images(images)
        
        # 打印结果
        print_results(results, "DINOscore")
        
        # 保存结果
        output_file = output_dir / "dino_score_results.csv"
        save_results_to_csv(results, str(output_file))
        
        logger.info("="*60)
        logger.info("DINOscore 评估完成")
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

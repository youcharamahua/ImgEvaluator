"""
CLIP-T (CLIP Text-Image Similarity) 指标计算模块

CLIP-T 用于计算图像与文本描述之间的相似度，基于 CLIP 模型的双编码器架构。
该指标通过比较图像特征和文本特征在共享特征空间中的余弦相似度来评估图文匹配程度。

使用方法:
    python evaluate_clip_t.py --input_dir <图像文件夹> --texts <文本文件> --output_dir <输出文件夹>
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


class CLIPTEvaluator:
    """CLIP-T 图文相似度评估器"""
    
    def __init__(self, model_name: str = "ViT-B/32", image_size: int = 512):
        """
        初始化 CLIP-T 评估器
        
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
        
        self.logger.info(f"CLIP-T 评估器初始化完成，使用模型：{model_name}")
    
    def _load_model(self):
        """
        加载 CLIP 模型
        
        返回:
            tuple: (CLIP 模型对象，图像预处理变换)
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
        提取图像特征向量
        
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
    
    def extract_text_features(self, texts: List[str]) -> torch.Tensor:
        """
        提取文本特征向量
        
        参数:
            texts: 文本字符串列表
            
        返回:
            torch.Tensor: 归一化的文本特征向量
        """
        try:
            import clip
            
            # 分词并转换为 tensor
            text_tokens = clip.tokenize(texts, truncate=True).to(self.model_manager.device)
            
            # 提取特征
            with torch.no_grad():
                if hasattr(self.model, 'encode_text'):
                    text_features = self.model.encode_text(text_tokens)
                else:
                    text_features = self.model.encode_text(text_tokens)
                
                # L2 归一化
                text_features = F.normalize(text_features, p=2, dim=1)
            
            return text_features
            
        except Exception as e:
            self.logger.error(f"文本特征提取失败：{str(e)}")
            raise
    
    def calculate_image_text_similarity(self, image: Image.Image, text: str) -> float:
        """
        计算单张图像与单个文本之间的相似度
        
        参数:
            image: PIL 图像对象
            text: 文本描述
            
        返回:
            float: 相似度分数（0-1 之间，越接近 1 表示匹配度越高）
        """
        try:
            # 提取特征
            image_features = self.extract_image_features(image)
            text_features = self.extract_text_features([text])
            
            # 计算余弦相似度
            similarity = torch.mm(image_features, text_features.T).item()
            
            # 将相似度转换到 0-1 范围（原始范围是 -1 到 1）
            similarity = (similarity + 1) / 2
            
            return similarity
            
        except Exception as e:
            self.logger.error(f"图文相似度计算失败：{str(e)}")
            raise
    
    def evaluate_with_single_text(self, images: List[Dict[str, Any]], 
                                  text: str) -> List[Dict[str, Any]]:
        """
        评估所有图像与单个文本的相似度
        
        参数:
            images: 图像信息列表，每项包含 path, image, name
            text: 文本描述
            
        返回:
            list: 评估结果列表，每项包含 image_name 和 similarity
        """
        results = []
        
        self.logger.info(f"评估 {len(images)} 张图像与文本的相似度")
        self.logger.info(f"文本：{text}")
        
        # 提取文本特征（只需提取一次）
        text_features = self.extract_text_features([text])
        
        # 计算每张图像与文本的相似度
        for i, img_info in enumerate(images):
            try:
                img_features = self.extract_image_features(img_info['image'])
                similarity = torch.mm(img_features, text_features.T).item()
                similarity = (similarity + 1) / 2  # 转换到 0-1 范围
                
                results.append({
                    'image': img_info['name'],
                    'text': text[:50] + "..." if len(text) > 50 else text,
                    'similarity': similarity
                })
                
                self.logger.info(f"[{i+1}/{len(images)}] {img_info['name']}: {similarity:.6f}")
                
            except Exception as e:
                self.logger.error(f"图像 {img_info['name']} 评估失败：{str(e)}")
        
        return results
    
    def evaluate_with_multiple_texts(self, images: List[Dict[str, Any]], 
                                     texts: List[str]) -> List[Dict[str, Any]]:
        """
        评估所有图像与多个文本的相似度（每张图像与所有文本比较）
        
        参数:
            images: 图像信息列表
            texts: 文本描述列表
            
        返回:
            list: 评估结果列表，每项包含 image_name 和多个文本的相似度
        """
        results = []
        
        self.logger.info(f"评估 {len(images)} 张图像与 {len(texts)} 个文本的相似度")
        
        # 提取所有文本特征
        text_features = self.extract_text_features(texts)
        
        # 计算每张图像与所有文本的相似度
        for i, img_info in enumerate(images):
            try:
                img_features = self.extract_image_features(img_info['image'])
                
                # 计算与所有文本的相似度
                similarities = torch.mm(img_features, text_features.T).squeeze(0)
                similarities = (similarities + 1) / 2  # 转换到 0-1 范围
                
                # 找到最佳匹配
                best_match_idx = torch.argmax(similarities).item()
                best_similarity = similarities[best_match_idx].item()
                
                # 构建结果
                result = {
                    'image': img_info['name'],
                    'best_match_text': texts[best_match_idx][:50] + "..." if len(texts[best_match_idx]) > 50 else texts[best_match_idx],
                    'best_similarity': best_similarity
                }
                
                # 添加与每个文本的相似度
                for j, text in enumerate(texts):
                    result[f'text_{j+1}_sim'] = similarities[j].item()
                
                results.append(result)
                
                self.logger.info(f"[{i+1}/{len(images)}] {img_info['name']}: 最佳匹配={best_similarity:.6f}")
                
            except Exception as e:
                self.logger.error(f"图像 {img_info['name']} 评估失败：{str(e)}")
        
        return results
    
    def evaluate_with_text_file(self, images: List[Dict[str, Any]], 
                                text_file: str) -> List[Dict[str, Any]]:
        """
        从文件读取文本描述并评估
        
        参数:
            images: 图像信息列表
            text_file: 文本文件路径（每行一个文本描述）
            
        返回:
            list: 评估结果列表
        """
        try:
            # 读取文本文件
            with open(text_file, 'r', encoding='utf-8') as f:
                texts = [line.strip() for line in f if line.strip()]
            
            self.logger.info(f"从 {text_file} 读取了 {len(texts)} 个文本描述")
            
            if len(texts) == 0:
                raise ValueError("文本文件为空")
            
            if len(texts) == 1:
                return self.evaluate_with_single_text(images, texts[0])
            else:
                return self.evaluate_with_multiple_texts(images, texts)
                
        except Exception as e:
            self.logger.error(f"读取文本文件失败：{str(e)}")
            raise
    
    def cleanup(self):
        """清理 GPU 显存"""
        clear_gpu_memory()
        self.logger.info("已清理 GPU 显存")


def load_texts_from_file(file_path: str) -> List[str]:
    """
    从文件加载文本描述
    
    参数:
        file_path: 文本文件路径，每行一个文本描述
        
    返回:
        list: 文本描述列表
    """
    texts = []
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line:
                texts.append(line)
    return texts


def parse_arguments():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(
        description='CLIP-T 图文相似度评估工具',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例用法:
  # 使用单个文本描述评估所有图像
  python evaluate_clip_t.py --input_dir ./images --text "a beautiful landscape" --output_dir ./results
  
  # 使用文本文件评估（每行一个文本）
  python evaluate_clip_t.py --input_dir ./images --text_file ./descriptions.txt --output_dir ./results
  
  # 指定模型
  python evaluate_clip_t.py --input_dir ./images --text "a cat" --model ViT-B/16 --output_dir ./results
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
    
    # 文本输入方式（二选一）
    text_group = parser.add_mutually_exclusive_group(required=True)
    text_group.add_argument(
        '--text', 
        type=str, 
        default=None,
        help='单个文本描述（用于评估所有图像与该文本的相似度）'
    )
    text_group.add_argument(
        '--text_file', 
        type=str, 
        default=None,
        help='文本文件路径（每行一个文本描述）'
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
    logger.info("CLIP-T 图文相似度评估开始")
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
        logger.info(f"初始化 CLIP-T 评估器，使用模型：{args.model}")
        evaluator = CLIPTEvaluator(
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
        
        if args.text:
            # 使用单个文本
            logger.info(f"使用文本描述：{args.text}")
            results = evaluator.evaluate_with_single_text(images, args.text)
        elif args.text_file:
            # 使用文本文件
            logger.info(f"使用文本文件：{args.text_file}")
            results = evaluator.evaluate_with_text_file(images, args.text_file)
        
        # 打印结果
        print_results(results, "CLIP-T")
        
        # 保存结果
        output_file = output_dir / "clip_t_results.csv"
        save_results_to_csv(results, str(output_file))
        
        logger.info("="*60)
        logger.info("CLIP-T 评估完成")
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

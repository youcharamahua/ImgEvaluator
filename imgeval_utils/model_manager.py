"""
模型管理模块
负责自动下载、配置和加载 CLIP 和 DINO 模型
"""

import os
import torch
import logging
from pathlib import Path
from typing import Tuple, Optional
import torchvision.transforms as transforms

# 配置日志
logger = logging.getLogger(__name__)


class ModelManager:
    """模型管理器类，负责模型的下载、加载和配置"""
    
    def __init__(self, model_dir: str = "models"):
        """
        初始化模型管理器
        
        参数:
            model_dir: 模型保存目录，默认为项目根目录下的 models 文件夹
        """
        self.model_dir = Path(model_dir)
        self.device = self._get_device()
        self._ensure_model_dir()
        
    def _ensure_model_dir(self):
        """确保模型目录存在"""
        self.model_dir.mkdir(parents=True, exist_ok=True)
        logger.info(f"模型目录已确认：{self.model_dir.absolute()}")
    
    def _get_device(self) -> torch.device:
        """
        获取可用的计算设备（优先 GPU）
        
        返回:
            torch.device: 计算设备对象
        """
        if torch.cuda.is_available():
            device = torch.device("cuda")
            gpu_name = torch.cuda.get_device_name(0)
            logger.info(f"使用 GPU 加速：{gpu_name}")
        else:
            device = torch.device("cpu")
            logger.warning("未检测到 GPU，使用 CPU 运行")
        return device
    
    def load_clip_model(self, model_name: str = "ViT-B/32") -> Tuple[torch.nn.Module, transforms.Compose]:
        """
        加载 CLIP 模型
        
        参数:
            model_name: CLIP 模型名称，默认为"ViT-B/32"
            
        返回:
            tuple: (CLIP 模型对象，预处理变换)
            
        异常:
            RuntimeError: 模型加载失败时抛出
        """
        try:
            import clip
            logger.info(f"正在加载 CLIP 模型：{model_name}")
            
            # 加载模型
            model, preprocess = clip.load(model_name, device=self.device, download_root=str(self.model_dir))
            model.eval()
            
            logger.info(f"CLIP 模型加载成功：{model_name}")
            return model, preprocess
            
        except ImportError:
            logger.error("未安装 openai-clip 库，请使用 pip install openai-clip 安装")
            raise
        except Exception as e:
            logger.error(f"CLIP 模型加载失败：{str(e)}")
            raise
    
    def load_dino_model(self, model_name: str = "dino_vits16") -> Tuple[torch.nn.Module, transforms.Compose]:
        """
        加载 DINO 模型
        
        参数:
            model_name: DINO 模型名称，默认为"dino_vits16"
            
        返回:
            tuple: (DINO 模型对象，预处理变换)
            
        异常:
            RuntimeError: 模型加载失败时抛出
        """
        try:
            logger.info(f"正在加载 DINO 模型：{model_name}")
            
            # 从 torch hub 加载 DINO 模型
            model = torch.hub.load('facebookresearch/dino:main', model_name, cache_dir=str(self.model_dir))
            model.to(self.device)
            model.eval()
            
            # 定义预处理
            preprocess = transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
            ])
            
            logger.info(f"DINO 模型加载成功：{model_name}")
            return model, preprocess
            
        except Exception as e:
            logger.error(f"DINO 模型加载失败：{str(e)}")
            raise
    
    def get_clip_preprocess(self, image_size: int = 512) -> transforms.Compose:
        """
        获取 CLIP 模型的预处理变换
        
        参数:
            image_size: 输入图像尺寸，默认为 512
            
        返回:
            transforms.Compose: 预处理变换
        """
        return transforms.Compose([
            transforms.Resize((image_size, image_size), interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.ToTensor(),
            transforms.Normalize((0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)),
        ])
    
    def get_dino_preprocess(self, image_size: int = 512) -> transforms.Compose:
        """
        获取 DINO 模型的预处理变换
        
        参数:
            image_size: 输入图像尺寸，默认为 512
            
        返回:
            transforms.Compose: 预处理变换
        """
        return transforms.Compose([
            transforms.Resize((image_size, image_size), interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.ToTensor(),
            transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
        ])

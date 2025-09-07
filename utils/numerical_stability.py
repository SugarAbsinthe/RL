import torch
import numpy as np
import logging
from typing import Union, Tuple, Optional

class NumericalStabilityManager:
    """
    数值稳定性管理器
    
    提供统一的数值稳定性处理方法，包括：
    - 概率分布归一化
    - 梯度裁剪
    - 数值边界检查
    - 异常值处理
    """
    
    def __init__(self, eps: float = 1e-8, clip_norm: float = 1.0):
        self.eps = eps
        self.clip_norm = clip_norm
        self.logger = logging.getLogger(__name__)
    
    def normalize_probability(self, probs: torch.Tensor, dim: int = -1) -> torch.Tensor:
        """
        安全的概率分布归一化（根据修改建议.txt优化）
        
        参数:
            probs: 概率张量
            dim: 归一化维度
            
        返回:
            归一化后的概率分布
        """
        # 检查输入概率的有效性
        if torch.isnan(probs).any() or torch.isinf(probs).any():
            self.logger.warning("Invalid probabilities detected (NaN/Inf)")
            # 返回均匀分布
            batch_size = probs.shape[0]
            action_dim = probs.shape[1] if len(probs.shape) > 1 else 1
            return torch.ones(batch_size, action_dim, device=probs.device) / action_dim
        
        # 替换NaN和无穷大值（根据修改建议.txt）
        probs = torch.nan_to_num(probs, nan=self.eps, posinf=1.0, neginf=0.0)
        
        # 确保非负
        probs = torch.clamp(probs, min=0.0)
        
        # 归一化（根据修改建议.txt，检查分母是否过小）
        probs_sum = torch.sum(probs, dim=dim, keepdim=True)
        probs_sum = torch.clamp(probs_sum, min=self.eps)  # 防止除以0
        
        # 归一化概率
        probs = probs / probs_sum
        
        # 确保概率和为1（数值稳定性处理）
        probs = probs / torch.sum(probs, dim=dim, keepdim=True)
        
        return probs
    
    def safe_beta_params(self, alpha: torch.Tensor, beta: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        安全的Beta分布参数处理（根据修改建议.txt优化）
        
        参数:
            alpha: Alpha参数
            beta: Beta参数
            
        返回:
            处理后的alpha和beta参数
        """
        # 检查输入参数的有效性
        if torch.isnan(alpha).any() or torch.isinf(alpha).any() or torch.isnan(beta).any() or torch.isinf(beta).any():
            self.logger.warning("Invalid Beta distribution parameters detected (NaN/Inf)")
            # 返回安全的默认值
            batch_size = alpha.shape[0]
            action_dim = alpha.shape[1] if len(alpha.shape) > 1 else 1
            alpha = torch.ones(batch_size, action_dim, device=alpha.device)
            beta = torch.ones(batch_size, action_dim, device=beta.device)
            return alpha, beta
        
        # 确保参数大于0（根据修改建议.txt，使用Softplus后仍需检查）
        alpha = torch.clamp(alpha, min=self.eps)
        beta = torch.clamp(beta, min=self.eps)
        
        # 防止参数过大导致的数值问题（根据修改建议.txt）
        alpha = torch.clamp(alpha, max=100.0)
        beta = torch.clamp(beta, max=100.0)
        
        return alpha, beta
    
    def safe_log(self, x: torch.Tensor) -> torch.Tensor:
        """
        安全的对数计算
        
        参数:
            x: 输入张量
            
        返回:
            log(x)的结果
        """
        x = torch.clamp(x, min=self.eps)
        return torch.log(x)
    
    def clip_gradients(self, model: torch.nn.Module, max_norm: Optional[float] = None) -> None:
        """
        梯度裁剪
        
        参数:
            model: 要裁剪的模型
            max_norm: 最大梯度范数
        """
        if max_norm is None:
            max_norm = self.clip_norm
        
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm)
    
    def check_tensor_stats(self, tensor: torch.Tensor, name: str = "tensor") -> dict:
        """
        检查张量统计信息
        
        参数:
            tensor: 要检查的张量
            name: 张量名称
            
        返回:
            统计信息字典
        """
        if torch.isnan(tensor).any():
            self.logger.warning(f"NaN detected in {name}")
        
        if torch.isinf(tensor).any():
            self.logger.warning(f"Inf detected in {name}")
        
        stats = {
            'mean': float(torch.mean(tensor).item()),
            'std': float(torch.std(tensor).item()),
            'min': float(torch.min(tensor).item()),
            'max': float(torch.max(tensor).item()),
            'nan_count': int(torch.isnan(tensor).sum().item()),
            'inf_count': int(torch.isinf(tensor).sum().item())
        }
        
        return stats
    
    def safe_softmax(self, x: torch.Tensor, dim: int = -1) -> torch.Tensor:
        """
        安全的softmax计算
        
        参数:
            x: 输入张量
            dim: softmax维度
            
        返回:
            softmax结果
        """
        # 数值稳定性处理：减去最大值
        x_max = torch.max(x, dim=dim, keepdim=True)[0]
        x_stable = x - x_max
        
        return torch.softmax(x_stable, dim=dim)
    
    def safe_divide(self, numerator: torch.Tensor, denominator: torch.Tensor) -> torch.Tensor:
        """
        安全的除法运算
        
        参数:
            numerator: 分子
            denominator: 分母
            
        返回:
            除法结果
        """
        denominator = torch.clamp(denominator, min=self.eps)
        return numerator / denominator
    
    def validate_action_probs(self, probs: torch.Tensor) -> bool:
        """
        验证动作概率分布的有效性
        
        参数:
            probs: 动作概率分布
            
        返回:
            是否有效
        """
        # 检查是否为NaN或无穷大
        if torch.isnan(probs).any() or torch.isinf(probs).any():
            return False
        
        # 检查是否在[0,1]范围内
        if (probs < 0).any() or (probs > 1).any():
            return False
        
        # 检查是否归一化
        probs_sum = torch.sum(probs, dim=-1)
        if not torch.allclose(probs_sum, torch.ones_like(probs_sum), atol=1e-6):
            return False
        
        return True
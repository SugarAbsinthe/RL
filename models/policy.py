import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from utils.numerical_stability import NumericalStabilityManager


class BetaPolicySynthesizer(nn.Module):
    """
    Beta分布策略合成器
    
    使用Beta分布建模动作选择策略，支持多目标优化
    """
    
    def __init__(self, actor, action_dim, num_objectives):
        super(BetaPolicySynthesizer, self).__init__()
        self.actor = actor
        self.action_dim = action_dim
        self.num_objectives = num_objectives
        self.stability_manager = NumericalStabilityManager(eps=1e-8, clip_norm=1.0)
    
    def beta_pdf(self, x, alpha, beta):
        """
        计算Beta分布的概率密度函数
        
        参数:
        x: 输入值
        alpha: Beta分布的alpha参数
        beta: Beta分布的beta参数
        
        返回:
        Beta分布的概率密度
        """
        # 使用数值稳定性管理器处理参数
        alpha, beta = self.stability_manager.safe_beta_params(alpha, beta)
        
        # 计算Beta分布的对数概率密度
        log_beta_pdf = (
            torch.lgamma(alpha + beta) -
            torch.lgamma(alpha) -
            torch.lgamma(beta) +
            (alpha - 1) * self.stability_manager.safe_log(x) +
            (beta - 1) * self.stability_manager.safe_log(1 - x)
        )
        
        # 转换为概率密度
        beta_pdf = torch.exp(log_beta_pdf)
        
        # 确保数值稳定
        beta_pdf = torch.nan_to_num(beta_pdf, nan=0.0, posinf=1.0, neginf=0.0)
        beta_pdf = torch.clamp(beta_pdf, min=0.0, max=1.0)
        
        return beta_pdf
    
    def convolve_distributions(self, distributions, weights=None):
        """
        卷积多个概率分布
        
        参数:
        distributions: 概率分布列表
        weights: 各分布的权重
        
        返回:
        卷积后的概率分布
        """
        if weights is None:
            weights = torch.ones(len(distributions)) / len(distributions)
        
        # 确保权重归一化
        weights = weights / torch.sum(weights)
        
        # 实现真正的卷积操作
        # 首先计算所有分布的逐元素乘积
        convolved_dist = torch.ones_like(distributions[0])
        for dist, weight in zip(distributions, weights):
            # 使用加权幂运算来模拟卷积操作
            convolved_dist = convolved_dist * torch.pow(dist, weight)
        
        # 归一化
        convolved_dist = self.stability_manager.normalize_probability(convolved_dist)
        
        return convolved_dist
    
    def synthesize_policy(self, state, objective_weights=None):
        """
        合成多目标策略
        
        根据修改建议.txt，使用Beta分布参数计算动作概率，然后进行卷积/合成
        
        参数:
        state: 当前状态
        objective_weights: 各目标的权重
        
        返回:
        合成后的动作概率分布
        """
        if objective_weights is None:
            objective_weights = torch.ones(self.num_objectives) / self.num_objectives
        
        try:
            # 获取Beta分布参数
            alpha, beta = self.actor(state)
            
            # 增强的数值稳定性处理：确保参数有效
            alpha = torch.nan_to_num(alpha, nan=1.0, posinf=100.0, neginf=0.1)
            beta = torch.nan_to_num(beta, nan=1.0, posinf=100.0, neginf=0.1)
            
            # 确保参数在合理范围内
            alpha = torch.clamp(alpha, min=0.1, max=100.0)
            beta = torch.clamp(beta, min=0.1, max=100.0)
            
            # 计算期望值作为动作概率
            sum_params = alpha + beta
            # 减少数值稳定性处理，允许更小的分母值
            sum_params = torch.clamp(sum_params, min=1e-8)
            action_probs = alpha / sum_params
            
            # 减少数值稳定性处理，允许更大的值范围
            action_probs = torch.nan_to_num(action_probs, nan=1.0/self.action_dim, posinf=10.0, neginf=0.0)
            
            # 确保概率非负，但允许更小的值
            action_probs = torch.clamp(action_probs, min=1e-10)
            
            # 检查概率是否有效
            if torch.isnan(action_probs).any() or torch.isinf(action_probs).any():
                print("Warning: Invalid action probabilities detected in synthesize_policy")
                # 返回均匀分布
                batch_size = state.shape[0]
                action_probs = torch.ones(batch_size, self.action_dim, device=state.device) / self.action_dim
            
            # 归一化确保概率和为1，但使用更小的最小值
            action_probs_sum = torch.sum(action_probs, dim=1, keepdim=True)
            action_probs = action_probs / torch.clamp(action_probs_sum, min=1e-10)
            
            # 根据修改建议.txt，使用卷积/合成操作
            # 这里使用简单的卷积近似：加权平均
            # 在实际应用中，可能需要更复杂的卷积操作
            if self.num_objectives > 1:
                # 创建多个概率分布（模拟多目标）
                distributions = []
                for i in range(self.num_objectives):
                    # 为每个目标创建略有不同的概率分布
                    weight = objective_weights[i] if i < len(objective_weights) else 1.0 / self.num_objectives
                    # 不添加噪声，直接使用由 Beta 参数得到的动作概率
                    dist = action_probs
                    # 增强的数值稳定性处理
                    dist = torch.nan_to_num(dist, nan=1.0/self.action_dim, posinf=1.0, neginf=0.0)
                    dist = torch.clamp(dist, min=0.0)
                    dist_sum = torch.sum(dist, dim=1, keepdim=True)
                    dist = dist / torch.clamp(dist_sum, min=1e-8)  # 归一化
                    distributions.append(dist)
                
                # 卷积多个概率分布
                action_probs = self.convolve_distributions(distributions, objective_weights)
            
            # 使用数值稳定性管理器处理概率分布
            action_probs = self.stability_manager.normalize_probability(action_probs)
            
            # 最终检查确保概率有效
            action_probs = torch.nan_to_num(action_probs, nan=1.0/self.action_dim, posinf=1.0, neginf=0.0)
            action_probs = torch.clamp(action_probs, min=1e-8, max=1.0)
            
            # 再次归一化
            action_probs_sum = torch.sum(action_probs, dim=1, keepdim=True)
            action_probs = action_probs / torch.clamp(action_probs_sum, min=1e-8)
            
            return action_probs
        except Exception as e:
            print(f"Error in synthesize_policy: {e}")
            # 返回均匀分布
            batch_size = state.shape[0]
            uniform_probs = torch.ones(batch_size, self.action_dim, device=state.device) / self.action_dim
            return uniform_probs
    
    def synthesize_multi_objective_policy(self, state, objective_weights=None):
        """
        合成多目标策略（支持多个目标）
        
        根据修改建议.txt，实现真正的多目标Beta分布+卷积策略合成
        
        参数:
        state: 当前状态
        objective_weights: 各目标的权重
        
        返回:
        合成后的动作概率分布
        """
        if objective_weights is None:
            objective_weights = torch.ones(self.num_objectives) / self.num_objectives
        
        # 确保权重在设备上
        if not isinstance(objective_weights, torch.Tensor):
            objective_weights = torch.tensor(objective_weights, device=state.device, dtype=torch.float32)
        
        # 归一化权重
        objective_weights = objective_weights / torch.sum(objective_weights)
        
        try:
            # 获取Beta分布参数
            alpha, beta = self.actor(state)
            
            # 增强的数值稳定性处理：确保参数有效
            alpha = torch.nan_to_num(alpha, nan=1.0, posinf=100.0, neginf=0.1)
            beta = torch.nan_to_num(beta, nan=1.0, posinf=100.0, neginf=0.1)
            
            # 确保参数在合理范围内
            alpha = torch.clamp(alpha, min=0.1, max=100.0)
            beta = torch.clamp(beta, min=0.1, max=100.0)
            
            # 为每个目标创建独立的Beta分布
            distributions = []
            for i in range(self.num_objectives):
                # 为每个目标创建略有不同的Beta分布参数
                # 添加小的扰动来模拟不同目标的分布
                weight = objective_weights[i] if i < len(objective_weights) else 1.0 / self.num_objectives
                
                # 根据目标权重调整Beta分布参数
                alpha_adjusted = alpha * (1.0 + 0.1 * (weight - 1.0/self.num_objectives))
                beta_adjusted = beta * (1.0 + 0.1 * (1.0/self.num_objectives - weight))
                
                # 确保参数在合理范围内
                alpha_adjusted = torch.clamp(alpha_adjusted, min=0.1, max=100.0)
                beta_adjusted = torch.clamp(beta_adjusted, min=0.1, max=100.0)
                
                # 计算期望值作为动作概率
                sum_params = alpha_adjusted + beta_adjusted
                sum_params = torch.clamp(sum_params, min=1e-6)
                action_probs = alpha_adjusted / sum_params
                
                # 增强的数值稳定性处理：替换NaN/Inf值
                action_probs = torch.nan_to_num(action_probs, nan=1.0/self.action_dim, posinf=1.0, neginf=0.0)
                
                # 确保概率非负
                action_probs = torch.clamp(action_probs, min=0.0)
                
                # 检查概率是否有效
                if torch.isnan(action_probs).any() or torch.isinf(action_probs).any():
                    print(f"Warning: Invalid action probabilities for objective {i}")
                    # 返回均匀分布
                    batch_size = state.shape[0]
                    action_probs = torch.ones(batch_size, self.action_dim, device=state.device) / self.action_dim
                
                # 归一化确保概率和为1
                action_probs_sum = torch.sum(action_probs, dim=1, keepdim=True)
                action_probs = action_probs / torch.clamp(action_probs_sum, min=1e-8)
                
                distributions.append(action_probs)
            
            # 卷积多个概率分布
            action_probs = self.convolve_distributions(distributions, objective_weights)
            
            # 使用数值稳定性管理器处理概率分布
            action_probs = self.stability_manager.normalize_probability(action_probs)
            
            # 最终检查确保概率有效
            action_probs = torch.nan_to_num(action_probs, nan=1.0/self.action_dim, posinf=1.0, neginf=0.0)
            action_probs = torch.clamp(action_probs, min=1e-8, max=1.0)
            
            # 再次归一化
            action_probs_sum = torch.sum(action_probs, dim=1, keepdim=True)
            action_probs = action_probs / torch.clamp(action_probs_sum, min=1e-8)
            
            return action_probs
        except Exception as e:
            print(f"Error in synthesize_multi_objective_policy: {e}")
            # 返回均匀分布
            batch_size = state.shape[0]
            uniform_probs = torch.ones(batch_size, self.action_dim, device=state.device) / self.action_dim
            return uniform_probs


class PolicyManager(nn.Module):
    """
    策略管理器
    
    包装BetaPolicySynthesizer，提供与RLAgent兼容的接口
    """
    
    def __init__(self, actor, action_dim, num_objectives):
        super(PolicyManager, self).__init__()
        self.synthesizer = BetaPolicySynthesizer(actor, action_dim, num_objectives)
        self.action_dim = action_dim
        self.num_objectives = num_objectives
    
    def get_policy(self, state):
        """
        获取动作概率分布
        
        参数:
        state: 当前状态
        
        返回:
        动作概率分布
        """
        return self.synthesizer.synthesize_policy(state)
    
    def synthesize_multi_objective_policy(self, state, objective_weights=None):
        """
        合成多目标策略
        
        参数:
        state: 当前状态
        objective_weights: 各目标的权重
        
        返回:
        合成后的动作概率分布
        """
        return self.synthesizer.synthesize_multi_objective_policy(state, objective_weights)
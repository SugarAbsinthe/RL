import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from utils.numerical_stability import NumericalStabilityManager


class BetaActor(nn.Module):
    """
    Beta分布Actor网络 (PyTorch实现) - 优化版本
    
    使用Beta分布建模动作选择策略，每个动作对应一个Beta分布
    适用于边缘计算任务卸载决策问题
    
    Beta分布参数化:
    - α: Beta分布的第一个形状参数
    - β: Beta分布的第二个形状参数
    - 期望值: μ = α / (α + β)
    - 方差: σ² = αβ / ((α + β)²(α + β + 1))
    
    论文引用:
    "A Multi-Objective Reinforcement Learning Approach for Task Offloading
    in Edge Computing Environments" (公式15)
    """
    
    def __init__(self, state_dim=47, action_dim=11, hidden_dim=32):
        """
        初始化BetaActor网络
        
        参数:
        state_dim: 状态空间维度 (配置文件设置为47维)
        action_dim: 动作空间维度 (配置文件设置为11个边缘服务器)
        hidden_dim: 隐藏层维度
        """
        super(BetaActor, self).__init__()
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.hidden_dim = hidden_dim
        
        # 共享特征提取层
        self.feature_layer = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),  # 添加dropout防止过拟合
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU()
        )
        
        # 多目标独立输出层
        # 每个动作有两个输出：alpha和beta参数
        self.alpha_layer = nn.Sequential(
            nn.Linear(hidden_dim, action_dim),
            nn.Softplus()  # 确保alpha参数为正
        )
        
        self.beta_layer = nn.Sequential(
            nn.Linear(hidden_dim, action_dim),
            nn.Softplus()  # 确保beta参数为正
        )
        
        # 初始化数值稳定性管理器
        self.stability_manager = NumericalStabilityManager(
            eps=1e-8,
            clip_norm=1.0
        )
        
        # 参数初始化
        self._initialize_weights()
        
        print(f"BetaActor initialized: state_dim={state_dim}, action_dim={action_dim}")
    
    def _initialize_weights(self):
        """初始化网络权重"""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                # 使用Xavier初始化
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
    
    def forward(self, state):
        """
        前向传播，计算Beta分布参数
        
        参数:
        state: 输入状态 [batch_size, state_dim]
        
        返回:
        alpha: Beta分布alpha参数 [batch_size, action_dim]
        beta: Beta分布beta参数 [batch_size, action_dim]
        """
        try:
            # 检查输入状态的有效性
            if torch.isnan(state).any() or torch.isinf(state).any():
                print("Warning: Invalid state detected in BetaActor forward")
                # 返回安全的默认值
                batch_size = state.shape[0]
                default_alpha = torch.ones(batch_size, self.action_dim, device=state.device) * 2.0
                default_beta = torch.ones(batch_size, self.action_dim, device=state.device) * 2.0
                return default_alpha, default_beta
            
            # 特征提取
            features = self.feature_layer(state)
            
            # 检查特征是否有效
            if torch.isnan(features).any() or torch.isinf(features).any():
                print("Warning: Invalid features detected in BetaActor forward")
                # 返回安全的默认值
                batch_size = state.shape[0]
                default_alpha = torch.ones(batch_size, self.action_dim, device=state.device) * 2.0
                default_beta = torch.ones(batch_size, self.action_dim, device=state.device) * 2.0
                return default_alpha, default_beta
            
            # 计算Beta分布参数
            alpha_params = self.alpha_layer(features)
            beta_params = self.beta_layer(features)
            
            # 检查参数是否有效
            if torch.isnan(alpha_params).any() or torch.isinf(alpha_params).any() or \
               torch.isnan(beta_params).any() or torch.isinf(beta_params).any():
                print("Warning: Invalid parameters detected in BetaActor forward")
                # 返回安全的默认值
                batch_size = state.shape[0]
                default_alpha = torch.ones(batch_size, self.action_dim, device=state.device) * 2.0
                default_beta = torch.ones(batch_size, self.action_dim, device=state.device) * 2.0
                return default_alpha, default_beta
            
            # 使用softplus确保参数为正
            alpha = F.softplus(alpha_params) + 1.0  # 添加偏移确保大于1
            beta = F.softplus(beta_params) + 1.0   # 添加偏移确保大于1
            
            # 检查最终参数是否有效
            if torch.isnan(alpha).any() or torch.isinf(alpha).any() or torch.isnan(beta).any() or torch.isinf(beta).any():
                print("Warning: Invalid final parameters detected in BetaActor forward")
                # 返回安全的默认值
                batch_size = state.shape[0]
                default_alpha = torch.ones(batch_size, self.action_dim, device=state.device) * 2.0
                default_beta = torch.ones(batch_size, self.action_dim, device=state.device) * 2.0
                return default_alpha, default_beta
            
            # 限制参数范围以增强数值稳定性，但保持足够大的范围以支持策略探索
            alpha = torch.clamp(alpha, min=1.0, max=100.0)  # 增加最大值限制以支持策略探索
            beta = torch.clamp(beta, min=1.0, max=100.0)   # 增加最大值限制以支持策略探索
            
            # 确保alpha和beta在合理范围内
            alpha = torch.nan_to_num(alpha, nan=2.0, posinf=5.0, neginf=1.0)
            beta = torch.nan_to_num(beta, nan=2.0, posinf=5.0, neginf=1.0)
            
            return alpha, beta
        except Exception as e:
            print(f"Error in BetaActor forward: {e}")
            # 返回安全的默认值
            batch_size = state.shape[0]
            default_alpha = torch.ones(batch_size, self.action_dim, device=state.device) * 2.0
            default_beta = torch.ones(batch_size, self.action_dim, device=state.device) * 2.0
            return default_alpha, default_beta
    
    def get_action_probs(self, state):
        """
        获取动作概率分布 (论文公式15)
        
        根据修改建议.txt，使用Softmax作为最终输出层
        
        参数:
        state: 输入状态 [batch_size, state_dim]
        
        返回:
        action_probs: 动作概率分布 [batch_size, action_dim]
        """
        try:
            # 获取Beta分布参数
            alpha, beta = self.forward(state)
            
            # 计算期望值作为动作概率
            # μ = α / (α + β)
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
                print("Warning: Invalid action probabilities detected in get_action_probs")
                # 返回均匀分布
                batch_size = state.shape[0]
                action_probs = torch.ones(batch_size, self.action_dim, device=state.device) / self.action_dim
            
            # 归一化确保概率和为1，但使用更小的阈值
            action_probs_sum = torch.sum(action_probs, dim=1, keepdim=True)
            action_probs = action_probs / torch.clamp(action_probs_sum, min=1e-10)
            
            # 根据修改建议.txt，使用带有温度参数的Softmax作为最终输出层
            temperature = 2.0  # 增加温度参数以平滑概率分布
            action_probs = F.softmax(action_probs / temperature, dim=1)
            
            # 最终检查确保概率有效，但允许更小的值
            action_probs = torch.nan_to_num(action_probs, nan=1.0/self.action_dim, posinf=1.0, neginf=0.0)
            action_probs = torch.clamp(action_probs, min=1e-10, max=1.0)
            
            # 再次归一化，使用更小的阈值
            action_probs_sum = torch.sum(action_probs, dim=1, keepdim=True)
            action_probs = action_probs / torch.clamp(action_probs_sum, min=1e-10)
            
            return action_probs
        except Exception as e:
            print(f"Error in get_action_probs: {e}")
            # 返回均匀分布
            batch_size = state.shape[0]
            uniform_probs = torch.ones(batch_size, self.action_dim, device=state.device) / self.action_dim
            return uniform_probs
    
    def sample_action(self, state, deterministic=False):
        """
        采样动作
        
        参数:
        state: 输入状态 [batch_size, state_dim]
        deterministic: 是否确定性选择（选择最大概率动作）
        
        返回:
        actions: 采样的动作 [batch_size]
        action_probs: 动作概率分布 [batch_size, action_dim]
        """
        try:
            # 获取动作概率
            action_probs = self.get_action_probs(state)
            
            if deterministic:
                # 确定性选择：选择概率最大的动作
                actions = torch.argmax(action_probs, dim=1)
            else:
                # 随机采样：从概率分布中采样
                actions = torch.multinomial(action_probs, 1).squeeze(1)
            
            return actions, action_probs
        except Exception as e:
            print(f"Error in sample_action: {e}")
            # 返回默认动作
            batch_size = state.shape[0]
            default_actions = torch.zeros(batch_size, dtype=torch.long, device=state.device)
            uniform_probs = torch.ones(batch_size, self.action_dim, device=state.device) / self.action_dim
            return default_actions, uniform_probs
    
    def get_distribution_params(self, state):
        """
        获取Beta分布参数（用于调试和分析）
        
        参数:
        state: 输入状态 [batch_size, state_dim]
        
        返回:
        alpha: Beta分布alpha参数 [batch_size, action_dim]
        beta: Beta分布beta参数 [batch_size, action_dim]
        mean: 分布期望值 [batch_size, action_dim]
        variance: 分布方差 [batch_size, action_dim]
        """
        try:
            # 获取Beta分布参数
            alpha, beta = self.forward(state)
            
            # 计算统计量
            sum_params = alpha + beta
            mean = alpha / sum_params
            variance = (alpha * beta) / (sum_params * sum_params * (sum_params + 1))
            
            return alpha, beta, mean, variance
        except Exception as e:
            print(f"Error in get_distribution_params: {e}")
            # 返回安全的默认值
            batch_size = state.shape[0]
            default_alpha = torch.ones(batch_size, self.action_dim, device=state.device)
            default_beta = torch.ones(batch_size, self.action_dim, device=state.device)
            default_mean = torch.ones(batch_size, self.action_dim, device=state.device) * 0.5
            default_variance = torch.ones(batch_size, self.action_dim, device=state.device) * 0.083  # Beta(1,1)的方差
            return default_alpha, default_beta, default_mean, default_variance
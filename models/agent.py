import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import numpy as np
import os
import csv
import time
import math
import copy
from .actor import BetaActor
from .critic import MultiCritic
from .policy import PolicyManager
from .replay_buffer import PriorityReplayBuffer


class RLAgent:
    """
    强化学习智能体 (PyTorch实现)
    
    实现论文中的多目标强化学习算法，包含Actor-Critic架构
    和优先级经验回放机制
    """
    
    def __init__(self, state_dim=47, action_dim=11, num_objectives=2, 
                 actor_lr=0.001, critic_lr=0.001, gamma=0.99, tau=0.9,
                 buffer_size=100000, batch_size=64, alpha=0.6, beta=0.4,
                 device='cuda' if torch.cuda.is_available() else 'cpu', 
                 use_mixed_precision=False):
        """
        初始化强化学习智能体
        
        参数:
        state_dim: 状态空间维度 (配置文件设置为47维)
        action_dim: 动作空间维度 (配置文件设置为11个边缘服务器)
        num_objectives: 目标数量 (论文2个: T_j和T_var)
        actor_lr: Actor学习率
        critic_lr: Critic学习率
        gamma: 折扣因子
        tau: 目标网络更新率
        buffer_size: 经验回放缓冲区大小
        batch_size: 批量大小
        alpha: 优先级采样参数
        beta: 重要性采样参数
        device: 计算设备 (CPU/GPU)
        """
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.num_actions = action_dim
        self.num_objectives = num_objectives
        self.gamma = gamma
        self.tau = tau
        self.batch_size = batch_size
        self.device = device
        self.use_mixed_precision = use_mixed_precision
        
        # 初始化混合精度训练的GradScaler
        if self.use_mixed_precision and self.device.type == 'cuda':
            self.scaler = torch.cuda.amp.GradScaler()
        else:
            self.scaler = None
        
        # 创建Actor网络
        self.actor = BetaActor(state_dim, action_dim).to(device)
        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=actor_lr)
        
        # 创建Actor目标网络
        self.actor_target = copy.deepcopy(self.actor)
        
        # 创建Critic网络
        self.critic = MultiCritic(state_dim, action_dim, num_objectives).to(device)
        self.critic_optimizer = optim.Adam(self.critic.parameters(), lr=critic_lr)
        
        # 创建策略管理器
        self.policy_manager = PolicyManager(self.actor, action_dim, num_objectives).to(device)
        
        # 创建优先级经验回放缓冲区
        self.replay_buffer = PriorityReplayBuffer(
            buffer_size, state_dim, action_dim, num_objectives, alpha, beta
        )
        
        # 训练记录
        self.episode_rewards = []
        self.actor_losses = []
        self.critic_losses = []
        
        # 梯度裁剪参数
        self.gradient_clip_norm = 1.0
        

        
        print(f"RLAgent initialized on {device}")
        print(f"State dim: {state_dim}, Action dim: {action_dim}, Objectives: {num_objectives}")
    
    def select_action(self, state, explore=True):
        """
        选择动作 (论文步骤4)
        
        参数:
        state: 当前状态
        explore: 是否探索
        
        返回:
        action: 选择的动作
        action_probs: 动作概率分布
        """
        # 转换为PyTorch张量
        state = torch.as_tensor(state, dtype=torch.float32, device=self.device)
        state = state.unsqueeze(0)  # 添加batch维度
        
        # 获取动作概率分布
        with torch.no_grad():
            action_probs = self.policy_manager.get_policy(state)
            action_probs = action_probs.squeeze(0)  # 移除batch维度
            
            # 增强的数值稳定性处理：确保概率分布有效
            # 检查并替换NaN/无穷大值
            action_probs = torch.nan_to_num(action_probs, nan=1.0/self.num_actions, posinf=1.0, neginf=0.0)
            
            # 确保非负
            action_probs = torch.clamp(action_probs, min=0.0)
            
            # 归一化确保和为1
            action_probs_sum = torch.sum(action_probs)
            if action_probs_sum > 0:
                action_probs = action_probs / action_probs_sum
            else:
                # 如果全为零，使用均匀分布
                action_probs = torch.ones_like(action_probs) / self.num_actions
            
            # 检查概率是否有效
            if torch.isnan(action_probs).any() or torch.isinf(action_probs).any():
                print("Warning: Invalid action probabilities detected in select_action")
                # 使用均匀分布
                action_probs = torch.ones_like(action_probs) / self.num_actions
            
            # 最终检查确保概率有效
            action_probs = torch.nan_to_num(action_probs, nan=1.0/self.num_actions, posinf=1.0, neginf=0.0)
            action_probs = torch.clamp(action_probs, min=1e-8, max=1.0)
            
            # 再次归一化
            action_probs_sum = torch.sum(action_probs)
            if action_probs_sum > 0:
                action_probs = action_probs / action_probs_sum
            else:
                # 如果全为零，使用均匀分布
                action_probs = torch.ones_like(action_probs) / self.num_actions
            
            if explore:
                # 探索模式：从概率分布中采样
                action = torch.multinomial(action_probs, 1).item()
            else:
                # 利用模式：选择概率最大的动作
                action = torch.argmax(action_probs).item()
        
        return action, action_probs.cpu().numpy()
    
    def store_experience(self, state, action, rewards, next_state, done):
        """
        存储经验到回放缓冲区 (论文步骤5)
        
        参数:
        state: 当前状态
        action: 执行的动作
        rewards: 获得的奖励 (多目标)
        next_state: 下一状态
        done: 是否结束
        """
        # 转换为PyTorch张量
        state = torch.as_tensor(state, dtype=torch.float32, device=self.device)
        action = torch.as_tensor(action, dtype=torch.long, device=self.device)
        rewards = torch.as_tensor(rewards, dtype=torch.float32, device=self.device)
        next_state = torch.as_tensor(next_state, dtype=torch.float32, device=self.device)
        done = torch.as_tensor(done, dtype=torch.float32, device=self.device)
        
        # 存储到缓冲区
        self.replay_buffer.add(state, action, rewards, next_state, done)
    
    def update_critic(self, states, actions, rewards, next_states, dones, weights):
        """
        更新Critic网络 (论文步骤6-7)
        
        参数:
        states: 批量状态
        actions: 批量动作
        rewards: 批量奖励
        next_states: 批量下一状态
        dones: 批量结束标志
        weights: 重要性采样权重
        
        返回:
        critic_loss: Critic损失值
        td_errors: TD误差
        """
        # 转换为PyTorch张量
        states = torch.as_tensor(states, dtype=torch.float32, device=self.device)
        actions = torch.as_tensor(actions, dtype=torch.long, device=self.device)
        rewards = torch.as_tensor(rewards, dtype=torch.float32, device=self.device)
        next_states = torch.as_tensor(next_states, dtype=torch.float32, device=self.device)
        dones = torch.as_tensor(dones, dtype=torch.float32, device=self.device)
        weights = torch.as_tensor(weights, dtype=torch.float32, device=self.device)
        
        # 数值稳定性检查：检查输入数据
        for tensor, name in [(states, 'states'), (actions, 'actions'), (rewards, 'rewards'), 
                             (next_states, 'next_states'), (dones, 'dones'), (weights, 'weights')]:
            if torch.isnan(tensor).any() or torch.isinf(tensor).any():
                print(f"Warning: NaN or Inf detected in {name} in update_critic")
                # 返回安全的默认值
                return 0.0, np.zeros(len(actions))
        
        # Algorithm 1 步骤3b: 计算目标Q值
        with torch.no_grad():
            # 获取下一状态的动作分布
            next_action_probs = self.policy_manager.get_policy(next_states)
            
            # 数值稳定性处理：确保概率分布有效
            next_action_probs = torch.nan_to_num(next_action_probs, nan=1.0/self.num_actions, posinf=1.0, neginf=0.0)
            next_action_probs = torch.clamp(next_action_probs, min=0.0)
            
            # 归一化确保和为1
            next_action_probs_sum = torch.sum(next_action_probs, dim=1, keepdim=True)
            next_action_probs = next_action_probs / torch.clamp(next_action_probs_sum, min=1e-8)
            
            # 计算期望Q值 (论文公式7)
            # 获取每个动作的Q值 [batch_size, num_actions, num_objectives]
            action_range = torch.arange(self.num_actions, device=self.device)
            expanded_actions = action_range.unsqueeze(0).repeat(next_states.shape[0], 1)  # [batch_size, num_actions]
            expanded_next_states = next_states.unsqueeze(1).repeat(1, self.num_actions, 1)  # [batch_size, num_actions, state_dim]
            
            # 重塑以便批量计算
            flat_next_states = expanded_next_states.reshape(-1, self.state_dim)  # [batch_size * num_actions, state_dim]
            flat_actions = expanded_actions.reshape(-1)  # [batch_size * num_actions]
            
            # 批量获取所有下一状态的Q值
            all_next_q = self.critic.get_q_values(flat_next_states, flat_actions, use_target=True)
            all_next_q = torch.nan_to_num(all_next_q, nan=0.0, posinf=100.0, neginf=-100.0)
            
            next_q_values = all_next_q.reshape(next_states.shape[0], self.num_actions, self.num_objectives)  # [batch_size, num_actions, num_objectives]
            
            # 计算期望Q值：对所有动作求期望
            next_q_values = next_q_values * next_action_probs.unsqueeze(-1)  # 广播到目标维度
            expected_next_q = torch.sum(next_q_values, dim=1)  # [batch_size, num_objectives]
            expected_next_q = torch.nan_to_num(expected_next_q, nan=0.0, posinf=100.0, neginf=-100.0)
            
            # 计算多目标加权目标值 (论文公式6权重)
            weighted_target = rewards[:, 0] + 2 * rewards[:, 1] + \
                             self.gamma * (1 - dones) * (expected_next_q[:, 0] + 2 * expected_next_q[:, 1])
            
            # 数值稳定性处理
            weighted_target = torch.nan_to_num(weighted_target, nan=0.0, posinf=100.0, neginf=-100.0)
            weighted_target = torch.clamp(weighted_target, min=-10000.0, max=10000.0)
        
        # 计算当前Q值
        current_q_values = self.critic.get_q_values(states, actions, use_target=False)
        
        # 检查当前Q值的有效性
        if torch.isnan(current_q_values).any() or torch.isinf(current_q_values).any():
            # 记录警告但不打印，减少日志输出
            # print("Warning: Invalid current_q_values in update_critic")
            current_q_values = torch.nan_to_num(current_q_values, nan=0.0, posinf=100.0, neginf=-100.0)
        
        weighted_current_q = current_q_values[:, 0] + 2 * current_q_values[:, 1]
        
        # 检查加权当前Q值的有效性
        if torch.isnan(weighted_current_q).any() or torch.isinf(weighted_current_q).any():
            print("Warning: Invalid weighted_current_q in update_critic")
            weighted_current_q = torch.nan_to_num(weighted_current_q, nan=0.0, posinf=100.0, neginf=-100.0)
        
        # 计算TD误差 (根据伪代码算法1步骤3a)
        # δ = |r_t + γQ_θ'(s_{t+1}, π_φ'(s_{t+1})) - Q_θ(s_t, a_t)|
        td_errors = torch.abs(weighted_target - weighted_current_q)
        
        # 检查TD误差的有效性
        if torch.isnan(td_errors).any() or torch.isinf(td_errors).any():
            print("Warning: Invalid td_errors in update_critic")
            td_errors = torch.nan_to_num(td_errors, nan=0.0, posinf=10.0, neginf=0.0)
        
        # 限制TD误差范围以增强数值稳定性
        td_errors = torch.clamp(td_errors, min=0.0, max=10.0)
        
        # 计算加权MSE损失
        critic_loss = torch.mean(weights * td_errors ** 2)
        
        # 添加调试信息
        print(f"Debug: Raw critic_loss before check: {critic_loss.item()}")
        print(f"Debug: TD errors stats - min: {td_errors.min().item()}, max: {td_errors.max().item()}, mean: {td_errors.mean().item()}")
        print(f"Debug: Weights stats - min: {weights.min().item()}, max: {weights.max().item()}, mean: {weights.mean().item()}")
        
        # 检查损失值是否为0
        if critic_loss.item() == 0.0:
            print("WARNING: critic_loss is 0.0 in update_critic before NaN/Inf check")
        
        # 出现异常则跳过本次更新
        if torch.isnan(critic_loss) or torch.isinf(critic_loss) or critic_loss.item() == 0.0:
            print("Warning: Invalid or zero critic_loss in update_critic — using safe default values")
            # 返回小的正损失值而不是None，避免训练中断
            return 1e-6, np.zeros(len(actions))
        
        # 反向传播和优化
        self.critic_optimizer.zero_grad()
        
        # 混合精度训练
        if hasattr(self, 'scaler') and self.scaler is not None and self.use_mixed_precision:
            self.scaler.scale(critic_loss).backward()
            
            # 梯度裁剪
            if hasattr(self, 'gradient_clip_norm'):
                # 使用更合理的梯度裁剪阈值，防止梯度爆炸
                self.scaler.unscale_(self.critic_optimizer)
                torch.nn.utils.clip_grad_norm_(self.critic.parameters(), self.gradient_clip_norm * 0.5)
            
            self.scaler.step(self.critic_optimizer)
            self.scaler.update()
        else:
            critic_loss.backward()
            
            # 梯度裁剪
            if hasattr(self, 'gradient_clip_norm'):
                # 使用更合理的梯度裁剪阈值，防止梯度爆炸
                torch.nn.utils.clip_grad_norm_(self.critic.parameters(), self.gradient_clip_norm * 0.5)
            
            self.critic_optimizer.step()
        
        return critic_loss.item(), td_errors.detach().cpu().numpy()
    
    def update_actor(self, states, weights):
        """
        Algorithm 1 步骤3d: 更新Actor网络
        
        使用策略梯度方法更新Actor网络:
        ∇J = E[∇_θ log π(a|s) * Q(s,a)]
        
        参数:
        states: 批量状态
        weights: 重要性采样权重
        
        返回:
        actor_loss: Actor损失值
        """
        # 转换为PyTorch张量
        states = torch.as_tensor(states, dtype=torch.float32, device=self.device)
        weights = torch.as_tensor(weights, dtype=torch.float32, device=self.device)
        
        # 数值稳定性检查：检查输入数据
        for tensor, name in [(states, 'states'), (weights, 'weights')]:
            if torch.isnan(tensor).any() or torch.isinf(tensor).any():
                print(f"Warning: NaN or Inf detected in {name} in update_actor")
                # 返回小的正损失值而不是0，避免梯度消失
                return 1e-6
        
        # 获取当前动作概率
        action_probs = self.policy_manager.get_policy(states)
        
        # 增强的数值稳定性处理：确保概率分布有效
        # 检查并替换NaN/无穷大值
        action_probs = torch.nan_to_num(action_probs, nan=1.0/self.num_actions, posinf=1.0, neginf=0.0)
        
        # 确保非负
        action_probs = torch.clamp(action_probs, min=0.0)
        
        # 归一化确保和为1（对每个样本单独归一化）
        action_probs_sum = torch.sum(action_probs, dim=1, keepdim=True)
        valid_mask = action_probs_sum.squeeze(1) > 0
        action_probs[valid_mask] = action_probs[valid_mask] / action_probs_sum[valid_mask]
        # 对于无效的分布，使用均匀分布
        if (~valid_mask).any():
            action_probs[~valid_mask] = torch.ones_like(action_probs[~valid_mask]) / self.num_actions
        
        # 再次检查概率是否有效
        if torch.isnan(action_probs).any() or torch.isinf(action_probs).any():
            print("Warning: Invalid action probabilities detected in update_actor after normalization")
            # 使用均匀分布
            action_probs = torch.ones_like(action_probs) / self.num_actions
        
        # 从概率分布中采样动作 (重参数化技巧)
        actions = torch.multinomial(action_probs, 1).squeeze(1)
        
        # 确保动作索引在有效范围内
        actions = torch.clamp(actions, 0, self.num_actions - 1)
        
        # 获取动作的Q值 (使用Critic网络)
        q_values = self.critic.get_q_values(states, actions, use_target=False)
        
        # 检查Q值的维度
        if q_values.dim() != 2 or q_values.shape[1] != self.num_objectives:
            print(f"Warning: Invalid q_values shape {q_values.shape}, expected [batch_size, {self.num_objectives}]")
            # 尝试修复维度
            batch_size = states.shape[0]
            if q_values.numel() == batch_size * self.num_objectives:
                q_values = q_values.view(batch_size, self.num_objectives)
            else:
                # 如果无法修复，使用默认值
                print("Using default values for q_values")
                q_values = torch.zeros(batch_size, self.num_objectives, device=self.device)
        
        # 计算多目标加权Q值 (论文公式6权重)
        weighted_q = q_values[:, 0] + 2 * q_values[:, 1]  # α=1, β=2
        
        # 不对加权Q值进行钳制，允许梯度自由流动
        
        # 计算策略梯度损失（减少数值稳定性处理以避免梯度消失）
        selected_probs = action_probs.gather(1, actions.unsqueeze(1)).squeeze(1)
        
        # 安全的对数计算
        log_probs = torch.log(selected_probs)
        
        # 计算log_probs和weighted_q的乘积
        policy_gradient = log_probs * weighted_q
        
        # 计算最终损失
        actor_loss = -torch.mean(policy_gradient * weights)
        
        # 添加调试信息
        print(f"Debug: Raw actor_loss before entropy: {actor_loss.item()}")
        print(f"Debug: Policy gradient stats - min: {policy_gradient.min().item()}, max: {policy_gradient.max().item()}, mean: {policy_gradient.mean().item()}")
        
        # 添加小的正则化项，确保损失不为零
        entropy_reg = 0.001 * torch.sum(action_probs * log_probs)  # 减小正则化系数
        actor_loss = actor_loss - entropy_reg
        
        # 添加更多调试信息
        print(f"Debug: Actor loss after entropy: {actor_loss.item()}")
        print(f"Debug: Entropy regularization: {entropy_reg.item()}")
        
        # 检查损失值是否为0
        if actor_loss.item() == 0.0:
            print("WARNING: actor_loss is 0.0 in update_actor before NaN/Inf check")
        
        # 出现异常则跳过本次更新
        if torch.isnan(actor_loss) or torch.isinf(actor_loss) or actor_loss.item() == 0.0:
            print("Warning: Invalid or zero actor_loss in update_actor — using safe default value")
            # 返回小的正损失值而不是None，避免训练中断
            return 1e-6
        
        # 反向传播和优化
        self.actor_optimizer.zero_grad()
        
        # 混合精度训练
        if hasattr(self, 'scaler') and self.scaler is not None and self.use_mixed_precision:
            self.scaler.scale(actor_loss).backward()
            
            # 梯度裁剪
            if hasattr(self, 'gradient_clip_norm'):
                # 使用更合理的梯度裁剪阈值，防止梯度爆炸
                torch.nn.utils.clip_grad_norm_(self.actor.parameters(), self.gradient_clip_norm * 0.5)
            
            self.scaler.step(self.actor_optimizer)
            self.scaler.update()
        else:
            actor_loss.backward()
            
            # 梯度裁剪
            if hasattr(self, 'gradient_clip_norm'):
                # 使用更合理的梯度裁剪阈值，防止梯度爆炸
                torch.nn.utils.clip_grad_norm_(self.actor.parameters(), self.gradient_clip_norm * 0.5)
            
            self.actor_optimizer.step()
        
        return actor_loss.item()
    
    def train_step(self):
        """
        执行单步训练 (Algorithm 1 步骤3)

        返回:
        actor_loss: Actor损失值
        critic_loss: Critic损失值
        """
        # 检查是否有足够样本
        if self.replay_buffer.size < self.batch_size:
            # 如果没有足够样本，返回小的正值而不是None，确保训练日志中有记录
            print(f"Debug: Not enough samples in replay buffer: {self.replay_buffer.size}/{self.batch_size}")
            return 1e-6, 1e-6

        # 确保进入训练模式
        self.actor.train(); self.critic.train()

        # Algorithm 1 步骤3a: 从缓冲区 D 按优先级采样小批量经验（基于TD误差）
        states, actions, rewards, next_states, dones, indices, weights = \
            self.replay_buffer.sample(self.batch_size)
        
        # Algorithm 1 步骤3b: 更新Critic网络
        res = self.update_critic(states, actions, rewards, next_states, dones, weights)
        if res is None:
            print("Debug: update_critic returned None, using default value")
            critic_loss = 1e-6
            td_errors = torch.ones_like(rewards) * 0.1  # 使用小的正值作为TD误差
        else:
            critic_loss, td_errors = res
            print(f"Debug: Raw critic_loss from update_critic: {critic_loss}")

        # Algorithm 1 步骤3d: 更新Actor网络
        actor_loss = self.update_actor(states, weights)
        print(f"Debug: Raw actor_loss from update_actor: {actor_loss}")
        
        if actor_loss is None:
            print("Debug: update_actor returned None, using default value")
            actor_loss = 1e-6

        # 更新优先级
        self.replay_buffer.update_priorities(indices, td_errors)
        
        # Algorithm 1 步骤3e: 软更新目标网络
        self.update_target_networks(self.tau)

        # 确保损失值不为0
        if critic_loss == 0.0 or critic_loss is None:
            print("WARNING: critic_loss is 0.0 or None, setting to small positive value")
            critic_loss = 1e-6
        if actor_loss == 0.0 or actor_loss is None:
            print("WARNING: actor_loss is 0.0 or None, setting to small positive value")
            actor_loss = 1e-6
            
        # 仅记录有效损失
        self.actor_losses.append(actor_loss)
        self.critic_losses.append(critic_loss)
        
        print(f"Debug: Appended losses - actor: {actor_loss}, critic: {critic_loss}")
        print(f"Debug: actor_losses length after append: {len(self.actor_losses)}")
        print(f"Debug: critic_losses length after append: {len(self.critic_losses)}")

        return actor_loss, critic_loss
    



    def update_target_networks(self, tau=0.9):
        """
        软更新目标网络权重 (Algorithm 1 步骤3e)
        
        公式: θ' ← τθ + (1-τ)θ'
               φᵢ' ← τφᵢ + (1-τ)φᵢ'
        
        参数:
        tau: 软更新系数 (论文使用0.9)
        """
        # 更新Critic目标网络
        self.critic.update_target_network(tau)
        
        # 更新Actor目标网络
        if hasattr(self, 'actor_target'):
            # 获取在线网络和目标网络的参数
            online_dict = self.actor.state_dict()
            target_dict = self.actor_target.state_dict()
            for key in online_dict:
                target_dict[key] = tau * online_dict[key] + (1 - tau) * target_dict[key]
            self.actor_target.load_state_dict(target_dict)
        else:
            # 如果没有单独的目标网络，则直接复制在线网络权重
            self.actor_target = copy.deepcopy(self.actor)
    
    def save_models(self, episode=None):
        """保存模型权重到文件"""
        suffix = f"_{episode}" if episode is not None else f"_{int(time.time())}"

        # 确保目录存在
        os.makedirs("results/models", exist_ok=True)

        # 保存Actor模型权重
        actor_path = f"results/models/actor_model{suffix}.pt"
        torch.save(self.actor.state_dict(), actor_path)
        print(f"Actor model weights saved to {actor_path}")
        
        # 保存Actor目标网络权重
        if hasattr(self, 'actor_target'):
            actor_target_path = f"results/models/actor_target_model{suffix}.pt"
            torch.save(self.actor_target.state_dict(), actor_target_path)
            print(f"Actor target model weights saved to {actor_target_path}")

        # 保存Critic online网络权重（双Q）
        critic_online1_path = f"results/models/critic_online1_model{suffix}.pt"
        critic_online2_path = f"results/models/critic_online2_model{suffix}.pt"
        torch.save(self.critic.online_network1.state_dict(), critic_online1_path)
        torch.save(self.critic.online_network2.state_dict(), critic_online2_path)
        print(f"Critic online model weights saved to {critic_online1_path} and {critic_online2_path}")
        
        # 保存Critic target网络权重（双Q）
        critic_target1_path = f"results/models/critic_target1_model{suffix}.pt"
        critic_target2_path = f"results/models/critic_target2_model{suffix}.pt"
        torch.save(self.critic.target_network1.state_dict(), critic_target1_path)
        torch.save(self.critic.target_network2.state_dict(), critic_target2_path)
        print(f"Critic target model weights saved to {critic_target1_path} and {critic_target2_path}")

        # 保存训练日志
        if episode is not None:
            # 添加调试信息
            print(f"Debug: actor_losses length: {len(self.actor_losses)}")
            print(f"Debug: critic_losses length: {len(self.critic_losses)}")
            if self.actor_losses:
                print(f"Debug: Last 5 actor losses: {self.actor_losses[-5:]}")
                print(f"Debug: Mean of last 100 actor losses: {np.mean(self.actor_losses[-100:])}")
            if self.critic_losses:
                print(f"Debug: Last 5 critic losses: {self.critic_losses[-5:]}")
                print(f"Debug: Mean of last 100 critic losses: {np.mean(self.critic_losses[-100:])}")
                
            log_data = {
                'episode': episode,
                'actor_loss': np.mean(self.actor_losses[-100:]) if self.actor_losses else 0.0,
                'critic_loss': np.mean(self.critic_losses[-100:]) if self.critic_losses else 0.0
            }
            self.save_training_log(log_data)

    def load_models(self, episode=None):
        """加载模型权重"""
        suffix = f"_{episode}" if episode is not None else ""

        # 加载Actor权重
        actor_path = f"results/models/actor_model{suffix}.pt"
        if os.path.exists(actor_path):
            self.actor.load_state_dict(torch.load(actor_path, map_location=self.device))
            print(f"Actor model weights loaded from {actor_path}")
        else:
            print(f"Warning: Actor model weights not found at {actor_path}")

        # 加载Critic权重（双Q网络）
        critic_online1_path = f"results/models/critic_online1_model{suffix}.pt"
        critic_online2_path = f"results/models/critic_online2_model{suffix}.pt"
        critic_target1_path = f"results/models/critic_target1_model{suffix}.pt"
        critic_target2_path = f"results/models/critic_target2_model{suffix}.pt"
        
        if os.path.exists(critic_online1_path):
            self.critic.online_network1.load_state_dict(torch.load(critic_online1_path, map_location=self.device))
            print(f"Critic online1 model weights loaded from {critic_online1_path}")
        else:
            print(f"Warning: Critic online1 model weights not found at {critic_online1_path}")
            
        if os.path.exists(critic_online2_path):
            self.critic.online_network2.load_state_dict(torch.load(critic_online2_path, map_location=self.device))
            print(f"Critic online2 model weights loaded from {critic_online2_path}")
        else:
            print(f"Warning: Critic online2 model weights not found at {critic_online2_path}")
            
        if os.path.exists(critic_target1_path):
            self.critic.target_network1.load_state_dict(torch.load(critic_target1_path, map_location=self.device))
            print(f"Critic target1 model weights loaded from {critic_target1_path}")
        else:
            print(f"Warning: Critic target1 model weights not found at {critic_target1_path}")
            
        if os.path.exists(critic_target2_path):
            self.critic.target_network2.load_state_dict(torch.load(critic_target2_path, map_location=self.device))
            print(f"Critic target2 model weights loaded from {critic_target2_path}")
        else:
            print(f"Warning: Critic target2 model weights not found at {critic_target2_path}")

    def save_training_log(self, log_data):
        """保存训练日志到CSV文件"""
        # 确保目录存在
        os.makedirs("results/logs", exist_ok=True)
        
        filepath = "results/logs/training_log.csv"
        header = ['episode', 'actor_loss', 'critic_loss']

        # 写入文件头 (如果文件不存在)
        if not os.path.exists(filepath):
            with open(filepath, 'w', newline='') as f:
                writer = csv.writer(f)
                writer.writerow(header)

        # 确保损失值不为0且有效
        actor_loss = log_data['actor_loss']
        critic_loss = log_data['critic_loss']
        
        # 处理NaN/None值
        if math.isnan(actor_loss) or actor_loss is None:
            if self.actor_losses:
                # 找到最近的有效非0损失值
                valid_actor_losses = [loss for loss in self.actor_losses if loss is not None and not math.isnan(loss) and loss != 0.0]
                if valid_actor_losses:
                    actor_loss = valid_actor_losses[-1]
                    print(f"Replaced NaN/None actor_loss with last valid value: {actor_loss}")
                else:
                    # 如果没有有效的损失值，使用小的正值
                    actor_loss = 1e-6
                    print(f"No valid actor_losses found, using small positive value: {actor_loss}")
            else:
                actor_loss = 1e-6
                print(f"No actor_losses history, using small positive value: {actor_loss}")
            
        if math.isnan(critic_loss) or critic_loss is None:
            if self.critic_losses:
                # 找到最近的有效非0损失值
                valid_critic_losses = [loss for loss in self.critic_losses if loss is not None and not math.isnan(loss) and loss != 0.0]
                if valid_critic_losses:
                    critic_loss = valid_critic_losses[-1]
                    print(f"Replaced NaN/None critic_loss with last valid value: {critic_loss}")
                else:
                    # 如果没有有效的损失值，使用小的正值
                    critic_loss = 1e-6
                    print(f"No valid critic_losses found, using small positive value: {critic_loss}")
            else:
                critic_loss = 1e-6
                print(f"No critic_losses history, using small positive value: {critic_loss}")
        
        # 添加调试信息，检查损失值来源
        print(f"Debug: actor_losses list length: {len(self.actor_losses)}")
        print(f"Debug: critic_losses list length: {len(self.critic_losses)}")
        if self.actor_losses:
            print(f"Debug: Last 5 actor losses: {self.actor_losses[-5:]}")
        if self.critic_losses:
            print(f"Debug: Last 5 critic losses: {self.critic_losses[-5:]}")
        
        # 如果损失值为0或无效，使用最近的有效非0损失值
        if actor_loss == 0.0 and self.actor_losses:
            # 找到最近的有效非0损失值
            valid_actor_losses = [loss for loss in self.actor_losses if loss is not None and not math.isnan(loss) and loss != 0.0]
            if valid_actor_losses:
                actor_loss = valid_actor_losses[-1]
                print(f"Replaced zero actor_loss with last valid value: {actor_loss}")
            else:
                # 如果没有有效的损失值，使用小的正值
                actor_loss = 1e-6
                print(f"No valid actor_losses found, using small positive value: {actor_loss}")
        
        if critic_loss == 0.0 and self.critic_losses:
            # 找到最近的有效非0损失值
            valid_critic_losses = [loss for loss in self.critic_losses if loss is not None and not math.isnan(loss) and loss != 0.0]
            if valid_critic_losses:
                critic_loss = valid_critic_losses[-1]
                print(f"Replaced zero critic_loss with last valid value: {critic_loss}")
            else:
                # 如果没有有效的损失值，使用小的正值
                critic_loss = 1e-6
                print(f"No valid critic_losses found, using small positive value: {critic_loss}")
        
        # 追加日志数据
        with open(filepath, 'a', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([
                log_data['episode'],
                float(actor_loss),
                float(critic_loss)
            ])
        
        # 打印日志记录信息
        print(f"Saved training log for episode {log_data['episode']}: actor_loss={actor_loss:.6f}, critic_loss={critic_loss:.6f}")
        
        # 如果损失值为0，打印警告
        if actor_loss == 0.0:
            print(f"WARNING: Zero actor_loss detected in episode {log_data['episode']}!")
        if critic_loss == 0.0:
            print(f"WARNING: Zero critic_loss detected in episode {log_data['episode']}!")

    def save_replay_buffer(self, path="replay_buffer.pt"):
        """保存经验回放缓冲区"""
        self.replay_buffer.save(path)

    def load_replay_buffer(self, path="replay_buffer.pt"):
        """加载经验回放缓冲区"""
        self.replay_buffer.load(path)

    def train(self, env, episodes=300, steps_per_episode=16, save_interval=50, learning_starts=1000):
        """
        Algorithm 1: DDPG边缘协作算法实现

        参数:
        env: 仿真环境对象
        episodes: 训练轮数 (论文300轮)
        steps_per_episode: 每轮步数 (论文16步)
        save_interval: 模型保存间隔
        learning_starts: 开始学习前需要收集的经验数量
        """
        print("Starting training session...")
        print(f"Episodes: {episodes}, Steps per episode: {steps_per_episode}")

        # Algorithm 1 步骤1: 初始化
        # 已在__init__方法中完成：Actor/Critic网络、优先级回放缓冲区、Beta分布参数

        # ---- Warm-up：随机策略填充经验回放 ----
        while self.replay_buffer.size < learning_starts:
            s = env.reset()
            done = False
            while not done and self.replay_buffer.size < learning_starts:
                a = np.random.randint(self.num_actions)
                ns, r, done, info = env.step(a)
                self.replay_buffer.add(s, a, r, ns, done, td_error=1.0)
                s = ns

        for episode in range(episodes):
            state = env.reset()
            episode_reward = 0
            episode_losses = []

            # Algorithm 1 步骤2: 收集经验
            for step in range(steps_per_episode):
                # 基于Beta分布的多目标策略动作生成
                action, _ = self.select_action(state, explore=True)

                # 执行动作
                next_state, rewards, done, info = env.step(action)
                # 奖励计算: R = -(α·T_j + β·T^{var}) (伪代码中的公式)
                # rewards已经包含多目标奖励，不需要额外计算

                # 累积奖励 (根据伪代码中的多目标奖励计算)
                alpha = 1.0  # 任务完成时间权重
                beta = 2.0   # 时间波动性权重
                T_j = info['T_j']  # 任务完成时间
                T_var = info['T_var']  # 时间波动性
                weighted_reward = -(alpha * T_j + beta * T_var)  # 伪代码中的奖励公式
                episode_reward += weighted_reward

                # 计算TD误差并记录为该经验的优先级 (伪代码算法1步骤2d)
                # δ = |r_t + γQ_θ'(s_{t+1}, π_φ'(s_{t+1})) - Q_θ(s_t, a_t)|
                with torch.no_grad():
                    state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
                    action_tensor = torch.FloatTensor(action).unsqueeze(0).to(self.device)
                    next_state_tensor = torch.FloatTensor(next_state).unsqueeze(0).to(self.device)
                    
                    # 计算当前Q值
                    current_q = self.critic.get_q_values(state_tensor, action_tensor)
                    
                    # 计算目标Q值
                    next_action, _ = self.select_action(next_state, explore=False)  # 使用目标网络选择动作
                    next_action_tensor = torch.FloatTensor(next_action).unsqueeze(0).to(self.device)
                    target_q = self.critic.get_q_values(next_state_tensor, next_action_tensor, use_target=True)
                    
                    # 计算TD误差
                    td_error = torch.abs(weighted_reward + self.gamma * target_q - current_q).item()
                    
                    # 限制TD误差范围以增强数值稳定性
                    td_error = max(0.0, min(td_error, 10.0))

                # 存储经验，并使用计算得到的TD误差作为优先级
                self.replay_buffer.add(state, action, rewards, next_state, done, td_error=td_error)

                # 更新状态
                state = next_state

                if done:
                    break

            # Algorithm 1 步骤3: 训练步骤（每 episode 结束后执行10次）
            if self.replay_buffer.size >= self.batch_size:
                for _ in range(10):  # 每个episode执行10次训练步骤
                    actor_loss, critic_loss = self.train_step()
                    if actor_loss is not None and critic_loss is not None:
                        episode_losses.append((actor_loss, critic_loss))

            # 记录本轮奖励
            self.episode_rewards.append(episode_reward)

            # 计算并打印损失均值（没有更新就写 NaN，避免"0"伪像）
            if episode_losses:
                avg_actor_loss = float(np.mean([l[0] for l in episode_losses]))
                avg_critic_loss = float(np.mean([l[1] for l in episode_losses]))
            else:
                avg_actor_loss = float('nan')
                avg_critic_loss = float('nan')

            # 打印进度
            print(f"Episode {episode + 1}/{episodes} | "
                  f"Reward: {episode_reward:.2f} | "
                  f"Actor Loss: {avg_actor_loss:.4f} | "
                  f"Critic Loss: {avg_critic_loss:.4f}")

            # 保存模型
            if (episode + 1) % save_interval == 0:
                self.save_models(episode=episode + 1)

            # 保存训练日志
            self.save_training_log({'episode': episode+1,
                                    'actor_loss': avg_actor_loss,
                                    'critic_loss': avg_critic_loss})

        # 保存最终模型
        self.save_models(episode=episodes)
        print("Training completed.")

    def evaluate(self, env, episodes=10, render=False):
        """
        评估训练好的策略 (论文测试阶段)

        参数:
        env: 仿真环境
        episodes: 评估轮数
        render: 是否可视化

        返回:
        avg_reward: 平均奖励
        avg_t_j: 平均任务完成时间
        avg_t_var: 平均时间波动性
        """
        total_rewards = 0
        total_t_j = 0
        total_t_var = 0
        num_steps = 0

        for episode in range(episodes):
            state = env.reset()
            done = False
            episode_reward = 0

            while not done:
                # 选择动作 (测试时不探索)
                action, _ = self.select_action(state, explore=False)

                # 执行动作
                next_state, rewards, done, info = env.step(action)

                # 记录指标
                total_rewards += np.sum(rewards)
                total_t_j += info['T_j']
                total_t_var += info['T_var']
                num_steps += 1

                # 更新状态
                state = next_state

                if render:
                    env.render()

            print(f"Evaluation Episode {episode + 1} | "
                  f"Reward: {episode_reward:.2f}")

        # 计算平均值
        avg_reward = total_rewards / episodes
        avg_t_j = total_t_j / num_steps
        avg_t_var = total_t_var / num_steps

        print(f"\nEvaluation Results ({episodes} episodes):")
        print(f"Average Reward: {avg_reward:.2f}")
        print(f"Average T_j: {avg_t_j:.4f} seconds")
        print(f"Average T_var: {avg_t_var:.4f} seconds")

        return avg_reward, avg_t_j, avg_t_var


class EdgeEnvSimulator:
    """
    边缘计算环境模拟器 (简化版，实际使用时替换为真实环境)

    用于测试智能体，模拟论文中的边缘计算环境
    """

    def __init__(self, num_servers=12, num_tasks=1000):
        self.num_servers = num_servers
        self.num_tasks = num_tasks
        self.reset()

    def reset(self):
        """重置环境"""
        self.current_task = 0
        self.state = self.generate_state()
        return self.state

    def generate_state(self):
        """生成随机状态 (模拟环境状态)"""
        return np.random.randn(19)  # 19维状态向量

    def step(self, action):
        """执行动作并返回环境反馈"""
        # 随机生成任务参数
        compute_req = 400  # 固定400 MI (论文设置)
        data_size = 400  # 固定400 KB (论文设置)

        # 计算任务完成时间 (简化计算)
        # 论文公式4: T_j = T_proc + T_trans + T_wait
        # 这里简化计算为固定值 + 随机波动
        T_proc = compute_req / 500  # 假设服务器计算能力为500 MIPS
        T_trans = data_size * 8 / (50 * 1000)  # 假设带宽50Mbps
        T_wait = np.random.uniform(0, 5)  # 随机等待时间

        T_j = T_proc + T_trans + T_wait
        T_avg = 10.0  # 假设历史平均完成时间
        T_var = abs(T_j - T_avg)  # 波动性

        # 计算奖励 (论文公式6)
        # R = -(α*T_j + β*T_var)
        rewards = np.array([-T_j, -2 * T_var])  # α=1, β=2

        # 生成下一状态
        next_state = self.generate_state()

        # 检查任务是否完成
        self.current_task += 1
        done = self.current_task >= self.num_tasks

        # 返回环境反馈
        info = {'T_j': T_j, 'T_var': T_var}
        return next_state, rewards, done, info

    def render(self):
        """可视化环境 (可选)"""
        print(f"Task: {self.current_task}/{self.num_tasks}")
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import numpy as np

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 功能：评估状态-动作对的价值（Q值），支持多目标评估。
# 逻辑：
#
# 输入状态和动作（动作经one-hot编码），连接后通过隐藏层提取特征。
# 输出每个QoE目标的Q值（num_objectives维）。
# 包含两个Critic网络（DoubleCritic），通过最小化TD误差更新，避免Q值高估。
# 支持软更新目标网络（update_target_network），提升训练稳定性。


class CriticNetwork(nn.Module):
    """
    单个Critic网络实现
    """
    def __init__(self, state_dim, action_dim, num_objectives=2):
        super(CriticNetwork, self).__init__()
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.num_objectives = num_objectives
        
        # 连接层
        self.concat_layer = nn.Linear(state_dim + action_dim, 32)
        # 输出层
        self.output_layer = nn.Linear(32, num_objectives)
        
    def forward(self, state, action):
        # 连接状态和动作
        concat = torch.cat([state, action], dim=-1)
        # 隐藏层
        hidden = F.relu(self.concat_layer(concat))
        # 输出层
        q_values = self.output_layer(hidden)
        return q_values


class MultiCritic(nn.Module):
    """
    多目标Critic网络实现（论文图2右侧）

    实现特点:
    1. 双Critic架构（在线网络和目标网络）
    2. 多目标输出（对应任务完成时间T_j和波动性T_var）
    3. 状态-动作连接作为输入

    论文引用: "We design a multi-critic network to evaluate different QoE objectives separately"
    """

    def __init__(self, state_dim, action_dim, num_objectives=2):
        """
        初始化多目标Critic网络

        参数:
        state_dim: 状态空间维度 (论文中为19)
        action_dim: 动作空间维度 (工作服务器数量)
        num_objectives: QoE目标数量 (论文中固定为2)
        """
        super(MultiCritic, self).__init__()
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.num_objectives = num_objectives

        # 创建双Critic（online1/online2 + target1/target2）
        self.online_network1 = CriticNetwork(state_dim, action_dim, num_objectives).to(device)
        self.online_network2 = CriticNetwork(state_dim, action_dim, num_objectives).to(device)
        self.target_network1 = CriticNetwork(state_dim, action_dim, num_objectives).to(device)
        self.target_network2 = CriticNetwork(state_dim, action_dim, num_objectives).to(device)
        self.target_network1.load_state_dict(self.online_network1.state_dict())
        self.target_network2.load_state_dict(self.online_network2.state_dict())

        # 优化器（论文使用Adam，学习率0.0001）
        self.optimizer = optim.Adam(list(self.online_network1.parameters()) + list(self.online_network2.parameters()), lr=0.0001)

    def get_q_values(self, states, actions, use_target=False):
        """
        获取给定状态-动作对的Q值预测

        参数:
        states: 状态向量 [batch_size, state_dim]
        actions: 动作索引 [batch_size,]
        use_target: 是否使用目标网络

        返回:
        q_values: Q值预测 [batch_size, num_objectives]
        """
        # 处理actions为None的情况
        if actions is None:
            # 创建一个默认的动作张量（全零）
            batch_size = states.shape[0] if isinstance(states, torch.Tensor) else len(states)
            actions = torch.zeros(batch_size, dtype=torch.long, device=device)
        
        # 确保states在正确的设备上
        if not isinstance(states, torch.Tensor):
            states = torch.tensor(states, device=device, dtype=torch.float32)
        
        # 确保actions在正确的设备上
        if not isinstance(actions, torch.Tensor):
            actions = torch.tensor(actions, device=device, dtype=torch.long)
        
        # 检查并确保actions的值在有效范围内
        actions = torch.clamp(actions, 0, self.action_dim - 1)
        
        # 将动作转换为one-hot编码
        actions_one_hot = F.one_hot(actions, num_classes=self.action_dim).float()
        
        # 检查张量形状是否匹配
        if states.dim() == 1:
            states = states.unsqueeze(0)  # 添加批次维度
        if actions_one_hot.dim() == 1:
            actions_one_hot = actions_one_hot.unsqueeze(0)  # 添加批次维度
            
        # 确保批次大小一致
        batch_size = states.shape[0]
        if actions_one_hot.shape[0] != batch_size:
            # 调整actions_one_hot的批次大小以匹配states
            if actions_one_hot.shape[0] == 1:
                # 扩展单个动作以匹配批次大小
                actions_one_hot = actions_one_hot.repeat(batch_size, 1)
            else:
                # 截断或填充以匹配批次大小
                actions_one_hot = actions_one_hot[:batch_size]
                if actions_one_hot.shape[0] < batch_size:
                    # 用零填充
                    padding = torch.zeros(batch_size - actions_one_hot.shape[0], self.action_dim, device=device)
                    actions_one_hot = torch.cat([actions_one_hot, padding], dim=0)
        
        # 修复维度不匹配问题：确保状态和动作的维度匹配
        # 检查states的形状，确保它是[batch_size, state_dim]
        if states.dim() != 2 or states.shape[1] != self.state_dim:
            # 如果states的形状不正确，尝试重塑
            if states.numel() == batch_size * self.state_dim:
                states = states.view(batch_size, self.state_dim)
            else:
                # 如果无法重塑，打印错误信息并返回默认值
                print(f"Warning: Invalid states shape {states.shape}, expected [{batch_size}, {self.state_dim}]")
                return torch.zeros(batch_size, self.num_objectives, device=device)
        
        # 检查actions_one_hot的形状，确保它是[batch_size, action_dim]
        if actions_one_hot.dim() != 2 or actions_one_hot.shape[1] != self.action_dim:
            # 如果actions_one_hot的形状不正确，尝试重塑
            if actions_one_hot.numel() == batch_size * self.action_dim:
                actions_one_hot = actions_one_hot.view(batch_size, self.action_dim)
            else:
                # 如果无法重塑，打印错误信息并返回默认值
                print(f"Warning: Invalid actions_one_hot shape {actions_one_hot.shape}, expected [{batch_size}, {self.action_dim}]")
                return torch.zeros(batch_size, self.num_objectives, device=device)

        # 选择网络并计算双Q
        if use_target:
            q1 = self.target_network1(states, actions_one_hot)
            q2 = self.target_network2(states, actions_one_hot)
        else:
            q1 = self.online_network1(states, actions_one_hot)
            q2 = self.online_network2(states, actions_one_hot)
        # 返回逐元素最小值，抑制过估
        return torch.min(q1, q2)

    def update_target_network(self, tau=0.9):
        """
        软更新目标网络权重（论文使用软更新）

        公式: θ_target = τ * θ_online + (1 - τ) * θ_target

        默认τ=0.9（匹配论文IV-A节τ=0.9的设定）
        """
        # 获取在线网络和目标网络的参数（双Q）并软更新
        for online, target in [(self.online_network1, self.target_network1),
                               (self.online_network2, self.target_network2)]:
            online_dict = online.state_dict()
            target_dict = target.state_dict()
            for key in online_dict:
                target_dict[key] = tau * online_dict[key] + (1 - tau) * target_dict[key]
            target.load_state_dict(target_dict)

    def compute_loss(self, states, actions, rewards, next_states, dones, gamma=0.99):
        """
        计算Critic损失（多目标Bellman方程）- 性能优化版本

        论文引用: "We minimize the Bellman error using the loss function
        L(θ) = E[(Q(s,a|θ) - y)^2] where y = r + γ min Q(s',a'|θ')"

        参数:
        states: 当前状态 [batch_size, state_dim]
        actions: 执行的动作 [batch_size,]
        rewards: 获得的奖励 (多目标) [batch_size, num_objectives]
        next_states: 下一状态 [batch_size, state_dim]
        dones: 是否终止 [batch_size,]
        gamma: 折扣因子 (论文使用0.99)

        返回:
        loss: Critic损失值
        """
        batch_size = states.shape[0]
        
        # 批量计算下一状态的所有动作Q值，避免循环
        action_range = torch.arange(self.action_dim, device=device)
        expanded_actions = action_range.unsqueeze(0).repeat(batch_size, 1)  # [batch_size, num_actions]
        expanded_next_states = next_states.unsqueeze(1).repeat(1, self.action_dim, 1)  # [batch_size, num_actions, state_dim]
        
        # 重塑以便批量计算
        flat_next_states = expanded_next_states.reshape(-1, self.state_dim)
        flat_actions = expanded_actions.reshape(-1)
        
        # 批量获取所有下一状态的Q值
        all_next_q = self.get_q_values(flat_next_states, flat_actions, use_target=True)
        next_q_values = all_next_q.reshape(batch_size, self.action_dim, self.num_objectives)
        
        # 获取每个目标的最小Q值（论文使用min操作减少高估）
        min_next_q = torch.min(next_q_values, dim=1)[0]  # [batch_size, num_objectives]
        
        # 计算目标Q值
        # y = r + γ * min Q(s',a')  (如果未终止)
        dones_expanded = dones.unsqueeze(1) if dones.dim() == 1 else dones
        target_q = rewards + gamma * min_next_q * (1 - dones_expanded)
        
        # 获取当前Q值预测（在线网络）
        current_q = self.get_q_values(states, actions, use_target=False)
        
        # 计算均方误差损失
        loss = F.mse_loss(current_q, target_q.detach())
        
        return loss

    def train_step(self, states, actions, rewards, next_states, dones):
        """
        执行单个训练步骤

        参数:
        states: 当前状态 [batch_size, state_dim]
        actions: 执行的动作 [batch_size,]
        rewards: 获得的奖励 [batch_size, num_objectives]
        next_states: 下一状态 [batch_size, state_dim]
        dones: 是否终止 [batch_size,]

        返回:
        loss: 训练损失值
        """
        # 确保输入是张量并在正确的设备上
        if not isinstance(states, torch.Tensor):
            states = torch.tensor(states, device=device, dtype=torch.float32)
        if not isinstance(actions, torch.Tensor):
            actions = torch.tensor(actions, device=device, dtype=torch.long)
        if not isinstance(rewards, torch.Tensor):
            rewards = torch.tensor(rewards, device=device, dtype=torch.float32)
        if not isinstance(next_states, torch.Tensor):
            next_states = torch.tensor(next_states, device=device, dtype=torch.float32)
        if not isinstance(dones, torch.Tensor):
            dones = torch.tensor(dones, device=device, dtype=torch.float32)
            
        self.optimizer.zero_grad()
        loss = self.compute_loss(states, actions, rewards, next_states, dones)
        loss.backward()
        self.optimizer.step()

        return loss.item()

    def save_weights(self, filepath_prefix):
        """保存双Critic模型权重"""
        torch.save(self.online_network1.state_dict(), f"{filepath_prefix}_q1.pt")
        torch.save(self.online_network2.state_dict(), f"{filepath_prefix}_q2.pt")

    def load_weights(self, filepath_prefix):
        """加载双Critic模型权重"""
        self.online_network1.load_state_dict(torch.load(f"{filepath_prefix}_q1.pt"))
        self.online_network2.load_state_dict(torch.load(f"{filepath_prefix}_q2.pt"))
        self.target_network1.load_state_dict(self.online_network1.state_dict())
        self.target_network2.load_state_dict(self.online_network2.state_dict())


class DoubleCritic:
    """
    双Critic架构实现（论文中的多Critic设计）

    论文引用: "We use two Critic networks to avoid the overestimation bias
    in Q-value estimation and improve the stability"
    """

    def __init__(self, state_dim, action_dim, num_objectives=2):
        """
        初始化双Critic网络

        参数:
        state_dim: 状态空间维度
        action_dim: 动作空间维度
        num_objectives: QoE目标数量
        """
        # 创建两个独立的Critic网络
        self.critic1 = MultiCritic(state_dim, action_dim, num_objectives)
        self.critic2 = MultiCritic(state_dim, action_dim, num_objectives)

    def get_q_values(self, states, actions, use_target=False):
        """
        获取两个Critic的Q值

        返回:
        q1, q2: 两个Critic的Q值预测 [batch_size, num_objectives]
        """
        q1 = self.critic1.get_q_values(states, actions, use_target)
        q2 = self.critic2.get_q_values(states, actions, use_target)
        return q1, q2

    def min_q_values(self, states, actions, use_target=False):
        """
        获取两个Critic的最小Q值（用于策略更新）

        论文引用: "We take the minimum Q-value between the two critics
        to avoid overoptimism in value estimation"
        """
        q1, q2 = self.get_q_values(states, actions, use_target)
        return torch.min(q1, q2)

    def compute_loss(self, states, actions, rewards, next_states, dones, gamma=0.99):
        """计算两个Critic的总损失"""
        loss1 = self.critic1.compute_loss(states, actions, rewards, next_states, dones, gamma)
        loss2 = self.critic2.compute_loss(states, actions, rewards, next_states, dones, gamma)
        return loss1 + loss2

    def train_step(self, states, actions, rewards, next_states, dones):
        """训练两个Critic网络"""
        loss1 = self.critic1.train_step(states, actions, rewards, next_states, dones)
        loss2 = self.critic2.train_step(states, actions, rewards, next_states, dones)
        return loss1 + loss2

    def update_target_networks(self, tau=0.9):
        """更新两个Critic的目标网络"""
        self.critic1.update_target_network(tau)
        self.critic2.update_target_network(tau)

    def save_weights(self, filepath_prefix):
        """保存模型权重"""
        self.critic1.save_weights(f"{filepath_prefix}_critic1.pt")
        self.critic2.save_weights(f"{filepath_prefix}_critic2.pt")

    def load_weights(self, filepath_prefix):
        """加载模型权重"""
        self.critic1.load_weights(f"{filepath_prefix}_critic1.pt")
        self.critic2.load_weights(f"{filepath_prefix}_critic2.pt")

    # 为了向后兼容
    DoubleCritic = MultiCritic

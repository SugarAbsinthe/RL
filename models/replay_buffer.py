import numpy as np
import torch
import random
from collections import deque

# 功能：高效存储和采样经验，根据TD误差调整优先级，提升训练效率。
# 逻辑：
#
# 使用SumTree数据结构管理优先级，支持快速采样高优先级经验。
# 存储经验（状态、动作、奖励、下一状态、终止标志），并记录TD误差。
# 采样时计算重要性采样权重（IS weights），校正优先级偏差。


class PriorityReplayBuffer:
    """
    优先级经验回放缓冲区 (论文实现)

    论文引用: "We employ prioritized experience replay to accelerate learning
    by focusing on samples with high temporal-difference (TD) error"

    实现特点:
    1. 多目标经验存储 (支持多QoE目标)
    2. 基于SumTree的高效优先级采样
    3. 重要性采样权重 (IS weights) 用于偏差校正
    4. 多目标TD误差加权 (论文创新点)
    """

    def __init__(self, capacity, state_dim, action_dim, num_objectives=2, alpha=0.6, beta=0.4):
        """
        初始化优先级经验回放缓冲区

        参数:
        capacity: 缓冲区容量
        state_dim: 状态维度
        action_dim: 动作维度
        num_objectives: QoE目标数量 (论文中为2)
        alpha: 优先级指数 (0=均匀采样, 1=完全优先级)
        beta: 重要性采样权重调整参数
        """
        self.capacity = capacity
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.num_objectives = num_objectives
        self.alpha = alpha
        self.beta = beta
        self.beta_increment = (1.0 - beta) / 10000  # 论文使用的线性递增

        # 创建SumTree用于高效优先级采样
        self.sum_tree = SumTree(capacity)

        # 经验存储 (使用PyTorch张量)
        self.states = torch.zeros((capacity, state_dim), dtype=torch.float32)
        self.actions = torch.zeros(capacity, dtype=torch.int32)
        self.rewards = torch.zeros((capacity, num_objectives), dtype=torch.float32)
        self.next_states = torch.zeros((capacity, state_dim), dtype=torch.float32)
        self.dones = torch.zeros(capacity, dtype=torch.float32)  # 修改为float32以避免CUDA错误

        # 指针和计数
        self.pos = 0
        self.size = 0

        # 最大优先级 (初始值)
        self.max_priority = 1.0

        # TD误差历史 (用于分析)
        self.td_errors = []

    def add(self, state, action, rewards, next_state, done):
        """
        添加新经验到缓冲区

        参数:
        state: 当前状态 [state_dim]
        action: 执行的动作 (整数)
        rewards: 奖励向量 [num_objectives]
        next_state: 下一状态 [state_dim]
        done: 是否终止
        """
        # 转换为PyTorch张量
        state = torch.as_tensor(state, dtype=torch.float32)
        rewards = torch.as_tensor(rewards, dtype=torch.float32)
        next_state = torch.as_tensor(next_state, dtype=torch.float32)
        
        # 存储经验
        idx = self.pos
        self.states[idx] = state
        self.actions[idx] = action
        self.rewards[idx] = rewards
        self.next_states[idx] = next_state
        self.dones[idx] = done

        # 初始优先级设为当前最大优先级
        priority = self.max_priority
        self.sum_tree.update(idx, priority)

        # 更新指针和大小
        self.pos = (self.pos + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size):
        """
        采样一批经验 (带优先级)

        返回:
        states, actions, rewards, next_states, dones: 经验数据
        indices: 采样索引
        weights: 重要性采样权重
        """
        # 准备采样数组
        states = torch.zeros((batch_size, self.state_dim), dtype=torch.float32)
        actions = torch.zeros(batch_size, dtype=torch.int32)
        rewards = torch.zeros((batch_size, self.num_objectives), dtype=torch.float32)
        next_states = torch.zeros((batch_size, self.state_dim), dtype=torch.float32)
        dones = torch.zeros(batch_size, dtype=torch.float32)  # 修改为float32以避免CUDA错误

        # 采样索引和权重
        indices = torch.zeros(batch_size, dtype=torch.int32)
        weights = torch.zeros(batch_size, dtype=torch.float32)

        # 计算总优先级
        total_priority = self.sum_tree.total()
        segment = total_priority / batch_size

        # 更新beta (论文使用的线性递增)
        self.beta = min(1.0, self.beta + self.beta_increment)

        # 计算最小优先级 (用于重要性采样权重)
        min_priority = self.sum_tree.min_priority()
        max_weight = (min_priority * self.size) ** (-self.beta) if min_priority > 0 else 1.0

        # 采样
        for i in range(batch_size):
            # 采样一个优先级值
            s = random.uniform(segment * i, segment * (i + 1))

            # 在SumTree中查找
            idx, priority = self.sum_tree.get(s)
            indices[i] = idx

            # 计算重要性采样权重
            p_i = priority / total_priority
            weight = (p_i * self.size) ** (-self.beta)
            weights[i] = weight / max_weight  # 归一化

            # 获取经验数据
            states[i] = self.states[idx]
            actions[i] = self.actions[idx]
            rewards[i] = self.rewards[idx]
            next_states[i] = self.next_states[idx]
            dones[i] = self.dones[idx]

        return states, actions, rewards, next_states, dones, indices, weights

    def update_priorities(self, indices, td_errors):
        """
        更新采样经验的优先级 (论文核心，根据修改建议.txt优化)

        参数:
        indices: 经验索引
        td_errors: TD误差向量 [batch_size, num_objectives]
        """
        # 转换为PyTorch张量
        td_errors = torch.as_tensor(td_errors, dtype=torch.float32)
        
        # 检查TD误差的有效性（根据修改建议.txt）
        if torch.isnan(td_errors).any() or torch.isinf(td_errors).any():
            print("Warning: Invalid TD errors detected (NaN/Inf)")
            # 使用默认值
            td_errors = torch.ones_like(td_errors) * 1e-6
        
        # 存储TD误差用于分析
        self.td_errors.append(td_errors)

        # 计算每个经验的多目标加权优先级 (论文创新点)
        for i, idx in enumerate(indices):
            # 计算多目标加权TD误差 (论文使用加权和)
            weighted_td_error = torch.sum(torch.abs(td_errors[i])) + 1e-6  # 防止零
            
            # 数值稳定性检查：防止NaN或Inf（根据修改建议.txt）
            if not torch.isfinite(weighted_td_error):
                print(f"Warning: Invalid weighted TD error at index {i}")
                weighted_td_error = torch.tensor(1e-6, dtype=torch.float32)

            # 更新优先级 (论文使用|δ|^α)
            priority = weighted_td_error ** self.alpha
            
            # 数值稳定性检查：防止优先级为NaN或Inf（根据修改建议.txt）
            if not torch.isfinite(priority) or priority <= 0:
                print(f"Warning: Invalid priority at index {i}")
                priority = torch.tensor(1e-6, dtype=torch.float32)

            # 更新SumTree
            self.sum_tree.update(idx, priority)

            # 更新最大优先级
            if priority > self.max_priority:
                self.max_priority = priority

    def save(self, filepath):
        """保存缓冲区状态"""
        # 转换为NumPy数组保存
        np.savez_compressed(
            filepath,
            states=self.states[:self.size].numpy(),
            actions=self.actions[:self.size].numpy(),
            rewards=self.rewards[:self.size].numpy(),
            next_states=self.next_states[:self.size].numpy(),
            dones=self.dones[:self.size].numpy(),
            priorities=self.sum_tree.priorities[:self.size].numpy(),
            pos=self.pos,
            size=self.size
        )

    def load(self, filepath):
        """加载缓冲区状态"""
        data = np.load(filepath, allow_pickle=True)
        self.states[:len(data['states'])] = torch.from_numpy(data['states'])
        self.actions[:len(data['actions'])] = torch.from_numpy(data['actions'])
        self.rewards[:len(data['rewards'])] = torch.from_numpy(data['rewards'])
        self.next_states[:len(data['next_states'])] = torch.from_numpy(data['next_states'])
        self.dones[:len(data['dones'])] = torch.from_numpy(data['dones'])

        # 重建SumTree
        priorities = data['priorities']
        for i, p in enumerate(priorities):
            self.sum_tree.update(i, p)

        self.pos = data['pos']
        self.size = data['size']


class SumTree:
    """
    SumTree数据结构用于高效优先级采样
    (论文中未明确提及但实际实现需要)
    """

    def __init__(self, capacity):
        self.capacity = capacity
        self.tree = torch.zeros(2 * capacity - 1, dtype=torch.float32)
        self.priorities = torch.zeros(capacity, dtype=torch.float32)
        self.data_pointer = 0

    def update(self, data_idx, priority):
        """更新树中某个位置的优先级（根据修改建议.txt优化）"""
        # 确保priority是Tensor类型
        if not isinstance(priority, torch.Tensor):
            priority = torch.tensor(priority, dtype=torch.float32)
            
        # 数值稳定性检查（根据修改建议.txt）
        if not torch.isfinite(priority) or priority <= 0:
            print(f"Warning: Invalid priority at data index {data_idx}")
            priority = torch.tensor(1e-6, dtype=torch.float32)
            
        # 更新优先级数组
        self.priorities[data_idx] = priority

        # 计算树中的索引
        tree_idx = data_idx + self.capacity - 1

        # 计算变化量
        old_value = self.tree[tree_idx]
        change = priority - old_value
        
        # 数值稳定性检查：防止变化量为NaN或Inf（根据修改建议.txt）
        if not torch.isfinite(change):
            print(f"Warning: Invalid priority change at data index {data_idx}")
            change = torch.tensor(0.0, dtype=torch.float32)
            
        self.tree[tree_idx] = priority

        # 向上传播变化
        while tree_idx != 0:
            tree_idx = (tree_idx - 1) // 2
            new_value = self.tree[tree_idx] + change
            # 数值稳定性检查：防止树节点值为NaN或Inf（根据修改建议.txt）
            if not torch.isfinite(new_value):
                print(f"Warning: Invalid tree node value at index {tree_idx}")
                new_value = torch.tensor(1e-6, dtype=torch.float32)
            self.tree[tree_idx] = new_value

    def get(self, s):
        """根据采样值s获取数据和优先级（根据修改建议.txt优化）"""
        # 检查采样值s的有效性（根据修改建议.txt）
        if not torch.isfinite(s) or s < 0:
            print(f"Warning: Invalid sample value {s}")
            s = torch.tensor(0.0, dtype=torch.float32)
            
        parent_idx = 0
        while True:
            left_idx = 2 * parent_idx + 1
            right_idx = left_idx + 1

            # 到达叶子节点
            if left_idx >= len(self.tree):
                data_idx = parent_idx - self.capacity + 1
                # 检查返回值的有效性（根据修改建议.txt）
                if not torch.isfinite(self.tree[parent_idx]) or self.tree[parent_idx] < 0:
                    print(f"Warning: Invalid tree value at parent index {parent_idx}")
                    return data_idx, torch.tensor(1e-6, dtype=torch.float32)
                return data_idx, self.tree[parent_idx]

            # 向左或向右
            # 检查左子树值的有效性（根据修改建议.txt）
            if not torch.isfinite(self.tree[left_idx]) or self.tree[left_idx] < 0:
                print(f"Warning: Invalid left tree value at index {left_idx}")
                # 使用右子树
                parent_idx = right_idx
            elif s <= self.tree[left_idx]:
                parent_idx = left_idx
            else:
                s -= self.tree[left_idx]
                parent_idx = right_idx

    def total(self):
        """返回总优先级（根据修改建议.txt优化）"""
        # 检查总优先级的有效性（根据修改建议.txt）
        if not torch.isfinite(self.tree[0]) or self.tree[0] < 0:
            print("Warning: Invalid total priority")
            return torch.tensor(1e-6, dtype=torch.float32)
        return self.tree[0]

    def min_priority(self):
        """返回最小优先级（根据修改建议.txt优化）"""
        if self.data_pointer > 0:
            # 检查最小优先级的有效性（根据修改建议.txt）
            min_priority = torch.min(self.priorities[:self.data_pointer])
            if not torch.isfinite(min_priority) or min_priority < 0:
                print("Warning: Invalid min priority")
                return torch.tensor(1e-6, dtype=torch.float32)
            return min_priority
        else:
            return torch.tensor(1.0, dtype=torch.float32)


class MultiObjectiveReplayBuffer:
    """
    多目标经验回放缓冲区 (论文高层封装)

    提供与标准ReplayBuffer相似的API，但支持多目标
    """

    def __init__(self, capacity, state_dim, action_dim, num_objectives=2):
        self.buffer = PriorityReplayBuffer(
            capacity, state_dim, action_dim, num_objectives
        )

    def add(self, state, action, rewards, next_state, done):
        self.buffer.add(state, action, rewards, next_state, done)

    def sample(self, batch_size, beta=0.4):
        """从缓冲区中采样一批经验（根据修改建议.txt优化）"""
        # 获取总优先级
        total_priority = self.buffer.sum_tree.total()
        
        # 检查总优先级的有效性（根据修改建议.txt）
        if not torch.isfinite(total_priority) or total_priority <= 0:
            print("Warning: Invalid total priority in sampling")
            total_priority = torch.tensor(1.0, dtype=torch.float32)
        
        # 计算采样区间
        segment = total_priority / batch_size
        
        # 检查采样区间的有效性（根据修改建议.txt）
        if not torch.isfinite(segment) or segment <= 0:
            print("Warning: Invalid segment size in sampling")
            segment = torch.tensor(1.0 / batch_size, dtype=torch.float32)
        
        # 生成随机值
        a = segment * torch.arange(batch_size)
        b = segment * (torch.arange(batch_size) + 1)
        s = torch.rand(batch_size) * (b - a) + a
        
        # 检查采样值的有效性（根据修改建议.txt）
        if not torch.all(torch.isfinite(s)) or torch.any(s < 0):
            print("Warning: Invalid sample values in sampling")
            s = torch.rand(batch_size) * total_priority
        
        # 采样数据
        batch_indices, priorities = [], []
        for i in range(batch_size):
            idx, priority = self.buffer.sum_tree.get(s[i])
            batch_indices.append(idx)
            priorities.append(priority)
        
        # 转换为Tensor
        batch_indices = torch.tensor(batch_indices, dtype=torch.long)
        priorities = torch.tensor(priorities, dtype=torch.float32)
        
        # 计算重要性采样权重
        min_priority = self.buffer.sum_tree.min_priority()
        
        # 检查最小优先级的有效性（根据修改建议.txt）
        if not torch.isfinite(min_priority) or min_priority <= 0:
            print("Warning: Invalid min priority in weight calculation")
            min_priority = torch.tensor(1e-6, dtype=torch.float32)
            
        max_weight = (1.0 / (self.buffer.capacity * min_priority)) ** beta
        
        # 检查最大权重的有效性（根据修改建议.txt）
        if not torch.isfinite(max_weight) or max_weight <= 0:
            print("Warning: Invalid max weight in weight calculation")
            max_weight = torch.tensor(1.0, dtype=torch.float32)
        
        weights = (1.0 / (self.buffer.capacity * priorities)) ** beta
        weights = weights / max_weight  # 归一化
        
        # 检查权重的有效性（根据修改建议.txt）
        if not torch.all(torch.isfinite(weights)) or torch.any(weights < 0):
            print("Warning: Invalid weights in sampling")
            weights = torch.ones_like(weights)
        
        # 检查索引有效性，防止索引越界
        valid_indices = torch.clamp(batch_indices, 0, self.buffer.size - 1)
        
        # 获取采样数据
        states = self.buffer.states[valid_indices]
        actions = self.buffer.actions[valid_indices]
        rewards = self.buffer.rewards[valid_indices]
        next_states = self.buffer.next_states[valid_indices]
        dones = self.buffer.dones[valid_indices]
        
        return states, actions, rewards, next_states, dones, weights, batch_indices

    def update_priorities(self, indices, td_errors):
        """更新采样经验的优先级（根据修改建议.txt优化）"""
        # 检查输入参数的有效性（根据修改建议.txt）
        if not isinstance(indices, torch.Tensor) or not isinstance(td_errors, torch.Tensor):
            print("Warning: Invalid input types in update_priorities")
            return
            
        if len(indices) != len(td_errors):
            print("Warning: Mismatched indices and td_errors lengths")
            return
            
        if not torch.all(torch.isfinite(indices)) or torch.any(indices < 0):
            print("Warning: Invalid indices in update_priorities")
            return
            
        if not torch.all(torch.isfinite(td_errors)):
            print("Warning: Invalid td_errors in update_priorities")
            td_errors = torch.ones_like(td_errors) * 1e-6
            
        self.buffer.update_priorities(indices, td_errors)

    def save(self, filepath):
        self.buffer.save(filepath)

    def load(self, filepath):
        self.buffer.load(filepath)

    @property
    def size(self):
        return self.buffer.size

    def __len__(self):
        """返回缓冲区大小（根据修改建议.txt优化）"""
        # 检查缓冲区大小的有效性（根据修改建议.txt）
        buffer_len = self.buffer.size
        if not isinstance(buffer_len, int) or buffer_len < 0:
            print("Warning: Invalid buffer length")
            return 0
        return buffer_len
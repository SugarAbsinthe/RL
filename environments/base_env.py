import numpy as np
import random
from collections import deque


class BaseEnv:
    def __init__(self, config):
        """
        初始化基础环境类

        参数:
            config (dict): 环境配置参数
        """
        # 环境参数
        self.num_edge_servers = config.get('num_edge_servers', 12)  # 边缘服务器数量 (默认为12)
        self.compute_capacity = config.get('compute_capacity', 500)  # 边缘服务器计算能力 (MIPS)
        self.num_devices = config.get('num_devices', 200)  # 设备数量 (默认为200)
        self.bandwidth = config.get('bandwidth', 50)  # 边缘服务器间带宽 (Mbps)
        self.transmission_delay = config.get('transmission_delay', 10)  # 传输延迟 (ms)
        self.alpha = config.get('alpha', 1)  # 任务完成时间的权重
        self.beta = config.get('beta', 2)  # 任务完成时间方差的权重

        # 初始化边缘服务器
        self.edge_servers = {
            'master': {
                'available_compute': self.compute_capacity,
                'buffer': deque(),
            }
        }
        for i in range(self.num_edge_servers - 1):
            self.edge_servers[f'worker_{i}'] = {
                'available_compute': self.compute_capacity,
                'buffer': deque(),
            }

        # 初始化设备
        self.devices = [f'device_{i}' for i in range(self.num_devices)]

        # 初始化任务队列
        self.task_queue = []

        # 状态空间
        self.state_size = self._get_state_size()

        # 动作空间
        self.action_space = list(range(self.num_edge_servers - 1))  # 可选的工作边缘服务器索引

        # 日志记录
        self.logs = {
            'completion_times': [],
            'rewards': []
        }

    def _get_state_size(self):
        """
        计算状态空间的维度

        返回:
            tuple: 状态空间的维度
        """
        # 状态空间包括:
        # - 每个工作边缘服务器的计算容量 (1)
        # - 每个工作边缘服务器的可用计算资源 (1)
        # - 每个工作边缘服务器之间的可用带宽 (1)
        # - 每个工作边缘服务器的缓冲区长度 (1)
        # - 平均任务完成时间 (1)
        # - 任务大小 (1)
        # - 任务传输大小 (1)
        state_size = (
                1 +  # 平均任务完成时间
                1 +  # 任务大小
                1 +  # 任务传输大小
                (self.num_edge_servers - 1) * 4  # 每个工作边缘服务器的4个特征
        )
        return state_size

    def reset(self):
        """
        重置环境状态

        返回:
            np.ndarray: 初始状态
        """
        # 重置边缘服务器
        for server in self.edge_servers.values():
            server['available_compute'] = self.compute_capacity
            server['buffer'].clear()

        # 重置任务队列
        self.task_queue = []

        # 重置日志
        self.logs['completion_times'] = []
        self.logs['rewards'] = []

        # 生成初始状态
        return self._get_state()

    def _generate_task(self):
        """
        生成新任务 (遵循泊松分布)

        返回:
            dict: 任务信息
        """
        task_size = random.randint(100, 500)  # 任务大小 (KB)
        compute_demand = random.randint(100, 500)  # 计算需求 (MI)
        return {
            'id': len(self.task_queue),
            'size': task_size,
            'compute_demand': compute_demand,
            'transmission_size': task_size * 0.8  # 传输大小 (假设为任务大小的80%)
        }

    def _get_state(self):
        """
        获取当前状态

        返回:
            np.ndarray: 当前状态向量
        """
        state = []

        # 1. 平均任务完成时间
        avg_completion_time = np.mean(self.logs['completion_times']) if self.logs['completion_times'] else 0
        state.append(avg_completion_time)

        # 2. 当前任务大小 (如果队列为空，则为0)
        current_task = self.task_queue[0] if self.task_queue else None
        state.append(current_task['size'] if current_task else 0)

        # 3. 当前任务传输大小
        state.append(current_task['transmission_size'] if current_task else 0)

        # 4. 工作边缘服务器状态
        for server_id in list(self.edge_servers.keys())[1:]:  # 跳过主边缘服务器
            server = self.edge_servers[server_id]
            state.append(self.compute_capacity)  # 计算容量
            state.append(server['available_compute'])  # 可用计算资源
            state.append(self.bandwidth)  # 可用带宽
            state.append(len(server['buffer']))  # 缓冲区长度

        return np.array(state, dtype=np.float32)

    def _calculate_completion_time(self, task, target_server_id):
        """
        计算任务完成时间

        参数:
            task (dict): 任务信息
            target_server_id (str): 目标边缘服务器ID

        返回:
            float: 任务完成时间
        """
        # 1. 处理时间 (T_proc)
        server = self.edge_servers[target_server_id]
        processing_time = task['compute_demand'] / server['available_compute']

        # 2. 传输时间 (T_trans)
        transmission_time = task['transmission_size'] / self.bandwidth

        # 3. 等待时间 (T_wait)
        waiting_time = sum(
            t['compute_demand'] / server['available_compute']
            for t in server['buffer']
        )

        return processing_time + transmission_time + waiting_time

    def _calculate_reward(self, completion_time):
        """
        计算奖励

        根据修改建议.txt，使用论文公式：R = - (α * T_j + β * |T_j - T_avg|)
        不对奖励进行归一化或限制范围

        参数:
            completion_time (float): 任务完成时间

        返回:
            float: 奖励值
        """
        # 确保完成时间为有效值
        completion_time = max(0.001, float(completion_time))
        
        if self.logs['completion_times']:
            # 计算平均完成时间
            T_avg = float(np.mean(self.logs['completion_times']))
            T_avg = max(0.001, T_avg)
        else:
            # 第一条任务时，使用合理的默认值
            T_avg = 1.0
        
        # 计算绝对偏差（论文公式）
        abs_deviation = abs(completion_time - T_avg)
        
        # 计算基础奖励（论文公式：R = - (alpha * T_j + beta * |T_j - T_avg|)）
        reward = - (self.alpha * completion_time + self.beta * abs_deviation)
        
        # 不限制奖励范围，让奖励值反映真实的性能差异
        # 但添加数值稳定性检查，防止极端值
        if math.isnan(reward) or math.isinf(reward):
            print(f"Warning: Invalid reward value: {reward}, completion_time: {completion_time}, T_avg: {T_avg}")
            reward = -10.0  # 使用合理的默认值
        
        return float(reward)

    def step(self, action):
        """
        执行一步动作

        参数:
            action (int): 选择的动作索引 (对应工作边缘服务器索引)

        返回:
            tuple: (next_state, reward, done, info)
        """
        # 1. 生成新任务
        new_task = self._generate_task()
        self.task_queue.append(new_task)

        # 2. 选择目标边缘服务器
        target_server_id = f'worker_{action}'

        # 3. 计算任务完成时间
        completion_time = self._calculate_completion_time(new_task, target_server_id)

        # 4. 更新边缘服务器状态
        server = self.edge_servers[target_server_id]
        server['buffer'].append(new_task)
        server['available_compute'] -= new_task['compute_demand']

        # 5. 记录任务完成时间
        self.logs['completion_times'].append(completion_time)

        # 6. 计算奖励
        reward = self._calculate_reward(completion_time)
        self.logs['rewards'].append(reward)

        # 7. 获取下一个状态
        next_state = self._get_state()

        # 8. 检查是否完成 (这里设置为永不终止)
        done = False

        # 9. 附加信息
        info = {
            'completion_time': completion_time,
            'reward': reward
        }

        return next_state, reward, done, info
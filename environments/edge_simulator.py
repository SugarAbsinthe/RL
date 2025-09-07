# environments/edge_simulator.py
# -*- coding: utf-8 -*-

import numpy as np
import random
import math
from collections import deque
from typing import Dict, List, Tuple, Optional

from environments.task_generator import TaskGenerator


class EdgeComputingEnv:
    """
    边缘计算环境模拟器
    - 支持：任务到达、排队、处理；按服务器带宽/时延/算力计算处理时间、传输时间与等待时间
    - 奖励：严格按照论文的“绝对偏差”形式 R = - (α * T_j + β * |T_j - T_avg|)
    """

    def __init__(self,
                 num_servers: int,
                 num_devices: int,
                 computing_capacity: float,
                 network_bandwidth: float,
                 max_tasks: int,
                 task_generator_config: Dict,
                 network_delay: float = 10.0,   # ms（若你配置中名为 transmission_delay，请在调用处传入）
                 alpha: float = 1.0,
                 beta: float = 2.0,
                 time_step: float = 100.0,      # ms
                 max_episode_time: float = 600000  # ms
                 ):
        # 初始化episode计数器
        self._current_episode = 0
        """
        参数
        ----
        num_servers: 边缘服务器数量（包含主/工作节点）
        num_devices: 设备数量（本实现仅用于规模参考）
        computing_capacity: 每台服务器计算能力上限（MIPS）
        network_bandwidth: 服务器间带宽（Mbps）
        max_tasks: 本 Episode 允许处理的最大任务量（防止无限增长）
        task_generator_config: 任务生成器配置（到达率、任务大小、计算量等）
        network_delay: 基础传输延迟（ms）
        alpha, beta: 奖励函数权重
        time_step: 仿真步长（秒）
        max_episode_time: 每个 Episode 最长时长（秒）
        """
        # 环境参数
        self.num_servers = int(num_servers)
        self.num_devices = int(num_devices)
        self.capacity_per_server_mips = float(computing_capacity)
        self.bandwidth_mbps = float(network_bandwidth)
        self.transmission_delay_ms = float(network_delay)

        self.alpha = float(alpha)
        self.beta = float(beta)
        self.time_step = float(time_step)
        self.max_episode_time = float(max_episode_time)

        self.max_tasks = int(max_tasks)
        self.total_arrived_tasks = 0
        self.total_finished_tasks = 0

        # 服务器状态
        self.edge_servers: Dict[str, Dict] = self._initialize_edge_servers()

        # 任务生成器（假定输出字段：data_size(KB), compute_demand(MI)）
        self.task_generator = TaskGenerator(task_generator_config)

        # 时间与日志
        self.current_time = 0.0  # ms
        self.logs = {
            'completion_times': [],     # 每个完成任务的 T_j（ms）
            'rewards': [],              # 每次完成任务时的即时奖励
            'server_utilization': {sid: [] for sid in self.edge_servers.keys()}
        }

        # 初始状态
        self._state_cache = self._get_state()
        
        # 初始化时间统计列表
        self._processing_times = []
        self._transmission_times = []
        self._waiting_times = []
        
        # 动作空间：服务器索引
        self.action_space = list(range(self.num_servers))

    # -------------------------
    # 基础构件
    # -------------------------

    def _initialize_edge_servers(self) -> Dict[str, Dict]:
        """
        初始化服务器：每台服务器有固定算力上限、当前可用算力、排队缓冲与当前处理任务
        """
        servers = {}
        for i in range(self.num_servers):
            sid = f"srv_{i}"
            servers[sid] = {
                'capacity_mips': self.capacity_per_server_mips,  # 算力上限
                'available_mips': self.capacity_per_server_mips, # 当前可用算力（如需共享，可在调度后更新）
                'buffer': deque(),          # 等待队列（存原始任务字典）
                'current_task': None,       # 正在处理的任务（含剩余处理时间等）
                'remaining_time_ms': 0.0,   # 当前任务剩余处理时间（ms）
            }
        return servers

    def reset(self) -> np.ndarray:
        """
        重置环境，返回初始状态
        """
        self.edge_servers = self._initialize_edge_servers()
        self.current_time = 0.0
        self.total_arrived_tasks = 0
        self.total_finished_tasks = 0
        self.logs = {
            'completion_times': [],
            'rewards': [],
            'server_utilization': {sid: [] for sid in self.edge_servers.keys()}
        }
        # 添加任务生成器重置（修复第二个episode奖励为0的问题）
        self.task_generator.reset()
        # 重置时间统计列表
        self._processing_times = []
        self._transmission_times = []
        self._waiting_times = []
        # 重置调试计数器，确保每个episode开始时step计数从0开始
        self._debug_counter = 0
        # 更新episode计数器
        self._current_episode += 1
        self._state_cache = self._get_state()
        return self._state_cache

    # -------------------------
    # 状态、时延与奖励
    # -------------------------

    def _get_state(self) -> np.ndarray:
        """
        构造状态向量（根据配置文件设置为47维）
        结构示意：
        [avg_T(ms), total_in_system,
         buffers(11台服务器队列长度)(11),
         server_utilization(11台服务器利用率)(11),
         server_remaining_time(11台服务器剩余处理时间)(11),
         avg_processing_time, avg_transmission_time, avg_waiting_time,
         total_tasks_processed, total_tasks_arrived]  -> 共 1+1+11+11+11+3+2+1=47
        """
        avg_T = np.mean(self.logs['completion_times']) if self.logs['completion_times'] else 0.0
        total_in_system = sum(len(s['buffer']) + (1 if s['current_task'] else 0)
                              for s in self.edge_servers.values())

        # 每台服务器队列长度
        buffer_lens = []
        for i in range(self.num_servers):
            buffer_lens.append(len(self.edge_servers[f"srv_{i}"]['buffer']))

        # 每台服务器利用率
        server_utils = []
        for i in range(self.num_servers):
            server = self.edge_servers[f"srv_{i}"]
            capacity = server['capacity_mips']
            used = capacity - server['available_mips']
            utilization = used / capacity if capacity > 0 else 0.0
            server_utils.append(utilization)

        # 每台服务器剩余处理时间
        remaining_times = []
        for i in range(self.num_servers):
            server = self.edge_servers[f"srv_{i}"]
            remaining_times.append(server['remaining_time_ms'])

        # 平均处理时间、传输时间和等待时间
        if hasattr(self, '_processing_times') and self._processing_times:
            avg_processing_time = np.mean(self._processing_times)
        else:
            avg_processing_time = 0.0
            
        if hasattr(self, '_transmission_times') and self._transmission_times:
            avg_transmission_time = np.mean(self._transmission_times)
        else:
            avg_transmission_time = 0.0
            
        if hasattr(self, '_waiting_times') and self._waiting_times:
            avg_waiting_time = np.mean(self._waiting_times)
        else:
            avg_waiting_time = 0.0

        # 总任务数统计
        total_tasks_processed = self.total_finished_tasks
        total_tasks_arrived = self.total_arrived_tasks

        # 添加调试信息，只在每200步输出一次，只保留关键两行
        if not hasattr(self, '_debug_counter'):
            self._debug_counter = 0
        self._debug_counter += 1
        
        if self._debug_counter % 200 == 0:
            # 计算过去200步的统计信息
            recent_arrivals = self.total_arrived_tasks - getattr(self, '_last_arrived_tasks', 0)
            recent_finished = self.total_finished_tasks - getattr(self, '_last_finished_tasks', 0)
            
            # 计算平均处理、传输和等待时间（秒）
            avg_processing_time_s = np.mean(self._processing_times[-200:]) / 1000.0 if self._processing_times else 0.0
            avg_transmission_time_s = np.mean(self._transmission_times[-200:]) / 1000.0 if self._transmission_times else 0.0
            avg_waiting_time_s = np.mean(self._waiting_times[-200:]) / 1000.0 if self._waiting_times else 0.0
            
            # 计算QoE指标（基于完成时间）
            if self.logs['completion_times']:
                recent_completion_times = [ct/1000.0 for ct in self.logs['completion_times'][-200:]]
                avg_completion_time_s = np.mean(recent_completion_times) if recent_completion_times else 0.0
                # 简单QoE计算：1/(1+avg_completion_time)，值越高表示体验越好
                qoe = 1.0 / (1.0 + avg_completion_time_s)
            else:
                qoe = 0.0
            
            # 获取最近一次选择的动作（服务器ID），如果没有则为N/A
            last_action = getattr(self, '_last_action', None)
            action_str = f"srv_{last_action}" if last_action is not None else "N/A"
            
            # 输出一行关键信息，包含所有要求的字段
            print(f"Episode {self._current_episode}/300 step:{self._debug_counter} sim_t_s:{self.current_time:.2f} arrivals_200:{recent_arrivals} done_200:{recent_finished} T_proc_mean_s:{avg_processing_time_s:.3f} T_trans_mean_s:{avg_transmission_time_s:.3f} QoE:{qoe:.3f} act_top1:{action_str}")
            
            # 更新上一次的计数器
            self._last_arrived_tasks = self.total_arrived_tasks
            self._last_finished_tasks = self.total_finished_tasks
        
        # 构建状态向量，动态计算维度
        # 基础维度：3(全局状态) + num_servers*4(服务器状态) = 3 + num_servers*4
        # 根据论文公式(7)计算：3类全局状态 + 11台服务器×4类状态 = 47
        # 总维度 = 3 + num_servers*4
        
        # 添加服务器平均负载、最大负载、负载标准差等额外统计信息
        avg_server_load = np.mean(server_utils) if server_utils else 0.0
        max_server_load = np.max(server_utils) if server_utils else 0.0
        std_server_load = np.std(server_utils) if server_utils else 0.0
        
        avg_buffer_len = np.mean(buffer_lens) if buffer_lens else 0.0
        max_buffer_len = np.max(buffer_lens) if buffer_lens else 0.0
        std_buffer_len = np.std(buffer_lens) if buffer_lens else 0.0
        
        # 添加系统整体效率指标
        system_efficiency = total_tasks_processed / max(1, total_tasks_arrived)
        
        # 根据论文公式(7)构建47维状态向量
        # 3类全局状态 + 11台服务器×4类状态 = 47
        state = np.array([avg_T, total_in_system, system_efficiency] + 
                         buffer_lens + 
                         server_utils + 
                         remaining_times + 
                         [avg_processing_time, avg_transmission_time, avg_waiting_time] +
                         [total_tasks_processed, total_tasks_arrived] +
                         [avg_server_load, max_server_load, std_server_load] +
                         [avg_buffer_len, max_buffer_len, std_buffer_len],
                         dtype=np.float32)
        
        # 计算期望的状态向量维度
        # 3类全局状态 + 11台服务器×4类状态 = 47
        expected_dim = 3 + self.num_servers * 4
            
        # 确保状态向量维度正确
        if len(state) != expected_dim:
            print(f"Warning: State vector length is {len(state)}, expected {expected_dim}. Resizing...")
            if len(state) < expected_dim:
                # 填充到期望维度
                padding = np.zeros(expected_dim - len(state), dtype=np.float32)
                state = np.concatenate([state, padding])
            else:
                # 截断到期望维度
                state = state[:expected_dim]
        
        return state

    def _calculate_completion_time(self, task: Dict, target_server_id: str) -> float:
        """
        计算任务完成时间 T_j（ms），包含：
        - 处理时间（MI / MIPS -> s -> ms）
        - 传输时间（KB -> Kb / Mbps -> s -> ms + 固定时延）
        - 等待时间（队列中在它之前任务的处理时间之和）
        
        修改点（根据修改建议.txt）：
        1. 只计边缘-边缘传输，不计设备-边缘无线侧时延
        2. 时间单位统一为秒
        """
        server = self.edge_servers[target_server_id]

        # 1) 处理时间（ms）- 使用真实的处理能力
        effective_capacity = server['capacity_mips']  # 使用真实的处理能力
        processing_time_ms = (task['compute_demand'] / effective_capacity) * 1000.0
        
        # 不限制处理时间，让环境自然反映任务复杂度

        # 2) 传输时间（ms）- 只计边缘-边缘传输，不计设备-边缘无线侧时延
        effective_bandwidth = self.bandwidth_mbps  # 使用真实带宽
        data_mb = float(task.get('data_size', 0.0))           # MB
        data_mbit = data_mb * 8.0                             # Mb
        transmission_ms = (data_mbit / effective_bandwidth)
        # 不添加设备-边缘无线侧时延，只保留边缘-边缘传输时延
        # transmission_ms += self.transmission_delay_ms  # 注释掉这行，不计设备-边缘无线侧时延
        
        # 不限制传输时间，让环境自然反映网络状况

        # 3) 等待时间（ms）：队列里"在它之前"的任务累计处理时间
        waiting_ms = 0.0
        for q_task in server['buffer']:
            waiting_ms += (q_task['compute_demand'] / effective_capacity) * 1000.0
        
        # 不限制等待时间，让环境自然反映队列长度

        # 4) 总完成时间
        total_ms = processing_time_ms + transmission_ms + waiting_ms
        
        # 记录处理时间、传输时间和等待时间到列表中
        self._processing_times.append(processing_time_ms)
        self._transmission_times.append(transmission_ms)
        self._waiting_times.append(waiting_ms)
        
        # 限制列表长度，防止内存无限增长
        max_history = 1000
        if len(self._processing_times) > max_history:
            self._processing_times = self._processing_times[-max_history:]
        if len(self._transmission_times) > max_history:
            self._transmission_times = self._transmission_times[-max_history:]
        if len(self._waiting_times) > max_history:
            self._waiting_times = self._waiting_times[-max_history:]
        
        return float(total_ms)

    def _calculate_reward(self, completion_time_ms: float) -> float:
        """
        论文原式奖励函数：R = - (alpha * T_j + beta * |T_j - T_avg|)
        注意：统一使用"秒"为时间单位，去掉任何 Sigmoid/归一化映射，保持相对量纲与梯度尺度。
        """
        # 当前任务完成时间（秒）
        completion_time_sec = max(1e-3, float(completion_time_ms) / 1000.0)

        # 历史平均完成时间（秒）
        if self.logs['completion_times']:
            recent = [ct/1000.0 for ct in self.logs['completion_times'][-200:]]
            T_avg = max(1e-3, float(np.mean(recent))) if len(recent) > 0 else completion_time_sec
        else:
            T_avg = completion_time_sec

        abs_deviation = abs(completion_time_sec - T_avg)

        # 论文原式（保持负号，时间越小惩罚越小，奖励越接近0）
        raw_reward = - (self.alpha * completion_time_sec + self.beta * abs_deviation)

        # 数值健壮性：避免极端溢出（不做 Sigmoid）
        if math.isnan(raw_reward) or math.isinf(raw_reward):
            print(f"Warning: Invalid raw reward value: {raw_reward}, T={completion_time_sec}, T_avg={T_avg}")
            raw_reward = - (self.alpha * completion_time_sec)  # 回退为简单项
            
        # 打印奖励计算信息
        print(f"奖励计算: T_j={completion_time_ms}ms, T_avg={T_avg*1000}ms, "
              f"T_var={abs_deviation*1000}ms, R={raw_reward:.6f}")

        return float(raw_reward)

    # -------------------------
    # 主循环：step
    # -------------------------

    def step(self, action: Optional[int] = None) -> Tuple[np.ndarray, float, bool, Dict]:
        """
        执行一步环境推进：
        1) 时间推进
        2) 新任务到达（可选地根据 action 把新任务派发到目标服务器）
        3) 推进各服务器正在处理的任务；若完成则记录 T_j 与 reward
        4) 返回 (next_state, reward, done, info)
        """
        # 1) 时间推进
        self.current_time += self.time_step
        step_reward = 0.0

        # 2) 生成新任务（以毫秒为时间轴），并根据 action 分配到指定服务器
        new_task = self.task_generator.generate_task(self.current_time)
        if new_task and self.total_arrived_tasks < self.max_tasks:
            self.total_arrived_tasks += 1
            # 记录到达时间（ms）
            new_task['arrival_time_ms'] = self.current_time
            # 缺省补齐字段名（兼容不同任务生成器）
            new_task.setdefault('data_size', new_task.get('size_mb', 0.0))
            new_task.setdefault('compute_demand', new_task.get('compute_mi', 0.0))

            # 将任务派发到 action 指定的服务器；若 action 为空则简单均匀随机
            if action is None:
                target_idx = random.randint(0, self.num_servers - 1)
            else:
                target_idx = int(np.clip(action, 0, self.num_servers - 1))
            target_sid = f"srv_{target_idx}"
            self.edge_servers[target_sid]['buffer'].append(new_task)
            
            # 记录选择的动作，用于输出显示
            self._last_action = target_idx

        # 3) 更新各服务器的处理进度；统计“本步完成任务”的奖励
        finished_rewards = self._update_server_processing_and_collect_rewards()
        if finished_rewards:
            step_reward = float(np.sum(finished_rewards))

        # 4) 组装 next_state / done / info
        next_state = self._get_state()
        done = (self.current_time >= self.max_episode_time) or (self.total_finished_tasks >= self.max_tasks)
        info = {
            'current_time': self.current_time,
            'finished_this_step': len(finished_rewards),
            'total_finished': self.total_finished_tasks,
            'total_arrived': self.total_arrived_tasks,
        }
        return next_state, step_reward, bool(done), info

    # -------------------------
    # 内部：推进处理、出队入队
    # -------------------------

    def _update_server_processing_and_collect_rewards(self) -> List[float]:
        """
        推进所有服务器的处理状态：
        - 若服务器“空闲且有队列”，取队首任务并计算其处理所需剩余时间
        - 消耗 time_step 对应的 ms
        - 若某任务完成：记录 completion_time、计算 reward 并返回
        """
        ms_slice = self.time_step
        rewards_this_step: List[float] = []

        for sid, server in self.edge_servers.items():
            # 若空闲且有队列：取一个新任务开始处理
            if server['current_task'] is None and server['buffer']:
                task = server['buffer'].popleft()
                # 记录开始处理时间（ms）
                task['start_process_ms'] = self.current_time
                # 计算"从现在派发到该服务器"的完成时间（包含等待/传输等）
                Tj_ms = self._calculate_completion_time(task, sid)
                # 为了逐步推进，我们只设置"剩余处理时间"：这里取"纯处理时间"
                # 传输/等待在入队计算过；当前只剩处理环节推进
                effective_capacity = server['capacity_mips']  # 使用真实的处理能力
                pure_proc_ms = (task['compute_demand'] / effective_capacity) * 1000.0
                server['current_task'] = task
                server['remaining_time_ms'] = pure_proc_ms

            # 推进当前任务 - 使用真实的时间步长
            effective_ms_slice = ms_slice  # 使用真实的时间步长，不加速
            if server['current_task'] is not None:
                server['remaining_time_ms'] = max(0.0, server['remaining_time_ms'] - effective_ms_slice)

                # 若完成
                if server['remaining_time_ms'] <= 1e-9:
                    finished_task = server['current_task']
                    server['current_task'] = None
                    server['remaining_time_ms'] = 0.0

                    # 计算真实完成时间：完成时刻 - 到达时刻
                    finish_ms = self.current_time
                    arrival_ms = float(finished_task.get('arrival_time_ms', finish_ms))
                    completion_time_ms = max(0.0, finish_ms - arrival_ms)

                    # 不限制完成时间，让环境自然反映任务处理情况
                    completion_time_ms = max(1.0, completion_time_ms)  # 最小1ms
                    
                    # 计算实际处理时间和传输时间
                    effective_capacity = server['capacity_mips']  # 使用真实的处理能力
                    actual_processing_time_ms = (finished_task['compute_demand'] / effective_capacity) * 1000.0
                    effective_bandwidth = self.bandwidth_mbps  # 使用真实带宽
                    data_mb = float(finished_task.get('data_size', 0.0))           # MB
                    data_mbit = data_mb * 8.0                             # Mb
                    actual_transmission_time_ms = (data_mbit / effective_bandwidth)
                    
                    # 记录实际处理时间和传输时间
                    self._processing_times.append(actual_processing_time_ms)
                    self._transmission_times.append(actual_transmission_time_ms)
                    
                    # 限制列表长度，防止内存无限增长
                    max_history = 1000
                    if len(self._processing_times) > max_history:
                        self._processing_times = self._processing_times[-max_history:]
                    if len(self._transmission_times) > max_history:
                        self._transmission_times = self._transmission_times[-max_history:]

                    # 记录完成时间
                    self.logs['completion_times'].append(completion_time_ms)
                    self.total_finished_tasks += 1

                    # 计算奖励（绝对偏差）
                    r = self._calculate_reward(completion_time_ms)
                    self.logs['rewards'].append(r)
                    rewards_this_step.append(r)

            # 记录服务器利用率（简单近似：有任务处理视为1，否则为0）
            util = 1.0 if server['current_task'] is not None else 0.0
            self.logs['server_utilization'][sid].append(util)

        return rewards_this_step

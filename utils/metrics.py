import numpy as np
import math


def calculate_qoe(completion_times, alpha=1.0, beta=2.0):
    """
    计算QoE值（根据论文定义修正）
    
    参数:
        completion_times: 任务完成时间列表（单位：毫秒）
        alpha: 任务完成时间的权重因子（论文默认值1.0）
        beta: 完成时间差异的权重因子（论文默认值2.0）
    
    返回:
        float: QoE值（正向指标，值越高表示性能越好）
    
    修改点（根据论文定义）:
    1. 统一使用毫秒作为时间单位
    2. QoE = -R，其中R是论文中的奖励值
    3. 不对QoE进行归一化或限制范围
    4. 使用6位小数精度打印
    5. 修正QoE计算公式，使其符合论文定义
    """
    if not completion_times:
        return 0.0
    
    # 使用毫秒作为时间单位
    completion_times_ms = np.array(completion_times)
    
    # 计算平均完成时间（毫秒）
    avg_completion = np.mean(completion_times_ms)
    
    # 计算完成时间差异（T_var）（毫秒）
    variations = np.abs(completion_times_ms - avg_completion)
    avg_variation = np.mean(variations)
    
    # 根据论文公式6: R = -(α * T_j + β * T_var)
    # QoE = -R，使QoE成为正向指标（值越高表示性能越好）
    # 直接使用毫秒单位，不进行缩放
    qoe = alpha * avg_completion + beta * avg_variation
    
    # 打印QoE计算信息，使用6位小数精度
    print(f"QoE计算: T_j={avg_completion}ms, T_avg={avg_completion}ms, "
          f"T_var={avg_variation}ms, QoE={qoe:.6f}")
    
    # 添加数值稳定性检查
    if math.isnan(qoe) or math.isinf(qoe):
        print(f"Warning: Invalid QoE value: {qoe}, avg_completion: {avg_completion}, avg_variation: {avg_variation}")
        return 0.0
    
    return qoe


class MetricsCalculator:
    def __init__(self, alpha=1.0, beta=2.0):
        """
        初始化指标计算器

        Args:
            alpha (float): 任务完成时间的权重因子（默认值1.0）
            beta (float): 完成时间差异的权重因子（默认值2.0）
        """
        self.alpha = alpha
        self.beta = beta
        self.reset()

    def reset(self):
        """重置所有指标计数器"""
        self.completion_times = []
        self.processing_times = []
        self.transmission_times = []
        self.waiting_times = []
        self.task_sizes = []
        self.compute_sizes = []

    # 添加类型提示和异常处理
    def add_task_metrics(self,
                        task_size: float,
                        compute_size: float,
                        proc_time: float,
                        trans_time: float,
                        wait_time: float):
        if any(v < 0 for v in [proc_time, trans_time, wait_time]):
            raise ValueError("Time metrics must be non-negative")

        # 使用numpy数组代替列表提高性能
        self.processing_times = np.append(self.processing_times, proc_time)
        self.task_sizes.append(task_size)
        self.compute_sizes.append(compute_size)
        self.transmission_times.append(trans_time)
        self.waiting_times.append(wait_time)
        self.completion_times.append(proc_time + trans_time + wait_time)

    def calculate_completion_time_variation(self):
        """
        计算完成时间差异（T_var）

        Returns:
            np.array: 每个任务的完成时间差异
        """
        if not self.completion_times:
            return np.array([])

        avg_completion = np.mean(self.completion_times)
        return np.abs(np.array(self.completion_times) - avg_completion)

    def calculate_reward(self):
        """
        计算QoE奖励值（R）

        Returns:
            float: 当前所有任务的奖励值
        """
        if not self.completion_times:
            return 0.0

        completion_times = np.array(self.completion_times)
        variation = self.calculate_completion_time_variation()

        # 根据公式(6): R = -(α * T_j + β * T_var)，时间单位为毫秒
        reward = -np.sum(self.alpha * completion_times + self.beta * variation)
        return reward

    def calculate_qoe(self):
        """
        计算整体QoE值（根据论文定义修正）

        Returns:
            float: 当前所有任务的QoE值（正向指标，值越高表示性能越好）
        
        修改点（根据论文定义）:
        1. QoE = -R，其中R是论文中的奖励值
        2. 不对QoE进行归一化或限制范围
        3. 修正QoE计算公式，使其符合论文定义
        """
        if not self.completion_times:
            return 0.0

        # 计算平均完成时间（毫秒）
        completion_times = np.array(self.completion_times)
        avg_completion = np.mean(completion_times)
        
        # 计算完成时间差异（T_var）（毫秒）
        variations = np.abs(completion_times - avg_completion)
        avg_variation = np.mean(variations)
        
        # 根据论文公式6: R = -(α * T_j + β * T_var)
        # QoE = -R，使QoE成为正向指标（值越高表示性能越好）
        # 直接使用毫秒单位，不进行缩放
        qoe = self.alpha * avg_completion + self.beta * avg_variation
        
        # 添加数值稳定性检查
        if math.isnan(qoe) or math.isinf(qoe):
            print(f"Warning: Invalid QoE value in MetricsCalculator: {qoe}")
            return 0.0
            
        return qoe

    def calculate_average_metrics(self):
        """
        计算所有任务的平均指标

        Returns:
            dict: 包含各种平均指标的字典
        """
        if not self.completion_times:
            return {}

        return {
            'avg_completion_time': np.mean(self.completion_times),
            'avg_processing_time': np.mean(self.processing_times),
            'avg_transmission_time': np.mean(self.transmission_times),
            'avg_waiting_time': np.mean(self.waiting_times),
            'avg_task_size': np.mean(self.task_sizes),
            'avg_compute_size': np.mean(self.compute_sizes),
            'completion_time_variation': np.mean(self.calculate_completion_time_variation()),
            'task_count': len(self.completion_times)
        }

    def calculate_throughput(self, episode_duration):
        """
        计算系统吞吐量（任务/秒）

        Args:
            episode_duration (float): 整个训练周期的时间（秒）

        Returns:
            float: 系统吞吐量（任务/秒）
        """
        if episode_duration <= 0 or not self.completion_times:
            return 0.0

        return len(self.completion_times) / episode_duration

    def calculate_resource_utilization(self, server_capacities):
        """
        计算边缘服务器资源利用率

        Args:
            server_capacities (list): 各服务器的计算资源容量（MIPS）

        Returns:
            tuple: (平均利用率, 各服务器利用率列表)
        """
        if not server_capacities:
            return 0.0, []

        # 计算每个服务器的利用率
        utilizations = []
        for capacity in server_capacities:
            if capacity > 0:
                # 假设处理时间反映了资源使用情况
                avg_proc_time = np.mean(self.processing_times) if self.processing_times else 0
                utilization = min(1.0, avg_proc_time * 1000 / capacity)  # 转换为利用率百分比
                utilizations.append(utilization)

        return np.mean(utilizations), utilizations


# 使用示例
if __name__ == "__main__":
    # 初始化指标计算器（使用论文IV.A中的权重参数）
    metrics = MetricsCalculator(alpha=1.0, beta=2.0)

    # 添加任务指标（模拟数据）
    metrics.add_task_metrics(task_size=400, compute_size=400,
                             proc_time=0.8, trans_time=0.2, wait_time=0.1)
    metrics.add_task_metrics(task_size=350, compute_size=450,
                             proc_time=0.9, trans_time=0.15, wait_time=0.2)
    metrics.add_task_metrics(task_size=450, compute_size=350,
                             proc_time=0.7, trans_time=0.25, wait_time=0.05)

    # 计算各项指标
    avg_metrics = metrics.calculate_average_metrics()
    reward = metrics.calculate_reward()
    qoe = metrics.calculate_qoe()

    print("平均指标:")
    for key, value in avg_metrics.items():
        print(f"{key}: {value:.4f}")

    print(f"\n奖励值: {reward:.4f}")
    print(f"QoE值: {qoe:.4f}")

    # 计算吞吐量（假设整个训练周期为10分钟）
    throughput = metrics.calculate_throughput(episode_duration=10 * 60)
    print(f"系统吞吐量: {throughput:.4f} 任务/秒")

    # 计算资源利用率（假设有3个服务器，容量均为500 MIPS）
    avg_util, server_utils = metrics.calculate_resource_utilization([500, 500, 500])
    print(f"平均资源利用率: {avg_util * 100:.2f}%")
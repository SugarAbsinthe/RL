import numpy as np
import random
import pandas as pd
import os


class TaskGenerator:
    def __init__(self, config):
        """
        初始化任务生成器

        参数:
            config (dict): 配置参数
        """
        # 任务生成参数
        self.arrival_rate = config.get('arrival_rate', 10)  # 任务到达率 (tasks/sec)
        self.min_data_size = config.get('min_data_size', 0.1)  # 最小任务大小 (MB)
        self.max_data_size = config.get('max_data_size', 0.5)  # 最大任务大小 (MB)
        self.min_compute_demand = config.get('min_compute_demand', 100)  # 最小计算需求 (MI)
        self.max_compute_demand = config.get('max_compute_demand', 500)  # 最大计算需求 (MI)
        self.transmission_ratio = config.get('transmission_ratio', 0.8)  # 传输大小占比
        
        # CSV文件路径
        self.csv_file_path = config.get('csv_file_path', None)
        
        # 任务计数器
        self.task_counter = 0
        self.next_arrival_time = 0.0
        
        # 从CSV文件加载的任务数据
        self.tasks_from_csv = []
        self.current_task_index = 0
        
        # 如果指定了CSV文件路径，则加载任务数据
        if self.csv_file_path and os.path.exists(self.csv_file_path):
            self.load_tasks_from_csv()

    def reset(self):
        """
        重置任务生成器状态
        """
        self.task_counter = 0
        self.next_arrival_time = 0.0
        self.current_task_index = 0
        
    def load_tasks_from_csv(self):
        """
        从CSV文件加载任务数据
        """
        try:
            # 读取CSV文件
            df = pd.read_csv(self.csv_file_path)
            
            # 将CSV数据转换为任务列表
            self.tasks_from_csv = []
            for _, row in df.iterrows():
                task = {
                    'id': len(self.tasks_from_csv) + 1,
                    'arrival_time': row['arrival_ms'],  # 使用毫秒为单位
                    'size': row['data_size_mb'],  # 使用MB为单位
                    'compute_demand': row['cpu_cycles_mcycles'],  # 计算需求
                    'assigned_worker': row.get('assigned_worker', None),
                    'proc_time': row.get('proc_time', None),
                    'trans_time': row.get('trans_time', None),
                    'wait_time': row.get('wait_time', None),
                    'completion_time': row.get('completion_time', None)
                }
                # 计算传输大小 (假设为任务大小的80%)
                task['transmission_size'] = task['size'] * self.transmission_ratio
                
                self.tasks_from_csv.append(task)
            
            print(f"成功从CSV文件加载了 {len(self.tasks_from_csv)} 个任务")
        except Exception as e:
            print(f"从CSV文件加载任务数据时出错: {e}")
            self.tasks_from_csv = []

    def generate_task(self, current_time):
        """
        根据当前时间生成任务（如果从CSV文件加载了任务，则使用CSV数据；否则遵循泊松分布）

        参数:
            current_time (float): 当前仿真时间 (毫秒)

        返回:
            dict or None: 如果有新任务生成则返回任务信息，否则返回None
        """
        # 如果有从CSV文件加载的任务，则使用这些任务
        if self.tasks_from_csv:
            if self.current_task_index < len(self.tasks_from_csv):
                task = self.tasks_from_csv[self.current_task_index].copy()
                task['id'] = self.task_counter + 1
                self.task_counter += 1
                self.current_task_index += 1
                return task
            else:
                # 所有任务已经用完
                return None
        
        # 检查是否应该生成新任务
        if current_time < self.next_arrival_time:
            return None

        # 生成新任务
        self.task_counter += 1
        task = {
            'id': self.task_counter,
            'size': random.randint(self.min_data_size, self.max_data_size),  # 任务大小 (KB)
            'compute_demand': random.randint(self.min_compute_demand, self.max_compute_demand),  # 计算需求 (MI)
            'arrival_time': current_time
        }
        # 计算传输大小 (假设为任务大小的80%)
        task['transmission_size'] = task['size'] * self.transmission_ratio

        # 更新下一个任务到达时间 (基于泊松过程)
        inter_arrival_time = np.random.exponential(1.0 / self.arrival_rate)
        self.next_arrival_time = current_time + inter_arrival_time

        return task

    def generate_fixed_task(self, current_time, data_size=0.4, compute_demand=400):
        """
        生成固定大小的任务（用于性能比较实验）

        参数:
            current_time (float): 当前仿真时间 (毫秒)
            data_size (float): 固定任务大小 (MB)
            compute_demand (int): 固定计算需求 (MI)

        返回:
            dict or None: 如果有新任务生成则返回任务信息，否则返回None
        """
        # 检查是否应该生成新任务
        if current_time < self.next_arrival_time:
            return None

        # 生成新任务
        self.task_counter += 1
        task = {
            'id': self.task_counter,
            'size': data_size,
            'compute_demand': compute_demand,
            'arrival_time': current_time
        }
        # 计算传输大小 (假设为任务大小的80%)
        task['transmission_size'] = task['size'] * self.transmission_ratio

        # 更新下一个任务到达时间 (基于泊松过程)
        inter_arrival_time = np.random.exponential(1.0 / self.arrival_rate)
        self.next_arrival_time = current_time + inter_arrival_time

        return task
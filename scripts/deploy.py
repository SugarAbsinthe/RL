#负责将训练好的强化学习模型部署到实际边缘计算环境中进行实时决策

# graph
# TD
# A[新任务到达] --> B(获取系统状态)
# B --> C{RL模型推理}
# C --> D[选择目标服务器]
# D --> E[执行卸载]
# E --> F[记录决策]

# sequenceDiagram
# 任务生成器-> > 部署引擎: 新任务通知
# 部署引擎-> > 监控系统: 获取系统状态
# 部署引擎-> > RL模型: 状态输入
# RL模型 --> > 部署引擎: 服务器ID
# 部署引擎-> > 网络API: 卸载指令
# 网络API --> > 部署引擎: 执行结果
# 部署引擎-> > 日志系统: 记录决策

import os
import time
import argparse
import yaml
import numpy as np
import tensorflow as tf
from datetime import datetime

# 项目模块
from environments.edge_simulator import EdgeComputingEnv
from models.agent import MultiObjectiveAgent
from utils.logger import DeploymentLogger
from utils.config_loader import load_configs
from utils.metrics import calculate_qoe


class EdgeDeployer:
    """边缘计算卸载决策引擎"""

    def __init__(self, config, model_version='final'):
        """
        初始化部署环境

        参数:
            config: 配置字典
            model_version: 模型版本 (默认'final')
        """
        # 初始化环境
        self.env = EdgeComputingEnv(
            num_servers=config['env']['num_servers'],
            num_devices=config['env']['num_devices'],
            computing_capacity=config['env']['computing_capacity'],
            network_bandwidth=config['env']['network_bandwidth'],
            max_tasks=config['env']['max_tasks'],
            task_generator_config=config['env']['task_generator']
        )

        # 初始化智能体
        self.agent = MultiObjectiveAgent(
            state_dim=config['model']['state_dim'],
            action_dim=config['model']['action_dim'],
            num_objectives=config['model']['num_objectives'],
            actor_lr=config['train']['actor_lr'],
            critic_lr=config['train']['critic_lr'],
            gamma=config['train']['gamma'],
            tau=config['train']['tau'],
            beta_params=config['model']['beta_params']
        )

        # 加载训练好的模型
        model_dir = os.path.join(config['data']['results'], 'models')
        self.agent.load_models(model_dir, version=model_version)
        print(f"✅ 已加载模型: {model_version}")

        # 初始化日志
        self.logger = DeploymentLogger(
            log_dir=os.path.join(config['data']['results'], 'deployment_logs')
        )

        # 配置参数
        self.qoe_alpha = config['train']['qoe_alpha']
        self.qoe_beta = config['train']['qoe_beta']

        # 运行时统计
        self.decision_count = 0
        self.avg_decision_time = 0
        self.task_stats = []

        print("🚀 边缘计算卸载引擎初始化完成")

    def get_real_time_state(self):
        """从边缘环境获取实时状态（模拟实际部署）"""
        # 在实际部署中，这里会接入真实的监控系统
        # 返回格式: [计算容量, 可用资源, 网络带宽, 缓冲区, 平均时延, 任务大小, 传输大小]
        return self.env.get_system_state()

    def make_decision(self, state):
        """使用RL模型进行卸载决策"""
        start_time = time.perf_counter()

        # 模型推理（禁用探索）
        action = self.agent.select_action(state, exploration=False)

        # 计算决策延迟
        decision_time = (time.perf_counter() - start_time) * 1000  # 毫秒

        # 更新统计
        self.decision_count += 1
        self.avg_decision_time += (decision_time - self.avg_decision_time) / self.decision_count

        return action, decision_time

    def execute_decision(self, task_id, server_id):
        """执行卸载决策（模拟实际执行）"""
        # 在实际部署中，这里会调用实际的网络API
        result = self.env.execute_offloading(task_id, server_id)

        # 记录任务结果
        self.task_stats.append({
            'task_id': task_id,
            'server_id': server_id,
            'completion_time': result['completion_time'],
            'qoe': calculate_qoe([result['completion_time']], self.qoe_alpha, self.qoe_beta)
        })

        return result

    def generate_report(self, duration):
        """生成部署性能报告"""
        completion_times = [t['completion_time'] for t in self.task_stats]
        qoe_values = [t['qoe'] for t in self.task_stats]

        report = {
            'deployment_time': duration,
            'total_tasks': len(self.task_stats),
            'avg_decision_time': self.avg_decision_time,
            'avg_completion_time': np.mean(completion_times),
            'avg_qoe': np.mean(qoe_values),
            'min_qoe': np.min(qoe_values),
            'max_qoe': np.max(qoe_values)
        }

        print("\n" + "=" * 50)
        print("📊 部署性能报告")
        print("=" * 50)
        print(f"运行时长: {report['deployment_time']:.2f}秒")
        print(f"处理任务: {report['total_tasks']}个")
        print(f"平均决策时间: {report['avg_decision_time']:.4f}毫秒")
        print(f"平均任务完成时间: {report['avg_completion_time']:.2f}毫秒")
        print(f"平均QoE: {report['avg_qoe']:.4f}")
        print(f"QoE范围: {report['min_qoe']:.4f} - {report['max_qoe']:.4f}")
        print("=" * 50)

        return report

    def run(self, duration=300):
        """
        运行部署引擎

        参数:
            duration: 运行时长（秒）
        """
        print(f"\n▶️ 启动边缘计算卸载服务，计划运行 {duration} 秒...")
        start_time = time.time()
        last_task_time = time.time()

        try:
            while time.time() - start_time < duration:
                # 检查新任务（模拟任务到达）
                if self.env.has_new_task():
                    task_id = self.env.get_next_task()

                    # 获取实时状态
                    state = self.get_real_time_state()

                    # 使用RL模型决策
                    server_id, decision_time = self.make_decision(state)

                    # 执行卸载决策
                    result = self.execute_decision(task_id, server_id)

                    # 记录决策日志
                    self.logger.log_decision({
                        'timestamp': datetime.now(),
                        'task_id': task_id,
                        'server_id': server_id,
                        'state': state,
                        'decision_time': decision_time,
                        'completion_time': result['completion_time'],
                        'qoe': result['qoe']
                    })

                    print(f"📦 任务 {task_id} → 服务器 {server_id} "
                          f"| 决策时间: {decision_time:.2f}ms "
                          f"| 完成时间: {result['completion_time']:.2f}ms "
                          f"| QoE: {result['qoe']:.4f}")

                # 控制循环频率
                time.sleep(0.01)

        except KeyboardInterrupt:
            print("\n🛑 用户中断部署")

        # 生成性能报告
        total_time = time.time() - start_time
        report = self.generate_report(total_time)
        self.logger.save_report(report)

        print("✅ 部署完成！日志保存至", self.logger.log_dir)


def main():
    # 解析命令行参数
    parser = argparse.ArgumentParser(description='边缘计算卸载模型部署')
    parser.add_argument('--model_version', type=str, default='final',
                        help='模型版本 (final 或指定训练轮数)')
    parser.add_argument('--duration', type=int, default=300,
                        help='部署运行时长(秒)')
    args = parser.parse_args()

    # 加载配置
    config = load_configs(
        env_config='/d:/Paper/configs/env.yaml',
        model_config='/d:/Paper/configs/model.yaml',
        train_config='/d:/Paper/configs/training.yaml'
    )

    # 初始化部署引擎
    deployer = EdgeDeployer(config, model_version=args.model_version)

    # 运行部署
    deployer.run(duration=args.duration)


if __name__ == "__main__":
    # 设置TensorFlow GPU选项
    gpus = tf.config.experimental.list_physical_devices('GPU')
    if gpus:
        try:
            for gpu in gpus:
                tf.config.experimental.set_memory_growth(gpu, True)
        except RuntimeError as e:
            print(e)

    main()
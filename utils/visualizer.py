# utils/visualizer.py
"""
实验结果可视化工具
- 实现论文中的所有对比图表
- 训练过程监控图表
- 评估结果可视化
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.ticker import MaxNLocator
from utils.metrics import calculate_qoe


class Visualizer:
    """实验结果可视化工具类"""

    def __init__(self, figure_dir, style='default'):
        """
        初始化可视化工具

        参数:
            figure_dir: 图表保存目录
            style: matplotlib样式
        """
        self.figure_dir = figure_dir
        os.makedirs(figure_dir, exist_ok=True)
        # 使用默认样式，避免找不到特定样式文件的问题
        try:
            plt.style.use(style)
        except (OSError, FileNotFoundError):
            print(f"Warning: Style '{style}' not found, using default style.")
            plt.style.use('default')
        sns.set_palette("colorblind")

    def plot_training_progress(self, rewards, completion_times, qoe_values, save_name='training_progress.png'):
        """
        绘制训练进度图（奖励、完成时间、QoE）

        参数:
            rewards: 每回合奖励列表
            completion_times: 每回合平均完成时间列表
            qoe_values: 每回合QoE值列表
            save_name: 保存文件名
        """
        fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(12, 15), sharex=True)

        # 奖励曲线
        eps = np.arange(1, len(rewards) + 1)
        moving_avg = pd.Series(rewards).rolling(window=10, min_periods=1).mean()

        ax1.plot(eps, rewards, alpha=0.3, label='Episode Reward')
        ax1.plot(eps, moving_avg, 'r-', linewidth=2, label='10-Episode Avg')
        ax1.axhline(y=np.mean(rewards), color='g', linestyle='--', label='Mean Reward')
        ax1.set_ylabel('Reward')
        ax1.set_title('Training Progress')
        ax1.legend(loc='lower right')
        ax1.grid(True)

        # 完成时间曲线
        ax2.plot(eps, completion_times, 'b-', alpha=0.7)
        ax2.set_ylabel('Completion Time (s)')
        ax2.set_title('Average Task Completion Time')
        ax2.grid(True)

        # QoE曲线
        qoe_avg = pd.Series(qoe_values).rolling(window=10, min_periods=1).mean()
        ax3.plot(eps, qoe_values, 'g-', alpha=0.3, label='Episode QoE')
        ax3.plot(eps, qoe_avg, 'purple', linewidth=2, label='10-Episode Avg QoE')
        ax3.set_xlabel('Episodes')
        ax3.set_ylabel('QoE')
        ax3.set_title('Quality of Experience (QoE)')
        ax3.legend(loc='lower right')
        ax3.grid(True)

        plt.tight_layout()
        self._save_figure(fig, save_name)
        plt.close(fig)

    def plot_algorithm_comparison(self, results, save_name='algorithm_comparison.png'):
        """
        绘制算法对比图（论文图5和图6）

        参数:
            results: 字典，包含不同算法的训练结果
                {
                    'Proposed': {'rewards': [ep1, ep2, ...], 'qoe': [...]},
                    'EdgeQoE': {'rewards': [ep1, ep2, ...], 'qoe': [...]},
                    'D3PG': {'rewards': [ep1, ep2, ...], 'qoe': [...]}
                }
            save_name: 保存文件名
        """
        fig = plt.figure(figsize=(16, 12))

        # 图5：奖励曲线对比
        ax1 = plt.subplot2grid((2, 2), (0, 0), colspan=2)
        for algo, data in results.items():
            eps = np.arange(1, len(data['rewards']) + 1)
            moving_avg = pd.Series(data['rewards']).rolling(window=10, min_periods=1).mean()

            ax1.plot(eps, moving_avg, label=algo, linewidth=2.5)

        ax1.set_title('Algorithm Comparison (Reward Convergence)', fontsize=16)
        ax1.set_xlabel('Episodes', fontsize=12)
        ax1.set_ylabel('Average Reward (10-episode)', fontsize=12)
        ax1.legend(fontsize=12)
        ax1.grid(True)

        # 图6(a)：收敛速度对比
        ax2 = plt.subplot2grid((2, 2), (1, 0))
        convergence_data = []

        for algo, data in results.items():
            rewards = data['rewards']
            # 找到达到最大奖励90%所需回合数
            max_reward = np.max(rewards)
            threshold = 0.9 * max_reward

            # 找到首次超过阈值的回合
            convergence_ep = next((i for i, r in enumerate(rewards) if r >= threshold), len(rewards))
            convergence_data.append((algo, convergence_ep))

        algorithms, conv_eps = zip(*convergence_data)
        ax2.bar(algorithms, conv_eps, color=['blue', 'orange', 'green'])
        ax2.set_title('Convergence Speed', fontsize=14)
        ax2.set_ylabel('Episodes to 90% Max Reward', fontsize=10)
        ax2.grid(True)

        # 图6(b)：最终奖励对比
        ax3 = plt.subplot2grid((2, 2), (1, 1))
        final_rewards = [np.mean(data['rewards'][-10:]) for data in results.values()]
        algorithms = list(results.keys())

        ax3.bar(algorithms, final_rewards, color=['blue', 'orange', 'green'])
        ax3.set_title('Final Performance', fontsize=14)
        ax3.set_ylabel('Average Final Reward (last 10 eps)', fontsize=10)
        ax3.grid(True)

        plt.tight_layout()
        self._save_figure(fig, save_name)
        plt.close(fig)

    def plot_qoe_comparison(self, results, save_name='qoe_comparison.png'):
        """
        绘制QoE对比图（论文核心指标）

        参数:
            results: 字典，包含不同算法的评估结果
                {
                    'Proposed': {'qoe_values': [ep1, ep2, ...], ...},
                    'EdgeQoE': {'qoe_values': [ep1, ep2, ...], ...},
                    'D3PG': {'qoe_values': [ep1, ep2, ...], ...}
                }
            save_name: 保存文件名
        """
        fig, ax = plt.subplots(figsize=(10, 7))

        qoe_data = []
        for algo, data in results.items():
            qoe_data.extend([(algo, qoe) for qoe in data['qoe_values']])

        df = pd.DataFrame(qoe_data, columns=['Algorithm', 'QoE'])

        # 使用箱线图和小提琴图组合
        sns.boxplot(x='Algorithm', y='QoE', data=df, width=0.4, ax=ax)
        sns.violinplot(x='Algorithm', y='QoE', data=df, inner=None, width=0.6, ax=ax, alpha=0.3)

        # 添加平均值标记
        for i, algo in enumerate(results.keys()):
            mean_qoe = np.mean(results[algo]['qoe_values'])
            ax.scatter(i, mean_qoe, marker='o', color='red', s=100, zorder=10, label='Mean' if i == 0 else "")

        # 添加性能提升百分比
        proposed_mean = np.mean(results['Proposed']['qoe_values'])
        for i, algo in enumerate(results.keys()):
            if algo != 'Proposed':
                algo_mean = np.mean(results[algo]['qoe_values'])
                improvement = (proposed_mean - algo_mean) / algo_mean * 100

                # 在柱子上方添加文本
                ax.text(i, np.max(results[algo]['qoe_values']) + 0.05,
                        f'+{improvement:.1f}%',
                        ha='center', fontsize=10, color='darkred')

        ax.set_title('QoE Comparison Across Algorithms', fontsize=16)
        ax.set_ylabel('Quality of Experience (QoE)', fontsize=12)
        ax.grid(True, axis='y')

        # 仅添加一次平均值图例
        handles, labels = ax.get_legend_handles_labels()
        if handles:
            ax.legend(handles[:1], labels[:1], loc='lower right')

        plt.tight_layout()
        self._save_figure(fig, save_name)
        plt.close(fig)

    def plot_completion_time_comparison(self, results, save_name='completion_time_comparison.png'):
        """
        绘制完成时间对比图

        参数:
            results: 字典，包含不同算法的评估结果
            save_name: 保存文件名
        """
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7))

        # 平均完成时间对比
        avg_times = [
            np.mean(results['Proposed']['completion_times']),
            np.mean(results['EdgeQoE']['completion_times']),
            np.mean(results['D3PG']['completion_times'])
        ]

        algorithms = ['Proposed', 'EdgeQoE', 'D3PG']

        bars = ax1.bar(algorithms, avg_times, color=['blue', 'orange', 'green'])
        ax1.set_title('Average Task Completion Time', fontsize=14)
        ax1.set_ylabel('Time (milliseconds)', fontsize=12)
        ax1.grid(True, axis='y')

        # 添加数值标签
        for bar in bars:
            height = bar.get_height()
            ax1.annotate(f'{height*1000:.2f}ms',
                         xy=(bar.get_x() + bar.get_width() / 2, height),
                         xytext=(0, 3),
                         textcoords="offset points",
                         ha='center', va='bottom')

        # 时间分布小提琴图
        time_data = []
        for algo in algorithms:
            time_data.extend([(algo, time) for time in results[algo]['completion_times']])

        df = pd.DataFrame(time_data, columns=['Algorithm', 'Completion Time'])
        sns.violinplot(x='Algorithm', y='Completion Time', data=df, ax=ax2, inner='quartile')
        ax2.set_title('Completion Time Distribution', fontsize=14)
        ax2.set_ylabel('Time (milliseconds)', fontsize=12)
        ax2.grid(True, axis='y')

        plt.tight_layout()
        self._save_figure(fig, save_name)
        plt.close(fig)

    def plot_decision_time_analysis(self, decision_times, save_name='decision_time_analysis.png'):
        """
        绘制决策时间分析图（部署阶段）

        参数:
            decision_times: 决策时间列表（毫秒）
            save_name: 保存文件名
        """
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

        # 决策时间分布直方图
        ax1.hist(decision_times, bins=30, alpha=0.7, color='steelblue')
        ax1.axvline(x=np.mean(decision_times), color='r', linestyle='dashed', linewidth=2,
                    label=f'Mean: {np.mean(decision_times):.4f}ms')
        ax1.set_title('Decision Time Distribution', fontsize=14)
        ax1.set_xlabel('Decision Time (ms)', fontsize=12)
        ax1.set_ylabel('Frequency', fontsize=12)
        ax1.legend()
        ax1.grid(True)

        # 随时间变化的决策时间
        ax2.plot(range(len(decision_times)), decision_times, 'b-', alpha=0.7)
        ax2.set_title('Decision Time Over Time', fontsize=14)
        ax2.set_xlabel('Decision Count', fontsize=12)
        ax2.set_ylabel('Decision Time (ms)', fontsize=12)
        ax2.grid(True)

        plt.tight_layout()
        self._save_figure(fig, save_name)
        plt.close(fig)

    def plot_multi_episode_performance(self, results, metric='qoe_values', save_name='multi_episode_performance.png'):
        """
        绘制多回合性能对比图

        参数:
            results: 算法性能字典或单个算法的结果字典
            metric: 要绘制的指标 ('qoe_values', 'rewards', 'completion_times')
            save_name: 保存文件名
        """
        fig, ax = plt.subplots(figsize=(12, 8))

        # 检查results是单个算法的结果还是多个算法的结果
        if metric in results:
            # 单个算法的结果
            eps = range(1, len(results[metric]) + 1)
            moving_avg = pd.Series(results[metric]).rolling(window=5, min_periods=1).mean()
            ax.plot(eps, moving_avg, label='Performance', linewidth=2)
        else:
            # 多个算法的结果
            for algo, data in results.items():
                eps = range(1, len(data[metric]) + 1)
                moving_avg = pd.Series(data[metric]).rolling(window=5, min_periods=1).mean()
                ax.plot(eps, moving_avg, label=algo, linewidth=2)

        metric_labels = {
            'qoe_values': 'Quality of Experience (QoE)',
            'rewards': 'Reward',
            'completion_times': 'Completion Time (ms)'
        }

        ax.set_title(f'Episode-wise {metric_labels.get(metric, metric)} Comparison', fontsize=16)
        ax.set_xlabel('Episode', fontsize=12)
        ax.set_ylabel(metric_labels.get(metric, metric), fontsize=12)
        ax.legend(fontsize=12)
        ax.grid(True)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))

        plt.tight_layout()
        self._save_figure(fig, save_name)
        plt.close(fig)

    def plot_task_processing(self, completion_times, qoe_values, save_name='task_processing_analysis.png'):
        """
        绘制任务处理分析图

        参数:
            completion_times: 任务完成时间列表
            qoe_values: 任务QoE值列表
            save_name: 保存文件名
        """
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

        # 完成时间与QoE关系
        ax1.scatter(completion_times, qoe_values, alpha=0.6, c='purple')
        ax1.set_title('Completion Time vs QoE', fontsize=14)
        ax1.set_xlabel('Completion Time (ms)', fontsize=12)
        ax1.set_ylabel('QoE', fontsize=12)
        ax1.grid(True)

        # 添加趋势线
        z = np.polyfit(completion_times, qoe_values, 1)
        p = np.poly1d(z)
        ax1.plot(completion_times, p(completion_times), "r--")

        # 完成时间分布
        ax2.hist(completion_times, bins=30, alpha=0.7, color='teal')
        ax2.axvline(x=np.mean(completion_times), color='r', linestyle='dashed', linewidth=2,
                    label=f'Mean: {np.mean(completion_times)*1000:.2f}ms')
        ax2.set_title('Task Completion Time Distribution', fontsize=14)
        ax2.set_xlabel('Completion Time (ms)', fontsize=12)
        ax2.set_ylabel('Frequency', fontsize=12)
        ax2.legend()
        ax2.grid(True)

        plt.tight_layout()
        self._save_figure(fig, save_name)
        plt.close(fig)

    def _save_figure(self, fig, filename):
        """保存图表到文件"""
        path = os.path.join(self.figure_dir, filename)
        fig.savefig(path, dpi=300, bbox_inches='tight')
        print(f"Saved figure: {path}")
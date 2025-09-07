import os
import sys
import yaml
import time
import matplotlib.pyplot as plt
import numpy as np
import argparse
from datetime import datetime

# 添加项目路径到系统路径
sys.path.append('d:/Paper')

from scripts.train import main as train_main
from models.agent import RLAgent
from utils.config_loader import ConfigLoader

def load_config_from_yaml(config_path):
    """从YAML文件加载配置"""
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    return config

def run_training_with_config(config_path, output_dir, experiment_name):
    """使用指定配置运行训练"""
    print(f"\n{'='*50}")
    print(f"开始运行训练: {experiment_name}")
    print(f"配置文件: {config_path}")
    print(f"输出目录: {output_dir}")
    print(f"{'='*50}")
    
    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)
    
    # 记录开始时间
    start_time = time.time()
    
    # 保存配置文件副本
    config_copy_path = os.path.join(output_dir, f"config_{experiment_name}.yaml")
    with open(config_copy_path, 'w', encoding='utf-8') as f:
        with open(config_path, 'r', encoding='utf-8') as original:
            f.write(original.read())
    
    # 修改环境变量以指定配置文件目录
    config_dir = os.path.dirname(config_path)
    original_config_dir = os.environ.get('config_dir', '')
    os.environ['config_dir'] = config_dir
    
    # 获取配置文件名，不带扩展名
    config_filename = os.path.splitext(os.path.basename(config_path))[0]
    
    # 修改结果保存路径
    original_results_dir = os.environ.get('results_dir', '')
    os.environ['results_dir'] = output_dir
    
    try:
        # 运行训练
        train_main()
        
        # 记录结束时间
        end_time = time.time()
        training_time = end_time - start_time
        
        print(f"\n训练完成: {experiment_name}")
        print(f"训练时间: {training_time:.2f} 秒")
        
        # 保存训练时间记录
        with open(os.path.join(output_dir, f"training_time_{experiment_name}.txt"), 'w', encoding='utf-8') as f:
            f.write(f"训练时间: {training_time:.2f} 秒\n")
            f.write(f"开始时间: {datetime.fromtimestamp(start_time)}\n")
            f.write(f"结束时间: {datetime.fromtimestamp(end_time)}\n")
        
        return True, training_time
    
    except Exception as e:
        print(f"训练失败: {experiment_name}")
        print(f"错误信息: {str(e)}")
        
        # 记录错误信息
        with open(os.path.join(output_dir, f"error_{experiment_name}.txt"), 'w', encoding='utf-8') as f:
            f.write(f"错误信息: {str(e)}\n")
        
        return False, 0
    
    finally:
        # 恢复原始环境变量
        if original_config_dir:
            os.environ['config_dir'] = original_config_dir
        elif 'config_dir' in os.environ:
            del os.environ['config_dir']
            
        if original_results_dir:
            os.environ['results_dir'] = original_results_dir
        elif 'results_dir' in os.environ:
            del os.environ['results_dir']

def compare_results(original_dir, optimized_dir, output_dir):
    """比较原始配置和优化配置的训练结果"""
    print(f"\n{'='*50}")
    print(f"比较训练结果")
    print(f"原始配置结果: {original_dir}")
    print(f"优化配置结果: {optimized_dir}")
    print(f"{'='*50}")
    
    # 创建比较结果目录
    os.makedirs(output_dir, exist_ok=True)
    
    # 比较训练时间
    original_time_file = os.path.join(original_dir, "training_time_original.txt")
    optimized_time_file = os.path.join(optimized_dir, "training_time_optimized.txt")
    
    original_time = None
    optimized_time = None
    
    if os.path.exists(original_time_file):
        with open(original_time_file, 'r', encoding='utf-8') as f:
            for line in f:
                if "训练时间:" in line:
                    original_time = float(line.split(":")[1].strip().split(" ")[0])
                    break
    
    if os.path.exists(optimized_time_file):
        with open(optimized_time_file, 'r', encoding='utf-8') as f:
            for line in f:
                if "训练时间:" in line:
                    optimized_time = float(line.split(":")[1].strip().split(" ")[0])
                    break
    
    # 比较性能指标
    original_log = os.path.join(original_dir, "logs", "edge_computing_rl_log.txt")
    optimized_log = os.path.join(optimized_dir, "logs", "edge_computing_rl_log.txt")
    
    original_metrics = extract_metrics_from_log(original_log)
    optimized_metrics = extract_metrics_from_log(optimized_log)
    
    # 生成比较报告
    report_path = os.path.join(output_dir, "comparison_report.txt")
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("训练结果比较报告\n")
        f.write(f"生成时间: {datetime.now()}\n")
        f.write("="*50 + "\n\n")
        
        f.write("1. 训练时间比较\n")
        f.write("-"*30 + "\n")
        if original_time is not None:
            f.write(f"原始配置训练时间: {original_time:.2f} 秒\n")
        if optimized_time is not None:
            f.write(f"优化配置训练时间: {optimized_time:.2f} 秒\n")
        if original_time is not None and optimized_time is not None:
            improvement = (original_time - optimized_time) / original_time * 100
            f.write(f"时间改进: {improvement:.2f}%\n")
        f.write("\n")
        
        f.write("2. 性能指标比较\n")
        f.write("-"*30 + "\n")
        
        if original_metrics:
            f.write("原始配置指标:\n")
            f.write(f"  最终Actor损失: {original_metrics.get('final_actor_loss', 'N/A')}\n")
            f.write(f"  最终Critic损失: {original_metrics.get('final_critic_loss', 'N/A')}\n")
            f.write(f"  最终TD误差: {original_metrics.get('final_td_error', 'N/A')}\n")
            f.write(f"  平均更新时间: {original_metrics.get('avg_update_time', 'N/A')}\n")
            f.write("\n")
        
        if optimized_metrics:
            f.write("优化配置指标:\n")
            f.write(f"  最终Actor损失: {optimized_metrics.get('final_actor_loss', 'N/A')}\n")
            f.write(f"  最终Critic损失: {optimized_metrics.get('final_critic_loss', 'N/A')}\n")
            f.write(f"  最终TD误差: {optimized_metrics.get('final_td_error', 'N/A')}\n")
            f.write(f"  平均更新时间: {optimized_metrics.get('avg_update_time', 'N/A')}\n")
            f.write("\n")
        
        # 计算改进百分比
        if original_metrics and optimized_metrics:
            f.write("3. 性能改进分析\n")
            f.write("-"*30 + "\n")
            
            for metric in ['final_actor_loss', 'final_critic_loss', 'final_td_error', 'avg_update_time']:
                if metric in original_metrics and metric in optimized_metrics:
                    original_val = original_metrics[metric]
                    optimized_val = optimized_metrics[metric]
                    if original_val != 0:
                        improvement = (original_val - optimized_val) / abs(original_val) * 100
                        f.write(f"{metric}: {improvement:.2f}% 改进\n")
    
    print(f"比较报告已保存到: {report_path}")
    
    # 生成可视化图表
    generate_comparison_plots(original_log, optimized_log, output_dir)

def extract_metrics_from_log(log_path):
    """从日志文件中提取性能指标"""
    if not os.path.exists(log_path):
        return None
    
    metrics = {
        'final_actor_loss': None,
        'final_critic_loss': None,
        'final_td_error': None,
        'avg_update_time': None
    }
    
    actor_losses = []
    critic_losses = []
    td_errors = []
    update_times = []
    
    with open(log_path, 'r', encoding='utf-8') as f:
        for line in f:
            if "Tag: actor_loss" in line:
                value = float(line.split("Value: ")[1])
                actor_losses.append(value)
            elif "Tag: critic_loss" in line:
                value = float(line.split("Value: ")[1])
                critic_losses.append(value)
            elif "Tag: td_error" in line:
                value = float(line.split("Value: ")[1])
                td_errors.append(value)
            elif "Tag: update_time" in line:
                value = float(line.split("Value: ")[1])
                update_times.append(value)
    
    if actor_losses:
        metrics['final_actor_loss'] = actor_losses[-1]
    if critic_losses:
        metrics['final_critic_loss'] = critic_losses[-1]
    if td_errors:
        metrics['final_td_error'] = td_errors[-1]
    if update_times:
        metrics['avg_update_time'] = sum(update_times) / len(update_times)
    
    return metrics

def generate_comparison_plots(original_log, optimized_log, output_dir):
    """生成比较可视化图表"""
    # 提取数据
    original_data = extract_plot_data_from_log(original_log)
    optimized_data = extract_plot_data_from_log(optimized_log)
    
    if not original_data or not optimized_data:
        print("无法生成比较图表：数据不足")
        return
    
    # 创建图表
    plt.figure(figsize=(15, 10))
    
    # Actor损失比较
    plt.subplot(2, 2, 1)
    if 'actor_loss' in original_data and 'actor_loss' in optimized_data:
        plt.plot(original_data['actor_loss']['steps'], original_data['actor_loss']['values'], 'b-', label='原始配置')
        plt.plot(optimized_data['actor_loss']['steps'], optimized_data['actor_loss']['values'], 'r-', label='优化配置')
        plt.xlabel('训练步数')
        plt.ylabel('Actor损失')
        plt.title('Actor损失比较')
        plt.legend()
        plt.grid(True)
    
    # Critic损失比较
    plt.subplot(2, 2, 2)
    if 'critic_loss' in original_data and 'critic_loss' in optimized_data:
        plt.plot(original_data['critic_loss']['steps'], original_data['critic_loss']['values'], 'b-', label='原始配置')
        plt.plot(optimized_data['critic_loss']['steps'], optimized_data['critic_loss']['values'], 'r-', label='优化配置')
        plt.xlabel('训练步数')
        plt.ylabel('Critic损失')
        plt.title('Critic损失比较')
        plt.legend()
        plt.grid(True)
    
    # TD误差比较
    plt.subplot(2, 2, 3)
    if 'td_error' in original_data and 'td_error' in optimized_data:
        plt.plot(original_data['td_error']['steps'], original_data['td_error']['values'], 'b-', label='原始配置')
        plt.plot(optimized_data['td_error']['steps'], optimized_data['td_error']['values'], 'r-', label='优化配置')
        plt.xlabel('训练步数')
        plt.ylabel('TD误差')
        plt.title('TD误差比较')
        plt.legend()
        plt.grid(True)
    
    # 更新时间比较
    plt.subplot(2, 2, 4)
    if 'update_time' in original_data and 'update_time' in optimized_data:
        plt.plot(original_data['update_time']['steps'], original_data['update_time']['values'], 'b-', label='原始配置')
        plt.plot(optimized_data['update_time']['steps'], optimized_data['update_time']['values'], 'r-', label='优化配置')
        plt.xlabel('训练步数')
        plt.ylabel('更新时间(秒)')
        plt.title('更新时间比较')
        plt.legend()
        plt.grid(True)
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "comparison_plots.png"), dpi=300)
    plt.close()
    
    print(f"比较图表已保存到: {os.path.join(output_dir, 'comparison_plots.png')}")

def extract_plot_data_from_log(log_path):
    """从日志文件中提取绘图数据"""
    if not os.path.exists(log_path):
        return None
    
    data = {
        'actor_loss': {'steps': [], 'values': []},
        'critic_loss': {'steps': [], 'values': []},
        'td_error': {'steps': [], 'values': []},
        'update_time': {'steps': [], 'values': []}
    }
    
    with open(log_path, 'r', encoding='utf-8') as f:
        for line in f:
            if "Tag: actor_loss" in line:
                step = int(line.split("Step: ")[1].split(",")[0])
                value = float(line.split("Value: ")[1])
                data['actor_loss']['steps'].append(step)
                data['actor_loss']['values'].append(value)
            elif "Tag: critic_loss" in line:
                step = int(line.split("Step: ")[1].split(",")[0])
                value = float(line.split("Value: ")[1])
                data['critic_loss']['steps'].append(step)
                data['critic_loss']['values'].append(value)
            elif "Tag: td_error" in line:
                step = int(line.split("Step: ")[1].split(",")[0])
                value = float(line.split("Value: ")[1])
                data['td_error']['steps'].append(step)
                data['td_error']['values'].append(value)
            elif "Tag: update_time" in line:
                step = int(line.split("Step: ")[1].split(",")[0])
                value = float(line.split("Value: ")[1])
                data['update_time']['steps'].append(step)
                data['update_time']['values'].append(value)
    
    return data

def main():
    """主函数：运行优化实验"""
    # 解析命令行参数
    parser = argparse.ArgumentParser(description='边缘计算强化学习训练优化实验')
    parser.add_argument('--mode', type=str, default='optimized', choices=['original', 'optimized', 'both'],
                        help='运行模式: original(原始配置), optimized(优化配置), both(两者都运行)')
    parser.add_argument('--compare', action='store_true', help='是否比较结果')
    args = parser.parse_args()
    
    print("边缘计算强化学习训练优化实验")
    print("="*50)
    
    # 定义路径
    original_config = "d:/Paper/configs/training.yaml"
    optimized_config = "d:/Paper/configs/training_optimized.yaml"
    
    original_results_dir = "d:/Paper/results_original"
    optimized_results_dir = "d:/Paper/results_optimized"
    comparison_dir = "d:/Paper/comparison_results"
    
    # 根据模式运行训练
    if args.mode == 'original' or args.mode == 'both':
        print("\n运行原始配置训练...")
        success, _ = run_training_with_config(
            original_config, 
            original_results_dir, 
            "original"
        )
        
        if not success:
            print("原始配置训练失败")
            if args.mode == 'both':
                print("无法继续运行优化配置训练")
            return
    
    if args.mode == 'optimized' or args.mode == 'both':
        print("\n运行优化配置训练...")
        success, _ = run_training_with_config(
            optimized_config, 
            optimized_results_dir, 
            "optimized"
        )
        
        if not success:
            print("优化配置训练失败")
            return
    
    # 比较结果
    if args.compare and os.path.exists(original_results_dir) and os.path.exists(optimized_results_dir):
        print("\n比较训练结果...")
        compare_results(original_results_dir, optimized_results_dir, comparison_dir)
        print("\n优化实验完成！")
        print(f"比较结果保存在: {comparison_dir}")
    elif args.compare:
        print("\n无法比较结果：缺少训练结果")
    else:
        print("\n训练完成！")

if __name__ == "__main__":
    main()
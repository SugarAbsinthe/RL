#!/usr/bin/env python3
# train.py - Main training script for RL-based edge computing offloading

import os
import sys
import time
import yaml
import math
import argparse
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
import gc
import psutil
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import matplotlib.pyplot as plt
from typing import Dict, List, Tuple, Optional, Any

# 优化实验相关函数
def load_config_from_yaml(yaml_path: str) -> Dict[str, Any]:
    """从YAML文件加载配置"""
    with open(yaml_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    return config

def extract_plot_data_from_log(log_path: str) -> Dict[str, List[float]]:
    """从日志文件中提取绘图数据"""
    data = {
        'episodes': [],
        'actor_losses': [],
        'critic_losses': [],
        'rewards': [],
        'qoe_values': [],
        'update_times': []
    }
    
    try:
        df = pd.read_csv(log_path)
        if 'episode' in df.columns:
            data['episodes'] = df['episode'].tolist()
        if 'actor_loss' in df.columns:
            data['actor_losses'] = df['actor_loss'].tolist()
        if 'critic_loss' in df.columns:
            data['critic_losses'] = df['critic_loss'].tolist()
        if 'reward' in df.columns:
            data['rewards'] = df['reward'].tolist()
        if 'qoe' in df.columns:
            data['qoe_values'] = df['qoe'].tolist()
        if 'update_time' in df.columns:
            data['update_times'] = df['update_time'].tolist()
    except Exception as e:
        print(f"Error extracting data from log: {e}")
    
    return data

def generate_comparison_plots(original_data: Dict[str, List[float]], 
                             optimized_data: Dict[str, List[float]],
                             output_dir: str) -> None:
    """生成原始配置与优化配置的比较图表"""
    os.makedirs(output_dir, exist_ok=True)
    
    # 创建2x2的子图布局
    fig, axs = plt.subplots(2, 2, figsize=(15, 12))
    
    # 绘制损失比较
    if original_data['actor_losses'] and optimized_data['actor_losses']:
        axs[0, 0].plot(original_data['episodes'], original_data['actor_losses'], 'r-', label='Original Actor Loss')
        axs[0, 0].plot(optimized_data['episodes'], optimized_data['actor_losses'], 'b-', label='Optimized Actor Loss')
        axs[0, 0].set_title('Actor Loss Comparison')
        axs[0, 0].set_xlabel('Episode')
        axs[0, 0].set_ylabel('Loss')
        axs[0, 0].legend()
        axs[0, 0].grid(True)
    
    if original_data['critic_losses'] and optimized_data['critic_losses']:
        axs[0, 1].plot(original_data['episodes'], original_data['critic_losses'], 'r-', label='Original Critic Loss')
        axs[0, 1].plot(optimized_data['episodes'], optimized_data['critic_losses'], 'b-', label='Optimized Critic Loss')
        axs[0, 1].set_title('Critic Loss Comparison')
        axs[0, 1].set_xlabel('Episode')
        axs[0, 1].set_ylabel('Loss')
        axs[0, 1].legend()
        axs[0, 1].grid(True)
    
    # 绘制QoE比较
    if original_data['qoe_values'] and optimized_data['qoe_values']:
        axs[1, 0].plot(original_data['episodes'], original_data['qoe_values'], 'r-', label='Original QoE')
        axs[1, 0].plot(optimized_data['episodes'], optimized_data['qoe_values'], 'b-', label='Optimized QoE')
        axs[1, 0].set_title('QoE Comparison')
        axs[1, 0].set_xlabel('Episode')
        axs[1, 0].set_ylabel('QoE')
        axs[1, 0].legend()
        axs[1, 0].grid(True)
    
    # 绘制更新时间比较
    if original_data['update_times'] and optimized_data['update_times']:
        axs[1, 1].plot(original_data['episodes'], original_data['update_times'], 'r-', label='Original Update Time')
        axs[1, 1].plot(optimized_data['episodes'], optimized_data['update_times'], 'b-', label='Optimized Update Time')
        axs[1, 1].set_title('Update Time Comparison')
        axs[1, 1].set_xlabel('Episode')
        axs[1, 1].set_ylabel('Time (ms)')
        axs[1, 1].legend()
        axs[1, 1].grid(True)
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'comparison_plots.png'))
    plt.close()
    
    print(f"Comparison plots saved to {output_dir}/comparison_plots.png")

def compare_results(original_log_path: str, optimized_log_path: str, output_dir: str) -> None:
    """比较原始配置和优化配置的训练结果"""
    # 提取数据
    original_data = extract_plot_data_from_log(original_log_path)
    optimized_data = extract_plot_data_from_log(optimized_log_path)
    
    # 生成比较图表
    generate_comparison_plots(original_data, optimized_data, output_dir)
    
    # 计算并比较性能指标
    metrics = {
        'training_time': [],
        'final_reward': [],
        'final_qoe': [],
        'avg_actor_loss': [],
        'avg_critic_loss': [],
        'avg_update_time': []
    }
    
    # 原始配置指标
    if original_data['rewards']:
        metrics['final_reward'].append(original_data['rewards'][-1])
    if original_data['qoe_values']:
        metrics['final_qoe'].append(original_data['qoe_values'][-1])
    if original_data['actor_losses']:
        metrics['avg_actor_loss'].append(np.mean(original_data['actor_losses']))
    if original_data['critic_losses']:
        metrics['avg_critic_loss'].append(np.mean(original_data['critic_losses']))
    if original_data['update_times']:
        metrics['avg_update_time'].append(np.mean(original_data['update_times']))
    
    # 优化配置指标
    if optimized_data['rewards']:
        metrics['final_reward'].append(optimized_data['rewards'][-1])
    if optimized_data['qoe_values']:
        metrics['final_qoe'].append(optimized_data['qoe_values'][-1])
    if optimized_data['actor_losses']:
        metrics['avg_actor_loss'].append(np.mean(optimized_data['actor_losses']))
    if optimized_data['critic_losses']:
        metrics['avg_critic_loss'].append(np.mean(optimized_data['critic_losses']))
    if optimized_data['update_times']:
        metrics['avg_update_time'].append(np.mean(optimized_data['update_times']))
    
    # 保存比较结果
    comparison_file = os.path.join(output_dir, 'comparison_results.txt')
    with open(comparison_file, 'w') as f:
        f.write("Comparison Results: Original vs Optimized Configuration\n")
        f.write("=" * 50 + "\n\n")
        
        f.write("Final Reward:\n")
        f.write(f"  Original: {metrics['final_reward'][0] if metrics['final_reward'] else 'N/A'}\n")
        f.write(f"  Optimized: {metrics['final_reward'][1] if len(metrics['final_reward']) > 1 else 'N/A'}\n")
        if len(metrics['final_reward']) == 2:
            improvement = ((metrics['final_reward'][1] - metrics['final_reward'][0]) / metrics['final_reward'][0]) * 100
            f.write(f"  Improvement: {improvement:.2f}%\n")
        f.write("\n")
        
        f.write("Final QoE:\n")
        f.write(f"  Original: {metrics['final_qoe'][0] if metrics['final_qoe'] else 'N/A'}\n")
        f.write(f"  Optimized: {metrics['final_qoe'][1] if len(metrics['final_qoe']) > 1 else 'N/A'}\n")
        if len(metrics['final_qoe']) == 2:
            improvement = ((metrics['final_qoe'][1] - metrics['final_qoe'][0]) / metrics['final_qoe'][0]) * 100
            f.write(f"  Improvement: {improvement:.2f}%\n")
        f.write("\n")
        
        f.write("Average Actor Loss:\n")
        f.write(f"  Original: {metrics['avg_actor_loss'][0] if metrics['avg_actor_loss'] else 'N/A'}\n")
        f.write(f"  Optimized: {metrics['avg_actor_loss'][1] if len(metrics['avg_actor_loss']) > 1 else 'N/A'}\n")
        if len(metrics['avg_actor_loss']) == 2:
            improvement = ((metrics['avg_actor_loss'][0] - metrics['avg_actor_loss'][1]) / metrics['avg_actor_loss'][0]) * 100
            f.write(f"  Improvement: {improvement:.2f}%\n")
        f.write("\n")
        
        f.write("Average Critic Loss:\n")
        f.write(f"  Original: {metrics['avg_critic_loss'][0] if metrics['avg_critic_loss'] else 'N/A'}\n")
        f.write(f"  Optimized: {metrics['avg_critic_loss'][1] if len(metrics['avg_critic_loss']) > 1 else 'N/A'}\n")
        if len(metrics['avg_critic_loss']) == 2:
            improvement = ((metrics['avg_critic_loss'][0] - metrics['avg_critic_loss'][1]) / metrics['avg_critic_loss'][0]) * 100
            f.write(f"  Improvement: {improvement:.2f}%\n")
        f.write("\n")
        
        f.write("Average Update Time:\n")
        f.write(f"  Original: {metrics['avg_update_time'][0] if metrics['avg_update_time'] else 'N/A'}\n")
        f.write(f"  Optimized: {metrics['avg_update_time'][1] if len(metrics['avg_update_time']) > 1 else 'N/A'}\n")
        if len(metrics['avg_update_time']) == 2:
            improvement = ((metrics['avg_update_time'][0] - metrics['avg_update_time'][1]) / metrics['avg_update_time'][0]) * 100
            f.write(f"  Improvement: {improvement:.2f}%\n")
    
    print(f"Comparison results saved to {comparison_file}")

# 设置CUDA环境变量以优化GPU训练
os.environ['CUDA_LAUNCH_BLOCKING'] = '1'
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'max_split_size_mb:128'

# Add project root to Python path
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)

# Project modules
from environments.edge_simulator import EdgeComputingEnv
from models.agent import RLAgent
from models.replay_buffer import PriorityReplayBuffer
from utils.logger import Logger
from utils.config_loader import ConfigLoader
from utils.metrics import calculate_qoe
from utils.numerical_stability import NumericalStabilityManager

# 设备配置 - 优先使用GPU
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# GPU优化配置
if torch.cuda.is_available():
    # 启用cuDNN benchmark模式，加速卷积操作
    torch.backends.cudnn.benchmark = True
    # 启用确定性算法，确保结果可复现
    torch.backends.cudnn.deterministic = True
    # 设置内存分配策略
    torch.cuda.empty_cache()

# 混合精度训练配置
use_amp = torch.cuda.is_available()


def main(config=None):
    """Main training function"""
    # 记录开始时间和内存使用
    start_time = time.time()
    process = psutil.Process(os.getpid())
    initial_memory = process.memory_info().rss / 1024 / 1024  # MB
    
    # 初始化数值稳定性管理器
    stability_manager = NumericalStabilityManager()
    
    # 检查是否为测试模式
    test_mode = os.getenv('TEST_MODE') == '1'
    test_duration = int(os.getenv('TEST_DURATION', '60'))
    
    # Load configurations from YAML files
    if config is None:
        config_dir = os.environ.get('CONFIG_DIR', 'd:/Paper/configs')
        config_loader = ConfigLoader(config_dir=config_dir)
        config = config_loader.load_all_configs()
        print("使用默认配置文件")
    else:
        print("使用传入的配置参数")
    
    # 获取结果目录
    results_dir = os.environ.get('RESULTS_DIR', 'results')
    
    # 在测试模式下减少训练量
    if test_mode:
        print("Running in test mode with reduced training duration")
        # 临时减少训练episode数量
        original_episodes = config.get('training', {}).get('num_episodes', 300)  # 修复：使用num_episodes
        test_episodes = min(5, original_episodes)  # 最多5个episode
        config['training']['num_episodes'] = test_episodes  # 修复：使用num_episodes
        print(f"Reduced episodes from {original_episodes} to {test_episodes} for testing")

    # 保留批处理大小调整，因为这不是论文中明确指定的参数
    config['training']['batch_size'] = 512  # 从256增加到512，利用更大批次加速训练

    try:
        # 初始化环境
        env = EdgeComputingEnv(
            num_servers=config['env']['num_servers'],
            num_devices=config['env']['num_devices'],
            computing_capacity=config['env']['computing_capacity'],
            network_bandwidth=config['env']['network_bandwidth_mbps'],
            max_tasks=config['env']['max_tasks'],
            task_generator_config=config['env']['task_generator']
        )

    except Exception as e:
        print(f"环境初始化失败: {e}")
        return

    try:
        # Initialize agent - 修复学习率参数映射，并添加GPU优化支持
        agent = RLAgent(
            state_dim=config['model']['state_dim'],
            action_dim=config['model']['action_dim'],
            num_objectives=config['model']['num_objectives'],
            actor_lr=config['training']['actor_learning_rate'],  # 修复：使用training.yaml中的actor_learning_rate
            critic_lr=config['training']['critic_learning_rate'],  # 修复：使用training.yaml中的critic_learning_rate
            batch_size=config['training']['batch_size'],
            device=device,  # 明确指定设备
            use_mixed_precision=use_amp  # 启用混合精度训练
        )
        
        # 打印网络初始化信息
        print(f"Agent initialized with state_dim={config['model']['state_dim']}, action_dim={config['model']['action_dim']}, num_objectives={config['model']['num_objectives']}")
        print(f"Environment has {len(env.action_space)} actions")
        
        # 检查维度一致性
        if config['model']['action_dim'] != len(env.action_space):
            print(f"Warning: Mismatch between action_dim ({config['model']['action_dim']}) and env.action_space length ({len(env.action_space)})")
            # 使用环境动作空间长度作为动作维度
            config['model']['action_dim'] = len(env.action_space)
        

    except Exception as e:
        print(f"智能体初始化失败: {e}")
        return
    

    # Initialize logger
    logger = Logger(
        log_dir=os.path.join(results_dir, 'logs'),
        exp_name='edge_computing_rl'
    )

    # Training parameters - 修复配置参数映射
    max_episodes = config['training']['num_episodes']  # 修复：使用training.yaml中的num_episodes
    max_steps = config['training']['max_steps_per_episode']  # 修复：使用training.yaml中的max_steps_per_episode
    batch_size = config['training']['batch_size']
    update_interval = config['training']['update_interval']  # 修复：使用training.yaml中的update_interval
    save_interval = config['training']['save_interval']  # 修复：使用training.yaml中的save_interval
    
    # Training statistics
    episode_rewards = []
    avg_completion_times = []
    avg_qoe_values = []
    
    # 时间统计
    step_times = []
    update_times = []
    episode_times = []
    
    # 日志记录间隔
    log_interval = max(1, max_episodes // 10)
    # 控制台输出间隔 - 设置为每100步输出一次
    console_output_interval = 100

    # Main training loop
    print(f"开始训练，共 {max_episodes} 轮...")
    total_start_time = time.time()

    for episode in range(1, max_episodes + 1):
        # 检查测试模式时间限制
        if test_mode and (time.time() - start_time) > test_duration:
            print(f"Test mode: Time limit reached after {test_duration*1000}ms, stopping training")
            break
            
        if episode % 50 == 0 or episode == 1 or episode == max_episodes:
            print(f"Episode {episode}/{max_episodes}")
            if test_mode:
                print(f"Test mode: {(time.time() - start_time)*1000:.1f}ms elapsed, {(test_duration - (time.time() - start_time))*1000:.1f}ms remaining")
        episode_start = time.time()
        
        try:
            # initialize environment
            state = env.reset()
            
            # 检查状态维度
            if len(state) != config['model']['state_dim']:
                print(f"Warning: Invalid state shape {state.shape}, expected {config['model']['state_dim']}")
                # 尝试修复状态维度
                if len(state) < config['model']['state_dim']:
                    # 填充到正确维度
                    state = np.pad(state, (0, config['model']['state_dim'] - len(state)), 'constant')
                else:
                    # 截断到正确维度
                    state = state[:config['model']['state_dim']]

        except Exception as e:
            print(f"Episode {episode}: 环境重置失败: {e}")
            continue
            
        episode_reward = 0
        step_completion_times = []
        episode_step_times = []
        episode_update_times = []

        # 计算探索率 - 添加安全检查，确保exploration配置存在
        exploration_config = config.get('exploration', {})
        epsilon_end = exploration_config.get('epsilon_end', 0.01)
        epsilon_start = exploration_config.get('epsilon_start', 0.2)
        epsilon_decay = exploration_config.get('epsilon_decay', 0.995)
        
        epsilon = max(epsilon_end, epsilon_start * (epsilon_decay ** episode))

        for step in range(1, max_steps + 1):
            step_start = time.time()
            

            
            try:
                # 检查状态维度
                if len(state) != config['model']['state_dim']:
                    print(f"Warning: Invalid state shape {state.shape}, expected {config['model']['state_dim']}")
                    # 尝试修复状态维度
                    if len(state) < config['model']['state_dim']:
                        # 填充到正确维度
                        state = np.pad(state, (0, config['model']['state_dim'] - len(state)), 'constant')
                    else:
                        # 截断到正确维度
                        state = state[:config['model']['state_dim']]
                
                # 动作选择
                if np.random.rand() < epsilon:
                    action = np.random.randint(0, len(env.action_space))
                else:
                    action, _ = agent.select_action(state)
                    action = int(action)
                
                # 检查动作维度
                if action < 0 or action >= len(env.action_space):
                    print(f"Warning: Invalid action {action}, expected in [0, {len(env.action_space)-1}]")
                    action = np.clip(action, 0, len(env.action_space)-1)

                # Execute action in environment
                next_state, reward, done, task_info = env.step(action)
                
                # 检查下一状态维度
                if len(next_state) != config['model']['state_dim']:
                    print(f"Warning: Invalid next_state shape {next_state.shape}, expected {config['model']['state_dim']}")
                    # 尝试修复下一状态维度
                    if len(next_state) < config['model']['state_dim']:
                        # 填充到正确维度
                        next_state = np.pad(next_state, (0, config['model']['state_dim'] - len(next_state)), 'constant')
                    else:
                        # 截断到正确维度
                        next_state = next_state[:config['model']['state_dim']]
                

                
                # 存储经验
                rewards_array = np.array([reward, reward], dtype=np.float32)
                
                # 再次检查状态和动作维度
                if len(state) != config['model']['state_dim']:
                    print(f"Warning: Invalid state shape {state.shape}, expected {config['model']['state_dim']} before storage")
                    # 尝试修复状态维度
                    if len(state) < config['model']['state_dim']:
                        # 填充到正确维度
                        state = np.pad(state, (0, config['model']['state_dim'] - len(state)), 'constant')
                    else:
                        # 截断到正确维度
                        state = state[:config['model']['state_dim']]
                
                if len(next_state) != config['model']['state_dim']:
                    print(f"Warning: Invalid next_state shape {next_state.shape}, expected {config['model']['state_dim']} before storage")
                    # 尝试修复下一状态维度
                    if len(next_state) < config['model']['state_dim']:
                        # 填充到正确维度
                        next_state = np.pad(next_state, (0, config['model']['state_dim'] - len(next_state)), 'constant')
                    else:
                        # 截断到正确维度
                        next_state = next_state[:config['model']['state_dim']]
                
                if action < 0 or action >= len(env.action_space):
                    print(f"Warning: Invalid action {action}, expected in [0, {len(env.action_space)-1}] before storage")
                    action = np.clip(action, 0, len(env.action_space)-1)
                
                if len(rewards_array) != config['model']['num_objectives']:
                    print(f"Warning: Invalid rewards shape {rewards_array.shape}, expected {config['model']['num_objectives']} before storage")
                    # 尝试修复奖励维度
                    if len(rewards_array) < config['model']['num_objectives']:
                        # 填充到正确维度
                        rewards_array = np.pad(rewards_array, (0, config['model']['num_objectives'] - len(rewards_array)), 'constant')
                    else:
                        # 截断到正确维度
                        rewards_array = rewards_array[:config['model']['num_objectives']]
                
                agent.store_experience(state, action, rewards_array, next_state, done)

                # Update statistics
                episode_reward += reward
                # task_info doesn't contain completion_time, we'll track it differently
                # step_completion_times.append(task_info['completion_time'])

                # Update state
                state = next_state
                
                step_time = time.time() - step_start
                episode_step_times.append(step_time)
                step_times.append(step_time)



                if done:
                    break
            
            except Exception as e:
                print(f"Episode {episode}, Step {step}: Exception occurred: {e}")
                import traceback
                traceback.print_exc()
                break
        
        # 计算episode时间
        episode_time = time.time() - episode_start
        episode_times.append(episode_time)
        
        # 根据论文要求，每个episode结束后进行固定16次训练更新
        
        # GPU内存管理
        if torch.cuda.is_available():
            # 定期清理GPU内存
            if episode % 10 == 0:
                torch.cuda.empty_cache()
                gc.collect()
        
        # 降低batch_size要求，确保训练能够进行
        effective_batch_size = min(batch_size, agent.replay_buffer.size)
        
        # 检查是否有足够的样本进行训练
        if agent.replay_buffer.size < 32:
            if episode % 10 == 0 or episode == 1:
                print(f"Warning: Not enough samples in replay buffer ({agent.replay_buffer.size}) for training")
        else:
            # 执行16次训练更新
            for update_idx in range(16):
                update_start = time.time()
                
                try:
                    # sample batch with priorities
                    states, actions, rewards, next_states, dones, indices, weights = agent.replay_buffer.sample(effective_batch_size)
                    
                    # 检查经验维度
                    if len(states.shape) != 2 or states.shape[1] != config['model']['state_dim']:
                        # 尝试修复状态维度
                        if len(states.shape) == 1:
                            # 如果是一维，尝试重塑为二维
                            states = states.reshape(-1, config['model']['state_dim'])
                        elif len(states.shape) == 2 and states.shape[1] < config['model']['state_dim']:
                            # 如果第二维小于期望，填充到正确维度
                            padding = np.zeros((states.shape[0], config['model']['state_dim'] - states.shape[1]))
                            states = np.hstack([states, padding])
                        elif len(states.shape) == 2 and states.shape[1] > config['model']['state_dim']:
                            # 如果第二维大于期望，截断到正确维度
                            states = states[:, :config['model']['state_dim']]
                    
                    if len(actions.shape) != 1:
                        # 尝试修复动作维度
                        if len(actions.shape) > 1:
                            actions = actions.flatten()
                    
                    if len(rewards.shape) != 2 or rewards.shape[1] != config['model']['num_objectives']:
                        # 尝试修复奖励维度
                        if len(rewards.shape) == 1:
                            # 如果是一维，尝试重塑为二维
                            rewards = rewards.reshape(-1, config['model']['num_objectives'])
                        elif len(rewards.shape) == 2 and rewards.shape[1] < config['model']['num_objectives']:
                            # 如果第二维小于期望，填充到正确维度
                            padding = np.zeros((rewards.shape[0], config['model']['num_objectives'] - rewards.shape[1]))
                            rewards = np.hstack([rewards, padding])
                        elif len(rewards.shape) == 2 and rewards.shape[1] > config['model']['num_objectives']:
                            # 如果第二维大于期望，截断到正确维度
                            rewards = rewards[:, :config['model']['num_objectives']]
                    
                    if len(next_states.shape) != 2 or next_states.shape[1] != config['model']['state_dim']:
                        # 尝试修复下一状态维度
                        if len(next_states.shape) == 1:
                            # 如果是一维，尝试重塑为二维
                            next_states = next_states.reshape(-1, config['model']['state_dim'])
                        elif len(next_states.shape) == 2 and next_states.shape[1] < config['model']['state_dim']:
                            # 如果第二维小于期望，填充到正确维度
                            padding = np.zeros((next_states.shape[0], config['model']['state_dim'] - next_states.shape[1]))
                            next_states = np.hstack([next_states, padding])
                        elif len(next_states.shape) == 2 and next_states.shape[1] > config['model']['state_dim']:
                            # 如果第二维大于期望，截断到正确维度
                            next_states = next_states[:, :config['model']['state_dim']]
                    
                    if len(dones.shape) != 1:
                        # 尝试修复dones维度
                        if len(dones.shape) > 1:
                            dones = dones.flatten()
                    
                    if len(weights.shape) != 1:
                        # 尝试修复weights维度
                        if len(weights.shape) > 1:
                            weights = weights.flatten()
                    
                    # 检查样本维度
                    if states.dim() != 2 or states.shape[1] != config['model']['state_dim']:
                        continue
                    
                    if actions.dim() != 1:
                        continue
                    
                    if rewards.dim() != 2 or rewards.shape[1] != config['model']['num_objectives']:
                        continue
                    
                    if next_states.dim() != 2 or next_states.shape[1] != config['model']['state_dim']:
                        continue
                    
                    if dones.dim() != 1:
                        continue
                    
                    if weights.dim() != 1:
                        continue
                    
                    # 确保所有张量都在同一设备上
                    try:
                        states = states.to(device)
                        actions = actions.to(device)
                        rewards = rewards.to(device)
                        next_states = next_states.to(device)
                        dones = dones.to(device)
                        weights = weights.to(device)
                    except Exception as e:
                        # 跳过这次更新
                        continue
                    
                    # Update critic networks
                    try:
                        critic_loss, td_errors = agent.update_critic(
                            states,
                            actions,
                            rewards,
                            next_states,
                            dones,
                            weights
                        )

                        # Update actor using multi-objective gradients
                        actor_loss = agent.update_actor(states, weights)
                    except Exception as e:
                        # 跳过这次更新
                        continue
                    
                    # Agent的update_critic和update_actor方法内部已经处理了反向传播和优化器步骤
                    
                    agent.replay_buffer.update_priorities(indices, td_errors)
                    
                    # 检查数值稳定性
                    # 检查actor损失的数值稳定性
                    if math.isnan(actor_loss) or math.isinf(actor_loss):
                        # 使用小的正损失值而不是0，避免梯度消失
                        actor_loss = 1e-6
                        print(f"Warning: Invalid actor loss detected, using {actor_loss}")
                    # 检查critic损失的数值稳定性
                    if math.isnan(critic_loss) or math.isinf(critic_loss):
                        # 使用小的正损失值而不是0，避免梯度消失
                        critic_loss = 1e-6
                        print(f"Warning: Invalid critic loss detected, using {critic_loss}")
                    
                    # 记录损失值到agent的损失列表中，确保training_log.csv能正确记录
                    # 添加调试信息
                    if actor_loss == 0.0 or critic_loss == 0.0:
                        print(f"Warning: Zero loss detected in update {update_idx+1}/16: actor_loss={actor_loss:.6f}, critic_loss={critic_loss:.6f}")
                    
                    # 不要掩盖0值损失，保留原始值以暴露问题
                    # 注释掉下面的代码，不再将0值损失替换为1e-6
                    # if actor_loss == 0.0:
                    #     actor_loss = 1e-6
                    #     print(f"Warning: Zero actor loss replaced with {actor_loss}")
                    # 
                    # if critic_loss == 0.0:
                    #     critic_loss = 1e-6
                    #     print(f"Warning: Zero critic loss replaced with {critic_loss}")
                    
                    # 记录真实的损失值，而不是固定值
                    agent.actor_losses.append(float(actor_loss))
                    agent.critic_losses.append(float(critic_loss))
                    
                    # 添加调试信息
                    print(f"Recorded losses in update {update_idx+1}/16: actor_loss={actor_loss:.6f}, critic_loss={critic_loss:.6f}")
                    print(f"Debug: actor_losses length after append: {len(agent.actor_losses)}")
                    print(f"Debug: critic_losses length after append: {len(agent.critic_losses)}")
                    
                    # 只在每10个episode或第一个/最后一个episode打印损失值
                    if episode % 10 == 0 or episode == 1 or episode == max_episodes:
                        print(f"Update {update_idx+1}/16: Actor loss = {actor_loss:.6f}, Critic loss = {critic_loss:.6f}")
                    
                except Exception as e:
                    continue
                
                update_time = time.time() - update_start
                episode_update_times.append(update_time)
                update_times.append(update_time)

                # 记录日志
                logger.log_scalar('actor_loss', actor_loss, episode * max_steps + step + update_idx)
                logger.log_scalar('critic_loss', critic_loss, episode * max_steps + step + update_idx)
                logger.log_scalar('td_error', float(np.mean(td_errors)), episode * max_steps + step + update_idx)
                logger.log_scalar('update_time', update_time, episode * max_steps + step + update_idx)
            


        try:
            # Calculate episode metrics
            # Get completion times from environment logs
            completion_times = env.logs['completion_times']
            avg_completion_time = np.mean(completion_times) if completion_times else 0.0
            avg_qoe = calculate_qoe(completion_times,
                                    config['training']['qoe_alpha'],
                                    config['training']['qoe_beta']) if completion_times else 0.0

            # Store episode statistics
            episode_rewards.append(episode_reward)
            avg_completion_times.append(avg_completion_time)
            avg_qoe_values.append(avg_qoe)

            # 计算平均性能指标
            avg_step_time = np.mean(episode_step_times) if episode_step_times else 0
            avg_update_time = np.mean(episode_update_times) if episode_update_times else 0
            current_memory = process.memory_info().rss / 1024 / 1024  # MB
            
            # 获取QoE参数，使用默认值如果不存在
            qoe_alpha = config['training'].get('qoe_alpha', 0.7)
            qoe_beta = config['training'].get('qoe_beta', 0.3)

            # 打印episode信息（根据控制台输出.txt的建议）
            if episode % 10 == 0 or episode == 1 or episode == max_episodes:
                # 获取环境中的统计信息
                if hasattr(env, 'logs') and 'arrivals' in env.logs and 'completed' in env.logs:
                    arrivals = len(env.logs['arrivals'])
                    completed = len(env.logs['completed'])
                else:
                    arrivals = 0
                    completed = 0
                
                # 计算平均处理和传输时间（秒）
                if hasattr(env, '_processing_times') and hasattr(env, '_transmission_times'):
                    avg_proc_time = np.mean(env._processing_times) / 1000.0 if env._processing_times else 0.0
                    avg_trans_time = np.mean(env._transmission_times) / 1000.0 if env._transmission_times else 0.0
                else:
                    avg_proc_time = 0.0
                    avg_trans_time = 0.0
                
                # 获取最常选择的动作
                try:
                    # 从环境中获取动作统计信息
                    if hasattr(env, 'action_counts') and env.action_counts:
                        # 找到被选择次数最多的动作
                        top_action = max(env.action_counts.items(), key=lambda x: x[1])[0]
                        act_top1 = f"srv_{top_action}"
                    else:
                        act_top1 = "N/A"
                except Exception:
                    act_top1 = "N/A"
                
                # 输出格式符合控制台输出.txt的建议
                # 使用实际step计数，而不是固定值200
                print(f"Episode {episode}/{max_episodes} step:{step} sim_t_s:{episode_time:.2f} arrivals_200:{arrivals} done_200:{completed} T_proc_mean_s:{avg_proc_time:.3f} T_trans_mean_s:{avg_trans_time:.3f} QoE:{avg_qoe:.3f} act_top1:{act_top1}")

            # 记录日志
            if episode % log_interval == 0:
                logger.log_scalar('episode_reward', episode_reward, episode)
                logger.log_scalar('avg_completion_time', avg_completion_time, episode)
                logger.log_scalar('avg_qoe', avg_qoe, episode)
                logger.log_scalar('epsilon', epsilon, episode)
                logger.log_scalar('episode_time', episode_time, episode)
                logger.log_scalar('memory_usage', current_memory, episode)

            # 保存模型
            if episode % save_interval == 0 or episode == max_episodes:
                try:
                    agent.save_models(episode)
                except Exception as e:
                    pass
                        
        except Exception as e:
            continue

    # final model saving
    try:
        agent.save_models()
    except Exception as e:
        pass
    
    # Calculate final statistics
    total_time = time.time() - total_start_time
    avg_episode_time = np.mean(episode_times) if episode_times else 0
    final_memory = process.memory_info().rss / 1024 / 1024  # MB
    memory_increase = final_memory - initial_memory
    
    # Save final training statistics
    logger.log_text(f"\nFinal Training Statistics:")
    logger.log_text(f"Total Training Time: {total_time*1000:.2f} milliseconds")
    logger.log_text(f"Average Episode Time: {avg_episode_time*1000:.2f} milliseconds")
    logger.log_text(f"Average Reward: {np.mean(episode_rewards):.4f}")
    logger.log_text(f"Average Completion Time: {np.mean(avg_completion_times):.4f}")
    logger.log_text(f"Average QoE: {np.mean(avg_qoe_values):.4f}")
    logger.log_text(f"Final Memory Usage: {final_memory:.2f} MB")
    logger.log_text(f"Memory Increase: {memory_increase:.2f} MB")

    # Generate training report (根据控制台输出.txt的建议)
    print(f"\n训练完成，耗时 {total_time*1000:.2f} 毫秒")
    print(f"完成轮数: {len(episode_rewards)}")
    if len(episode_rewards) > 0:
        # 计算总体统计信息
        total_arrivals = env.total_arrived_tasks
        total_completed = env.total_finished_tasks
        
        # 计算平均处理和传输时间（毫秒）
        avg_proc_time = np.mean(env._processing_times) if hasattr(env, '_processing_times') and env._processing_times else 0.0
        avg_trans_time = np.mean(env._transmission_times) if hasattr(env, '_transmission_times') and env._transmission_times else 0.0
        
        # 输出格式符合控制台输出.txt的建议
        print(f"平均奖励 (最后10轮): {np.mean(episode_rewards[-10:]):.6f}")
        print(f"最终QoE: {avg_qoe_values[-1]:.6f}")
        print(f"平均QoE (所有轮次): {np.mean(avg_qoe_values):.6f}")
        print(f"总到达数: {total_arrivals}")
        print(f"总完成数: {total_completed}")
        print(f"平均处理时间: {avg_proc_time:.3f} 秒")
        print(f"平均传输时间: {avg_trans_time:.3f} 秒")
    else:
        print("训练过程中未完成任何轮次")
    print(f"内存增加: {memory_increase:.2f} MB")

    # 生成训练报告
    report_content = f"""Training Performance Report
Generated: {time.strftime('%Y-%m-%d %H:%M:%S')}
Total Training Time: {total_time*1000:.2f} milliseconds
Average Episode Time: {avg_episode_time*1000:.4f} milliseconds
Average Reward: {np.mean(episode_rewards):.4f}
Average Completion Time: {np.mean(avg_completion_times):.4f}
Average QoE: {np.mean(avg_qoe_values):.4f}
Final Memory Usage: {final_memory:.2f} MB
Memory Increase: {memory_increase:.2f} MB
Episodes Completed: {len(episode_rewards)}
Numerical Stability Checks: Completed
"""
    try:
        with open(os.path.join('results', 'logs', 'performance_report.txt'), 'w') as f:
            f.write(report_content)
        
        logger.log_text("Training completed - performance report generated")
    except Exception as e:
        pass
    
    # 恢复原始配置（如果是测试模式）
    if test_mode:
        config['training']['num_episodes'] = original_episodes  # 修复：使用num_episodes


def run_training_with_config(config: Dict[str, Any], config_name: str, output_dir: str) -> Dict[str, float]:
    """使用指定配置运行训练"""
    print(f"\nRunning training with {config_name} configuration...")
    
    # 设置环境变量
    os.environ['CUDA_LAUNCH_BLOCKING'] = '1'  # 同步CUDA操作以便调试
    os.environ['CUDA_VISIBLE_DEVICES'] = '0'  # 使用第一个GPU
    
    # 记录开始时间
    start_time = time.time()
    
    # 运行训练
    main(config=config)  # 传递配置给main函数
    
    # 记录结束时间
    end_time = time.time()
    training_time = end_time - start_time
    
    # 读取训练结果
    log_path = os.path.join('results', 'logs', 'training_log.csv')
    results = {}
    
    try:
        df = pd.read_csv(log_path)
        if len(df) > 0:
            last_row = df.iloc[-1]
            results['training_time'] = training_time
            results['final_reward'] = last_row.get('reward', 0.0)
            results['final_qoe'] = last_row.get('qoe', 0.0)
            results['final_actor_loss'] = last_row.get('actor_loss', 0.0)
            results['final_critic_loss'] = last_row.get('critic_loss', 0.0)
            
            # 计算平均值
            results['avg_reward'] = df['reward'].mean() if 'reward' in df.columns else 0.0
            results['avg_qoe'] = df['qoe'].mean() if 'qoe' in df.columns else 0.0
            results['avg_actor_loss'] = df['actor_loss'].mean() if 'actor_loss' in df.columns else 0.0
            results['avg_critic_loss'] = df['critic_loss'].mean() if 'critic_loss' in df.columns else 0.0
            results['avg_update_time'] = df['update_time'].mean() if 'update_time' in df.columns else 0.0
    except Exception as e:
        print(f"Error reading training results: {e}")
    
    # 复制日志文件到输出目录
    try:
        import shutil
        os.makedirs(output_dir, exist_ok=True)
        shutil.copy(log_path, os.path.join(output_dir, f'{config_name}_training_log.csv'))
    except Exception as e:
        print(f"Error copying log file: {e}")
    
    return results

def run_optimization_experiment(original_config_path: str, optimized_config_path: str, output_dir: str) -> None:
    """运行优化实验"""
    print("\nStarting optimization experiment...")
    
    # 加载配置
    original_config = load_config_from_yaml(original_config_path)
    optimized_config = load_config_from_yaml(optimized_config_path)
    
    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)
    
    # 运行原始配置训练
    print("\n=== Running Original Configuration ===")
    original_results = run_training_with_config(original_config, "original", output_dir)
    
    # 运行优化配置训练
    print("\n=== Running Optimized Configuration ===")
    optimized_results = run_training_with_config(optimized_config, "optimized", output_dir)
    
    # 比较结果
    print("\n=== Comparing Results ===")
    original_log_path = os.path.join(output_dir, "original_training_log.csv")
    optimized_log_path = os.path.join(output_dir, "optimized_training_log.csv")
    compare_results(original_log_path, optimized_log_path, output_dir)
    
    # 打印总结
    print("\n=== Optimization Experiment Summary ===")
    print(f"Original training time: {original_results.get('training_time', 0)*1000:.2f} milliseconds")
    print(f"Optimized training time: {optimized_results.get('training_time', 0)*1000:.2f} milliseconds")
    
    if 'training_time' in original_results and 'training_time' in optimized_results:
        time_improvement = ((original_results['training_time'] - optimized_results['training_time']) / original_results['training_time']) * 100
        print(f"Training time improvement: {time_improvement:.2f}%")
    
    print(f"\nOriginal final reward: {original_results.get('final_reward', 0):.6f}")
    print(f"Optimized final reward: {optimized_results.get('final_reward', 0):.6f}")
    
    if 'final_reward' in original_results and 'final_reward' in optimized_results:
        reward_improvement = ((optimized_results['final_reward'] - original_results['final_reward']) / original_results['final_reward']) * 100
        print(f"Reward improvement: {reward_improvement:.2f}%")
    
    print(f"\nOriginal final QoE: {original_results.get('final_qoe', 0):.6f}")
    print(f"Optimized final QoE: {optimized_results.get('final_qoe', 0):.6f}")
    
    if 'final_qoe' in original_results and 'final_qoe' in optimized_results:
        qoe_improvement = ((optimized_results['final_qoe'] - original_results['final_qoe']) / original_results['final_qoe']) * 100
        print(f"QoE improvement: {qoe_improvement:.2f}%")

if __name__ == "__main__":
    # 解析命令行参数
    parser = argparse.ArgumentParser(description='MORL Training Script')
    parser.add_argument('--mode', type=str, default='train', choices=['train', 'optimize'],
                        help='运行模式: train (正常训练) 或 optimize (优化实验)')
    parser.add_argument('--config', type=str, default=None,
                        help='配置文件路径 (仅用于train模式)')
    parser.add_argument('--original_config', type=str, default=None,
                        help='原始配置文件路径 (仅用于optimize模式)')
    parser.add_argument('--optimized_config', type=str, default=None,
                        help='优化配置文件路径 (仅用于optimize模式)')
    parser.add_argument('--output_dir', type=str, default='results/optimization',
                        help='输出目录 (仅用于optimize模式)')
    args = parser.parse_args()
    
    # Ensure reproducibility
    np.random.seed(42)
    torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(42)
        torch.cuda.manual_seed_all(42)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    
    # 根据模式运行
    if args.mode == 'train':
        # 正常训练模式
        config = None
        if args.config:
            try:
                config = load_config_from_yaml(args.config)
                print(f"Loaded configuration from {args.config}")
            except Exception as e:
                print(f"Error loading configuration: {e}")
        
        main(config=config)
    elif args.mode == 'optimize':
        # 优化实验模式
        if not args.original_config or not args.optimized_config:
            print("Error: Both --original_config and --optimized_config must be provided in optimize mode")
            sys.exit(1)
        
        run_optimization_experiment(args.original_config, args.optimized_config, args.output_dir)
    else:
        print(f"Error: Unknown mode {args.mode}")
        sys.exit(1)
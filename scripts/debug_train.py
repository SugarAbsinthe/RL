#!/usr/bin/env python3
# debug_train.py - 调试版本的训练脚本

import os
import sys
import time
import yaml
import numpy as np
import tensorflow as tf
from tensorflow.keras.optimizers import Adam
import gc
import psutil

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

# 配置TensorFlow
tf.config.optimizer.set_jit(True)
tf.config.optimizer.set_experimental_options({'auto_mixed_precision': False, 'layout_optimizer': True})
tf.config.threading.set_intra_op_parallelism_threads(8)
tf.config.threading.set_inter_op_parallelism_threads(8)
tf.config.experimental.set_synchronous_execution(False)

def main():
    """主训练函数 - 调试版本"""
    print("=== 调试版本训练开始 ===")
    
    # 强制使用CPU
    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
    print("强制使用CPU模式")
    
    # 性能监控
    start_time = time.time()
    process = psutil.Process(os.getpid())
    initial_memory = process.memory_info().rss / 1024 / 1024  # MB
    
    # 加载配置
    config_loader = ConfigLoader(config_dir='configs')
    config = config_loader.load_all_configs()
    
    print(f"训练配置: {config['training']}")
    print(f"环境配置: {config['env']}")
    
    # 初始化环境
    env = EdgeComputingEnv(
        num_servers=config['env']['num_servers'],
        num_devices=config['env']['num_devices'],
        computing_capacity=config['env']['computing_capacity'],
        network_bandwidth=config['env']['network_bandwidth'],
        max_tasks=config['env']['max_tasks'],
        task_generator_config=config['env']['task_generator']
    )
    
    print("环境初始化完成")
    
    # 初始化智能体
    agent = RLAgent(
        state_dim=config['model']['state_dim'],
        num_actions=config['model']['action_dim'],
        num_objectives=config['model']['num_objectives'],
        actor_lr=config['training']['actor_learning_rate'],
        critic_lr=config['training']['critic_learning_rate']
    )
    
    print("智能体初始化完成")
    
    # 初始化日志记录器
    logger = Logger(
        log_dir=os.path.join('results', 'logs'),
        exp_name='debug_edge_computing_rl'
    )
    
    # 训练参数
    max_episodes = config['training']['num_episodes']
    max_steps = config['training']['max_steps_per_episode']
    batch_size = config['training']['batch_size']
    update_interval = config['training']['update_interval']
    
    print(f"训练参数: episodes={max_episodes}, steps={max_steps}, batch_size={batch_size}")
    
    # 训练统计
    episode_rewards = []
    avg_completion_times = []
    avg_qoe_values = []
    
    # 主训练循环
    print(f"开始训练，共{max_episodes}个episode...")
    
    for episode in range(1, max_episodes + 1):
        print(f"\n=== Episode {episode}/{max_episodes} ===")
        episode_start = time.time()
        
        # 重置环境
        state = env.reset()
        episode_reward = 0
        step_count = 0
        task_completed_count = 0
        
        # 计算探索率
        epsilon_decay_pow = config['exploration']['epsilon_decay'] ** episode
        epsilon = max(config['exploration']['epsilon_end'],
                      config['exploration']['epsilon_start'] * epsilon_decay_pow)
        
        print(f"探索率: {epsilon:.4f}")
        
        for step in range(1, max_steps + 1):
            step_count += 1
            
            # 选择动作
            if np.random.rand() < epsilon:
                action = np.random.randint(0, len(env.action_space))
                action_type = "random"
            else:
                action, _ = agent.select_action(state)
                action = int(action[0])
                action_type = "policy"
            
            # 执行动作
            next_state, reward, done, task_info = env.step(action)
            
            # 存储经验
            rewards_array = np.array([reward, reward], dtype=np.float32)
            agent.store_experience(state, action, rewards_array, next_state, done)
            
            # 更新统计
            episode_reward += reward
            if reward != 0:
                task_completed_count += 1
            
            # 更新状态
            state = next_state
            
            # 定期训练更新
            if agent.replay_buffer.size > batch_size and step % update_interval == 0:
                try:
                    # 采样批次
                    states, actions, rewards, next_states, dones, indices, weights = agent.replay_buffer.sample(batch_size)
                    batch = {
                        'states': states,
                        'actions': actions,
                        'rewards': rewards,
                        'next_states': next_states,
                        'dones': dones
                    }
                    
                    # 更新Critic
                    critic_loss, td_errors = agent.update_critic(
                        batch['states'],
                        batch['actions'],
                        batch['rewards'],
                        batch['next_states'],
                        batch['dones'],
                        weights
                    )
                    
                    # 更新Actor
                    actor_loss = agent.update_actor(states, weights)
                    agent.replay_buffer.update_priorities(indices, td_errors)
                    
                    # 记录损失
                    logger.log_scalar('actor_loss', actor_loss, episode * max_steps + step)
                    logger.log_scalar('critic_loss', critic_loss, episode * max_steps + step)
                    
                    if step % 100 == 0:
                        print(f"Step {step}: Actor Loss={actor_loss:.6f}, Critic Loss={critic_loss:.6f}")
                        
                except Exception as e:
                    print(f"训练更新错误: {e}")
                    import traceback
                    traceback.print_exc()
            
            # 定期输出进度
            if step % 500 == 0:
                print(f"Step {step}/{max_steps}, Reward: {episode_reward:.2f}, Tasks: {task_completed_count}")
            
            if done:
                break
        
        # 计算episode指标
        episode_time = time.time() - episode_start
        completion_times = env.logs['completion_times']
        avg_completion_time = np.mean(completion_times) if completion_times else 0.0
        avg_qoe = calculate_qoe(completion_times,
                                config['training']['qoe_alpha'],
                                config['training']['qoe_beta']) if completion_times else 0.0
        
        # 存储统计
        episode_rewards.append(episode_reward)
        avg_completion_times.append(avg_completion_time)
        avg_qoe_values.append(avg_qoe)
        
        # 输出episode结果
        current_memory = process.memory_info().rss / 1024 / 1024  # MB
        print(f"Episode {episode} 结果:")
        print(f"  奖励: {episode_reward:.2f}")
        print(f"  完成任务数: {task_completed_count}")
        print(f"  平均完成时间: {avg_completion_time:.2f}ms")
        print(f"  QoE: {avg_qoe:.4f}")
        print(f"  用时: {episode_time:.2f}s")
        print(f"  内存: {current_memory:.2f}MB")
        print(f"  缓冲区大小: {agent.replay_buffer.size}")
        
        # 记录日志
        logger.log_scalar('episode_reward', episode_reward, episode)
        logger.log_scalar('avg_completion_time', avg_completion_time, episode)
        logger.log_scalar('avg_qoe', avg_qoe, episode)
        logger.log_scalar('tasks_completed', task_completed_count, episode)
        
        # 保存模型
        if episode % 10 == 0 or episode == max_episodes:
            agent.save_models(episode)
            
            # 保存训练日志
            log_data = {
                'episode': episode,
                'actor_loss': np.mean(agent.actor_losses[-100:]) if agent.actor_losses else 0.0,
                'critic_loss': np.mean(agent.critic_losses[-100:]) if agent.critic_losses else 0.0
            }
            agent.save_training_log(log_data)
    
    # 最终统计
    total_time = time.time() - start_time
    avg_episode_time = np.mean([time.time() - start_time for _ in range(len(episode_rewards))]) if episode_rewards else 0
    final_memory = process.memory_info().rss / 1024 / 1024  # MB
    memory_increase = final_memory - initial_memory
    
    print(f"\n=== 训练完成 ===")
    print(f"总用时: {total_time:.2f}秒")
    print(f"平均奖励: {np.mean(episode_rewards):.2f}")
    print(f"平均QoE: {np.mean(avg_qoe_values):.4f}")
    print(f"内存增加: {memory_increase:.2f}MB")
    
    # 保存最终模型
    agent.save_models()
    
    return episode_rewards, avg_qoe_values

if __name__ == "__main__":
    # 确保可重现性
    np.random.seed(42)
    tf.random.set_seed(42)
    
    main()
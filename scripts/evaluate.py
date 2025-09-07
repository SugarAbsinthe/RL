#!/usr/bin/env python3
# evaluate.py - Evaluation script for RL-based edge computing offloading

import os
import time
import argparse
import yaml
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
from tqdm import tqdm

# Project modules
from environments.edge_simulator import EdgeComputingEnv
from models.agent import RLAgent
from utils.logger import Logger

class EvalLogger(Logger):
    def __init__(self, result_dir):
        super().__init__(result_dir, 'evaluation')
        self.result_dir = result_dir
        self.figure_dir = os.path.join(result_dir, 'figures')
        os.makedirs(self.figure_dir, exist_ok=True)
    
    def save_summary(self, summary_data):
        import csv
        summary_file = os.path.join(self.result_dir, 'summary.csv')
        with open(summary_file, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['Method', 'Avg Reward', 'Avg Completion Time', 'Avg QoE'])
            writer.writerows(summary_data)
    
    def save_results(self, results):
        import json
        results_file = os.path.join(self.result_dir, 'results.json')
        # Convert numpy arrays to lists for JSON serialization
        json_results = {}
        for name, data in results.items():
            json_results[name] = {k: v.tolist() if isinstance(v, np.ndarray) else v 
                                  for k, v in data.items()}
        with open(results_file, 'w') as f:
            json.dump(json_results, f, indent=2)
from utils.config_loader import ConfigLoader
from utils.metrics import calculate_qoe
from utils.visualizer import Visualizer

# Baseline implementations
from scripts.baseline import EdgeQoEAgent, D3PGAgent


def evaluate_model(env, agent, config, num_episodes=10, max_steps=1000):
    """Evaluate the trained agent in the environment"""
    episode_rewards = []
    completion_times = []
    qoe_values = []
    time_variances = []

    for episode in range(1, num_episodes + 1):
        state = env.reset()
        episode_reward = 0
        step_completion_times = []

        for step in range(1, max_steps + 1):
            # Select action using agent's policy (without exploration)
            # Check if agent is a baseline agent that uses 'exploration' parameter
            if hasattr(agent, 'select_action'):
                import inspect
                sig = inspect.signature(agent.select_action)
                if 'exploration' in sig.parameters:
                    action = agent.select_action(state, exploration=False)
                else:
                    action, _ = agent.select_action(state, explore=False)
            else:
                action, _ = agent.select_action(state, explore=False)

            # Execute action in environment
            next_state, reward, done, task_info = env.step(action)

            # Update statistics
            episode_reward += reward
            # Get the actual completion time from environment logs if available
            if env.logs['completion_times']:
                # Get the most recent completion time in milliseconds
                latest_completion_time = env.logs['completion_times'][-1]
                step_completion_times.append(latest_completion_time)
            else:
                # Fallback to placeholder if no completion times recorded yet
                step_completion_times.append(100.0)  # Placeholder value in milliseconds

            # Update state
            state = next_state

            if done:
                break

        # Calculate episode metrics
        avg_completion_time = np.mean(step_completion_times)
        time_variance = np.var(step_completion_times)
        qoe = calculate_qoe(step_completion_times,
                            config['train']['qoe_alpha'],
                            config['train']['qoe_beta'])

        # Store results
        episode_rewards.append(episode_reward)
        completion_times.append(avg_completion_time)
        time_variances.append(time_variance)
        qoe_values.append(qoe)

        print(f"Episode {episode}/{num_episodes}: "
              f"Reward = {episode_reward:.2f}, "
              f"Avg Completion Time = {avg_completion_time:.2f}ms, "
              f"QoE = {qoe:.4f}")

    return {
        'rewards': np.array(episode_rewards),
        'completion_times': np.array(completion_times),
        'time_variances': np.array(time_variances),
        'qoe_values': np.array(qoe_values)
    }


def evaluate_baselines(env, config, num_episodes=10, max_steps=1000):
    """Evaluate baseline agents for comparison"""
    baselines = {
        'EdgeQoE': EdgeQoEAgent(config),
        'D3PG': D3PGAgent(config)
    }

    results = {}
    for name, agent in baselines.items():
        print(f"\nEvaluating {name} baseline...")
        results[name] = evaluate_model(env, agent, config, num_episodes, max_steps)

    return results


def main():
    # Parse command line arguments
    parser = argparse.ArgumentParser(description='Evaluate RL-based Edge Computing Offloading')
    parser.add_argument('--model_version', type=str, default='final',
                        help='Model version to evaluate (final or episode number)')
    parser.add_argument('--num_episodes', type=int, default=20,
                        help='Number of evaluation episodes')
    parser.add_argument('--max_steps', type=int, default=500,
                        help='Maximum steps per episode')
    args = parser.parse_args()

    # Load configurations
    config_loader = ConfigLoader()
    config = config_loader.load_all_configs()
    
    # Ensure train config exists
    if 'train' not in config:
        config['train'] = config_loader.load_config('train')
    
    # Add hidden_units to model config for baseline agents
    if 'hidden_units' not in config['model']:
        config['model']['hidden_units'] = 64  # Default value for baseline agents

    # Initialize environment
    env = EdgeComputingEnv(
        num_servers=config['env']['num_servers'],
        num_devices=config['env']['num_devices'],
        computing_capacity=config['env']['computing_capacity'],
        network_bandwidth=config['env']['network_bandwidth'],
        max_tasks=config['env']['max_tasks'],
        task_generator_config=config['env']['task_generator']
    )

    # Initialize agent
    agent = RLAgent(
        state_dim=config['model']['state_dim'],
        action_dim=config['model']['action_dim'],
        num_objectives=config['model']['num_objectives'],
        actor_lr=config['train']['actor_lr'],
        critic_lr=config['train']['critic_lr'],
        gamma=config['train']['gamma'],
        tau=config['train']['tau'],
        buffer_size=100000,
        batch_size=64,
        alpha=0.6,
        beta=0.4
    )

    # Load trained model weights
    model_dir = os.path.join(config['data']['results'], 'models')
    agent.load_models(episode=args.model_version)
    print(f"Loaded model: {args.model_version}")

    # Initialize logger
    logger = EvalLogger(
        result_dir=os.path.join(config['data']['results'], 'evaluation')
    )

    # Evaluate the trained agent
    print(f"\nEvaluating proposed agent for {args.num_episodes} episodes...")
    proposed_results = evaluate_model(env, agent, config, args.num_episodes, args.max_steps)

    # Evaluate baseline agents
    print("\nEvaluating baseline agents...")
    baseline_results = evaluate_baselines(env, config, args.num_episodes, args.max_steps)

    # Combine all results
    all_results = {
        'Proposed': proposed_results,
        **baseline_results
    }

    # Calculate and print summary statistics
    print("\nEvaluation Summary:")
    summary_data = []
    for name, results in all_results.items():
        avg_reward = np.mean(results['rewards'])
        avg_completion = np.mean(results['completion_times'])
        avg_qoe = np.mean(results['qoe_values'])

        summary_data.append([name, avg_reward, avg_completion, avg_qoe])

        print(f"{name}: "
              f"Avg Reward = {avg_reward:.2f}, "
              f"Avg Completion Time = {avg_completion:.2f}ms, "
              f"Avg QoE = {avg_qoe:.4f}")

    # Save summary to CSV
    logger.save_summary(summary_data)

    # Generate comparison plots
    visualizer = Visualizer(logger.figure_dir)
    visualizer.plot_algorithm_comparison(all_results, 'performance_comparison.png')
    
    # Generate detailed episode performance plot for proposed method
    visualizer.plot_multi_episode_performance(proposed_results, metric='qoe_values', save_name='proposed_performance.png')

    # Save detailed results
    logger.save_results(all_results)

    print(f"\nEvaluation results saved to {logger.result_dir}")


if __name__ == "__main__":
    # Set TensorFlow to use GPU memory growth
    gpus = tf.config.experimental.list_physical_devices('GPU')
    if gpus:
        try:
            for gpu in gpus:
                tf.config.experimental.set_memory_growth(gpu, True)
        except RuntimeError as e:
            print(e)

    # Ensure reproducibility
    np.random.seed(42)
    tf.random.set_seed(42)

    main()
import os
import yaml
from collections import defaultdict


class ConfigLoader:
    def __init__(self, config_dir='d:/PAPER/RLEdge/configs'):
        """
        初始化配置加载器

        Args:
            config_dir (str): 配置文件目录路径
        """
        self.config_dir = config_dir
        self.configs = defaultdict(dict)
        self.defaults = {
            'env': {
                'qoe_alpha': 1.0,
                'qoe_beta': 2.0,
                'computing_capacity': 500,
                'num_devices': 200,
                'num_servers': 11,
                'network_bandwidth_mbps': 50,
                'transmission_delay_ms': 10,
                'episode_time_sec': 600,
                'time_step_sec': 0.1,
                'max_tasks': 10000,
                'fixed_task': {
                    'compute_demand_MI': 400,
                    'data_size_KB': 400
                },
                'task_generator': {
                    'mode': 'csv',
                    'arrival_rate_per_device_per_min': 1.0,
                    'min_compute_demand_MI': 100,
                    'max_compute_demand_MI': 500,
                    'min_data_size_KB': 100,
                    'max_data_size_KB': 500,
                    'transmission_ratio': 0.8,
                    'csv_file_path': 'data/raw/task_logs.csv'
                }
            },
            'model': {
                'state_dim': 47,
                'action_dim': 11,
                'state_size': 47,
                'num_actions': 11,
                'num_objectives': 2,
                'hidden_sizes': [32, 32],
                'activation': 'relu',
                'output_activation': 'softmax',
                'actor': {
                    'hidden_layers': [32, 32],
                    'activation': 'relu',
                    'output_activation': 'softmax',
                    'use_beta_distribution': True,
                    'num_objectives': 2,
                    'beta_convolve': True
                },
                'critic': {
                    'hidden_layers': [32, 32],
                    'activation': 'relu',
                    'output_activation': 'linear',
                    'num_critics': 2
                },
                'policy': {
                    'beta_convolve': True,
                'use_priority': True
                },
                'replay_buffer': {
                    'buffer_size': 200000,
                    'batch_size': 256,
                    'alpha': 0.6,
                    'beta_init': 0.4,
                    'beta_final': 1.0
                },
                'target_update': {
                    'smoothing_weight': 0.9,
                    'update_frequency': 2
                },
                'gamma': 0.995
            },
            'training': {
                'num_episodes': 300,
                'max_steps_per_episode': 6000,
                'actor_learning_rate': 0.001,
                'critic_learning_rate': 0.0001,
                'gamma': 0.99,
                'buffer_size': 200000,
                'batch_size': 256,
                'priority_alpha': 0.6,
                'is_beta_init': 0.4,
                'is_beta_final': 1.0,
                'update_interval': 375,
                'target_smoothing_weight': 0.9,
                'target_update_frequency': 2,
                'min_samples_for_training': 1000,
                'update_target_interval': 100,
                'gradient_clip_norm': 1.0,
                'eval_interval': 10,
                'warmup_episodes': 5,
                'warmup_steps': 1000,
                'qoe_alpha': 1.0,
                'qoe_beta': 2.0,
                'priority': {
                    'alpha': 0.6,
                    'beta': 0.4,
                    'epsilon': 0.01
                },
                'gradient_clip': 1.0,
                'weight_decay': 0.0001,
                'console_output_interval': 200,
                'save_interval': 50,
                'log_interval': 10,
                'tensorboard': True,
            },
            'exploration': {
                'epsilon_start': 0.2,
                'epsilon_end': 0.01,
                'epsilon_decay_episodes': 200,
                'epsilon_decay': 0.995,
                'min_epsilon': 0.01,
                'max_epsilon': 1.0,
                'gradient_clip': 1.0,
                'weight_decay': 0.0001,
                'console_output_interval': 200,
                'save_interval': 50,
                'log_interval': 10,
                'tensorboard': True
            },
            'optimizer': {
                'actor_lr': 0.0001,
                'critic_lr': 0.001,
                'weight_decay': 0.0001,
                'clip_grad_norm': 1.0,
                'actor_optimizer_type': 'adam',
                'critic_optimizer_type': 'adam',
                'learning_rate_decay': 0.995,
                'learning_rate_min': 1e-6
            },
            'evaluation': {
                'num_episodes': 10,
                'max_steps_per_episode': 6000,
                'save_results': True,
            },
            'logging': {
                'log_interval': 20,
                'save_model_interval': 100,
                'tensorboard': True,
                'log_level': 'INFO',
                'log_format': '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
                'save_plots': True,
                'plot_interval': 50
            },
            'checkpoint': {
                'save_dir': 'results/checkpoints',
                'load_checkpoint': False,
                'checkpoint_path': ''
            },
            'debug': {
                'verbose': False,
                'save_debug_info': False,
                'debug_interval': 100
            },
            'train': {
                'episodes': 300,
                'max_steps': 6000,
                'warmup_steps': 1000,
                'update_every': 375,
                'save_every': 50,
                'eval_every': 10,
                'early_stopping': True,
                'patience': 100,
                'actor_lr': 0.0001,
                'critic_lr': 0.001,
                'alpha_lr': 0.0001,
                'device': 'cpu',
                'gamma': 0.99,
                'tau': 0.001,
                'buffer_size': 200000,
                'batch_size': 256,
                'priority_alpha': 0.6,
                'max_episodes': 300,
                'update_interval': 375,
                'epsilon': 0.2,
                'epsilon_min': 0.01,
                'epsilon_decay': 0.995,
                'save_interval': 50,
                'qoe_alpha': 1.0,
                'qoe_beta': 2.0
            },
            'data': {
                'results': 'results',
                'models': 'results/models',
                'logs': 'results/logs',
                'plots': 'results/plots'
            }
        }

    def load_config(self, config_type):
        """
        加载指定类型的配置文件

        Args:
            config_type (str): 配置类型 ('env', 'model', 'training')

        Returns:
            dict: 配置字典
        """
        if config_type in self.configs:
            return self.configs[config_type]

        config_path = os.path.join(self.config_dir, f"{config_type}.yaml")

        # 如果配置文件不存在，使用默认值
        if not os.path.exists(config_path):
            print(f"⚠️ 配置文件 {config_path} ")
            self.configs[config_type] = self.defaults[config_type]
            return self.configs[config_type]

        try:
            with open(config_path, 'r', encoding='utf-8') as file:
                config = yaml.safe_load(file)
                # 如果配置有嵌套结构（如training.yaml中的training键），提取内部配置
                if config_type in config:
                    config = config[config_type]
                # 合并默认值
                merged_config = {**self.defaults.get(config_type, {}), **config}
                self.configs[config_type] = merged_config
                return merged_config
        except Exception as e:
            print(f"❌ 加载配置文件 {config_path} 失败: {e}")
            raise

    def load_all_configs(self):
        """
        加载所有配置文件

        Returns:
            dict: 包含所有配置的字典
        """
        return {
            'env': self.load_config('env'),
            'model': self.load_config('model'),
            'training': self.load_config('training'),
            'exploration': self.defaults.get('exploration', {}),  # 直接使用默认exploration配置，不尝试从文件加载
            'data': self.defaults['data']  # 直接使用默认data配置
        }

    def get_config(self, config_type, key, default=None):
        """
        获取特定配置项的值

        Args:
            config_type (str): 配置类型 ('env', 'model', 'training')
            key (str): 配置键名
            default: 默认值 (可选)

        Returns:
            配置值或默认值
        """
        config = self.load_config(config_type)
        return config.get(key, default)

    def update_config(self, config_type, updates):
        """
        更新配置

        Args:
            config_type (str): 配置类型
            updates (dict): 要更新的键值对
        """
        config = self.load_config(config_type)
        config.update(updates)
        self.configs[config_type] = config


# 使用示例
if __name__ == "__main__":
    loader = ConfigLoader()

    # 加载所有配置
    configs = loader.load_all_configs()
    print("环境配置:", configs['env'])
    print("\n模型配置:", configs['model'])
    print("\n训练配置:", configs['training'])

    # 获取特定配置项
    lr_actor = loader.get_config('training', 'learning_rate_actor')
    print(f"\nActor学习率: {lr_actor}")

    # 更新配置
    loader.update_config('training', {'learning_rate_actor': 0.0005})
    updated_lr = loader.get_config('training', 'learning_rate_actor')
    print(f"更新后的Actor学习率: {updated_lr}")
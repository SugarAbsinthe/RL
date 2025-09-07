#!/usr/bin/env python3
# baseline.py - 基线方法实现 (EdgeQoE 和 D3PG)

import numpy as np
import tensorflow as tf
from tensorflow.keras.layers import Dense, Input
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow_probability import distributions as tfd


class EdgeQoEAgent:
    """
    EdgeQoE 基线方法实现（基于双Critic网络架构）
    论文引用: Lu et al. "Edge QoE: Computation Offloading with Deep Reinforcement Learning for Internet of Things"
    """

    def __init__(self, config):
        """
        初始化EdgeQoE智能体

        参数:
            config: 配置文件字典
        """
        self.state_dim = config['model']['state_dim']
        self.action_dim = config['model']['action_dim']
        self.hidden_units = config['model']['hidden_units']
        self.gamma = config['train']['gamma']
        self.tau = config['train']['tau']
        self.critic_lr = config['train']['critic_lr']

        # 创建Actor和Critic网络
        self.actor = self._build_actor()
        self.critic1 = self._build_critic()
        self.critic2 = self._build_critic()
        self.target_critic1 = self._build_critic()
        self.target_critic2 = self._build_critic()

        # 目标网络权重初始化
        self._update_target_networks(tau=1.0)

        # 优化器
        self.critic_optimizer = Adam(learning_rate=self.critic_lr)

        print("EdgeQoE agent initialized")

    def _build_actor(self):
        """构建Actor网络（策略网络）"""
        inputs = Input(shape=(self.state_dim,))
        x = Dense(self.hidden_units, activation='relu')(inputs)
        x = Dense(self.hidden_units, activation='relu')(x)
        outputs = Dense(self.action_dim, activation='softmax')(x)
        return Model(inputs, outputs)

    def _build_critic(self):
        """构建Critic网络（价值网络）"""
        state_input = Input(shape=(self.state_dim,))
        action_input = Input(shape=(self.action_dim,))

        # 状态处理分支
        x_state = Dense(self.hidden_units, activation='relu')(state_input)
        x_state = Dense(self.hidden_units, activation='relu')(x_state)

        # 动作处理分支
        x_action = Dense(self.hidden_units, activation='relu')(action_input)
        x_action = Dense(self.hidden_units, activation='relu')(x_action)

        # 合并状态和动作信息
        concat = tf.keras.layers.concatenate([x_state, x_action])
        x = Dense(self.hidden_units, activation='relu')(concat)
        outputs = Dense(1)(x)  # 输出Q值

        return Model([state_input, action_input], outputs)

    def select_action(self, state, exploration=False):
        """
        根据状态选择动作

        参数:
            state: 当前环境状态
            exploration: 是否启用探索模式

        返回:
            选择的动作
        """
        state = np.expand_dims(state, axis=0)
        action_probs = self.actor.predict(state)[0]

        if exploration:
            # 探索模式：根据概率分布随机采样
            action = np.random.choice(self.action_dim, p=action_probs)
        else:
            # 利用模式：选择概率最高的动作
            action = np.argmax(action_probs)

        return action

    def _update_target_networks(self, tau):
        """软更新目标网络权重"""
        # 更新第一个Critic目标网络
        new_weights = []
        for t, s in zip(self.target_critic1.get_weights(), self.critic1.get_weights()):
            new_weights.append(tau * s + (1 - tau) * t)
        self.target_critic1.set_weights(new_weights)

        # 更新第二个Critic目标网络
        new_weights = []
        for t, s in zip(self.target_critic2.get_weights(), self.critic2.get_weights()):
            new_weights.append(tau * s + (1 - tau) * t)
        self.target_critic2.set_weights(new_weights)

    def update(self, states, actions, rewards, next_states, dones):
        """
        使用经验更新网络（简化实现）

        参数:
            states: 状态数组
            actions: 动作数组
            rewards: 奖励数组
            next_states: 下一个状态数组
            dones: 结束标志数组
        """
        # 将动作转换为one-hot编码
        actions_onehot = tf.one_hot(actions, self.action_dim)

        with tf.GradientTape() as tape:
            # 计算目标Q值
            next_action_probs = self.actor(next_states)
            next_actions = tf.argmax(next_action_probs, axis=1)
            next_actions_onehot = tf.one_hot(next_actions, self.action_dim)

            # 使用目标网络计算下一个状态的Q值
            target_q1 = self.target_critic1([next_states, next_actions_onehot])
            target_q2 = self.target_critic2([next_states, next_actions_onehot])
            target_q = tf.minimum(target_q1, target_q2)  # 双Q学习策略
            target_q = rewards + self.gamma * (1 - dones) * target_q

            # 计算当前Q值
            current_q1 = self.critic1([states, actions_onehot])
            current_q2 = self.critic2([states, actions_onehot])

            # 计算Critic损失
            critic_loss = tf.keras.losses.MSE(target_q, current_q1) + \
                          tf.keras.losses.MSE(target_q, current_q2)

        # 应用梯度
        critic_grads = tape.gradient(critic_loss, self.critic1.trainable_variables +
                                     self.critic2.trainable_variables)
        self.critic_optimizer.apply_gradients(zip(critic_grads, self.critic1.trainable_variables +
                                                  self.critic2.trainable_variables))

        # 软更新目标网络
        self._update_target_networks(self.tau)

        return critic_loss.numpy()

    def save_models(self, save_dir, episode):
        """保存模型权重"""
        self.actor.save_weights(f"{save_dir}/edgeqoe_actor_{episode}.h5")
        self.critic1.save_weights(f"{save_dir}/edgeqoe_critic1_{episode}.h5")
        self.critic2.save_weights(f"{save_dir}/edgeqoe_critic2_{episode}.h5")
        print(f"EdgeQoE models saved for episode {episode}")

    def load_models(self, load_dir, episode):
        """加载模型权重"""
        self.actor.load_weights(f"{load_dir}/edgeqoe_actor_{episode}.h5")
        self.critic1.load_weights(f"{load_dir}/edgeqoe_critic1_{episode}.h5")
        self.critic2.load_weights(f"{load_dir}/edgeqoe_critic2_{episode}.h5")
        print(f"EdgeQoE models loaded for episode {episode}")


class D3PGAgent:
    """
    D3PG 基线方法实现（基于Dirichlet分布）
    论文引用: Ale et al. "D3PG: Dirichlet DDPG for Task Partitioning and Offloading with Constrained Hybrid Action Space"
    """

    def __init__(self, config):
        """
        初始化D3PG智能体

        参数:
            config: 配置文件字典
        """
        self.state_dim = config['model']['state_dim']
        self.action_dim = config['model']['action_dim']
        self.hidden_units = config['model']['hidden_units']
        self.actor_lr = config['train']['actor_lr']
        self.critic_lr = config['train']['critic_lr']
        self.gamma = config['train']['gamma']
        self.tau = config['train']['tau']

        # 创建Actor和Critic网络
        self.actor = self._build_actor()
        self.critic = self._build_critic()
        self.target_actor = self._build_actor()
        self.target_critic = self._build_critic()

        # 目标网络权重初始化
        self._update_target_networks(tau=1.0)

        # 优化器
        self.actor_optimizer = Adam(learning_rate=self.actor_lr)
        self.critic_optimizer = Adam(learning_rate=self.critic_lr)

        print("D3PG agent initialized")

    def _build_actor(self):
        """构建Actor网络（输出Dirichlet分布参数）"""
        inputs = Input(shape=(self.state_dim,))
        x = Dense(self.hidden_units, activation='relu')(inputs)
        x = Dense(self.hidden_units, activation='relu')(x)

        # 输出Dirichlet分布的浓度参数（必须大于0）
        outputs = Dense(self.action_dim, activation='softplus')(x) + 1e-6

        return Model(inputs, outputs)

    def _build_critic(self):
        """构建Critic网络（价值网络）"""
        state_input = Input(shape=(self.state_dim,))
        action_input = Input(shape=(self.action_dim,))

        # 状态处理分支
        x_state = Dense(self.hidden_units, activation='relu')(state_input)
        x_state = Dense(self.hidden_units, activation='relu')(x_state)

        # 动作处理分支
        x_action = Dense(self.hidden_units, activation='relu')(action_input)
        x_action = Dense(self.hidden_units, activation='relu')(x_action)

        # 合并状态和动作信息
        concat = tf.keras.layers.concatenate([x_state, x_action])
        x = Dense(self.hidden_units, activation='relu')(concat)
        outputs = Dense(1)(x)  # 输出Q值

        return Model([state_input, action_input], outputs)

    def select_action(self, state, exploration=False):
        """
        根据状态选择动作

        参数:
            state: 当前环境状态
            exploration: 是否启用探索模式

        返回:
            选择的动作
        """
        state = np.expand_dims(state, axis=0)

        # 获取Dirichlet分布参数
        alpha = self.actor.predict(state)[0]

        if exploration:
            # 探索模式：从Dirichlet分布采样
            dist = tfd.Dirichlet(alpha)
            action_probs = dist.sample()
            action = np.random.choice(self.action_dim, p=action_probs.numpy())
        else:
            # 利用模式：使用期望值作为概率分布
            action_probs = alpha / np.sum(alpha)
            action = np.argmax(action_probs)

        return action

    def _update_target_networks(self, tau):
        """软更新目标网络权重"""
        # 更新Actor目标网络
        new_weights = []
        for t, s in zip(self.target_actor.get_weights(), self.actor.get_weights()):
            new_weights.append(tau * s + (1 - tau) * t)
        self.target_actor.set_weights(new_weights)
        
        # 更新Critic目标网络
        new_weights = []
        for t, s in zip(self.target_critic.get_weights(), self.critic.get_weights()):
            new_weights.append(tau * s + (1 - tau) * t)
        self.target_critic.set_weights(new_weights)

    def update(self, states, actions, rewards, next_states, dones):
        """
        使用经验更新网络（DDPG算法实现）

        参数:
            states: 状态数组
            actions: 动作数组
            rewards: 奖励数组
            next_states: 下一个状态数组
            dones: 结束标志数组
        """
        states = tf.convert_to_tensor(states, dtype=tf.float32)
        next_states = tf.convert_to_tensor(next_states, dtype=tf.float32)
        actions = tf.convert_to_tensor(actions, dtype=tf.int32)
        rewards = tf.convert_to_tensor(rewards, dtype=tf.float32)
        dones = tf.convert_to_tensor(dones, dtype=tf.float32)
        
        # 将动作转换为one-hot编码
        actions_onehot = tf.one_hot(actions, self.action_dim)
        
        # 1. 更新Critic网络
        with tf.GradientTape() as tape:
            # 计算目标Q值
            next_alpha = self.target_actor(next_states)
            next_dist = tfd.Dirichlet(next_alpha)
            next_action_probs = next_dist.sample()
            
            target_q = self.target_critic([next_states, next_action_probs])
            target_q = rewards + self.gamma * (1 - dones) * target_q
            
            # 计算当前Q值
            current_q = self.critic([states, actions_onehot])
            
            # 计算Critic损失
            critic_loss = tf.keras.losses.MSE(target_q, current_q)
        
        # 应用Critic梯度
        critic_grads = tape.gradient(critic_loss, self.critic.trainable_variables)
        self.critic_optimizer.apply_gradients(zip(critic_grads, self.critic.trainable_variables))
        
        # 2. 更新Actor网络
        with tf.GradientTape() as tape:
            # 从Dirichlet分布采样动作概率
            alpha = self.actor(states)
            dist = tfd.Dirichlet(alpha)
            action_probs = dist.sample()
            
            # 计算Actor损失（最大化Q值）
            actor_loss = -tf.reduce_mean(self.critic([states, action_probs]))
        
        # 应用Actor梯度
        actor_grads = tape.gradient(actor_loss, self.actor.trainable_variables)
        self.actor_optimizer.apply_gradients(zip(actor_grads, self.actor.trainable_variables))
        
        # 3. 软更新目标网络
        self._update_target_networks(self.tau)
        
        return {
            'critic_loss': critic_loss.numpy(),
            'actor_loss': actor_loss.numpy()
        }

    def save_models(self, save_dir, episode):
        """保存模型权重"""
        self.actor.save_weights(f"{save_dir}/d3pg_actor_{episode}.h5")
        self.critic.save_weights(f"{save_dir}/d3pg_critic_{episode}.h5")
        print(f"D3PG models saved for episode {episode}")

    def load_models(self, load_dir, episode):
        """加载模型权重"""
        self.actor.load_weights(f"{load_dir}/d3pg_actor_{episode}.h5")
        self.critic.load_weights(f"{load_dir}/d3pg_critic_{episode}.h5")
        print(f"D3PG models loaded for episode {episode}")


# 基线方法工厂函数
def get_baseline_agent(name, config):
    """
    获取指定名称的基线智能体

    参数:
        name: 基线方法名称 ('EdgeQoE' 或 'D3PG')
        config: 配置字典

    返回:
        初始化后的基线智能体实例
    """
    if name == 'EdgeQoE':
        return EdgeQoEAgent(config)
    elif name == 'D3PG':
        return D3PGAgent(config)
    else:
        raise ValueError(f"Unknown baseline agent: {name}")


if __name__ == "__main__":
    # 测试基线智能体
    from utils.config_loader import load_configs

    # 加载配置
    config = load_configs(
        env_config='/d:/Paper/configs/env.yaml',
        model_config='/d:/Paper/configs/model.yaml',
        train_config='/d:/Paper/configs/training.yaml'
    )

    # 创建EdgeQoE智能体
    edgeqoe_agent = EdgeQoEAgent(config)

    # 创建D3PG智能体
    d3pg_agent = D3PGAgent(config)

    # 测试动作选择
    test_state = np.random.randn(config['model']['state_dim'])
    print("Test state:", test_state)

    edgeqoe_action = edgeqoe_agent.select_action(test_state)
    d3pg_action = d3pg_agent.select_action(test_state)

    print(f"EdgeQoE selected action: {edgeqoe_action}")
    print(f"D3PG selected action: {d3pg_action}")
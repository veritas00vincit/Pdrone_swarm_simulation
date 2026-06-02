import numpy as np
import torch

class ReplayBuffer:
    def __init__(self, obs_dim, action_dim, global_obs_dim, buffer_size,
                 batch_size=32768, gamma=0.99, gae_lambda=0.95):
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.global_obs_dim = global_obs_dim
        self.buffer_size = buffer_size
        self.batch_size = batch_size
        self.gamma = gamma
        self.gae_lambda = gae_lambda

        # 基础字段
        self.obs = np.zeros((buffer_size, obs_dim), dtype=np.float32)
        self.actions = np.zeros((buffer_size, action_dim), dtype=np.float32)
        self.rewards = np.zeros((buffer_size,), dtype=np.float32)
        self.dones = np.zeros((buffer_size,), dtype=np.float32)
        self.values = np.zeros((buffer_size,), dtype=np.float32)      # 当前步该智能体的价值
        self.log_probs = np.zeros((buffer_size,), dtype=np.float32)
        self.z = np.zeros((buffer_size, action_dim), dtype=np.float32)
        self.global_obs = np.zeros((buffer_size, global_obs_dim), dtype=np.float32)

        # 新增字段
        self.agent_indices = np.zeros((buffer_size,), dtype=np.int64)  # 智能体索引
        self.next_values = np.zeros((buffer_size,), dtype=np.float32)  # 下一步价值（用于GAE）

        self.pos = 0
        self.size = 0

    def add(self, obs, action, reward, done, value, log_prob, z, global_obs,
            agent_idx, next_value):
        """添加单步数据"""
        self.obs[self.pos] = obs
        self.actions[self.pos] = action
        self.rewards[self.pos] = reward
        self.dones[self.pos] = done
        self.values[self.pos] = value
        self.log_probs[self.pos] = log_prob
        self.z[self.pos] = z
        self.global_obs[self.pos] = global_obs
        self.agent_indices[self.pos] = agent_idx
        self.next_values[self.pos] = next_value  # 如果done，next_value应为0

        self.pos = (self.pos + 1) % self.buffer_size
        self.size = min(self.size + 1, self.buffer_size)

    def get_data(self):
        """
        计算GAE并返回训练数据。
        不再需要外部传入 last_value，因为每个样本的 next_value 已存储。
        """
        advantages = np.zeros_like(self.rewards)
        last_advantage = 0.0

        for t in reversed(range(self.size)):
            # 使用存储的 next_value
            next_val = self.next_values[t]
            delta = self.rewards[t] + self.gamma * next_val * (1 - self.dones[t]) - self.values[t]
            last_advantage = delta + self.gamma * self.gae_lambda * (1 - self.dones[t]) * last_advantage
            advantages[t] = last_advantage

        returns = advantages + self.values

        # 标准化
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        returns = (returns - returns.mean()) / (returns.std() + 1e-8)

        data = {
            "obs": torch.tensor(self.obs[:self.size], dtype=torch.float32),
            "actions": torch.tensor(self.actions[:self.size], dtype=torch.float32),
            "advantages": torch.tensor(advantages[:self.size], dtype=torch.float32),
            "returns": torch.tensor(returns[:self.size], dtype=torch.float32),
            "log_probs": torch.tensor(self.log_probs[:self.size], dtype=torch.float32),
            "z": torch.tensor(self.z[:self.size], dtype=torch.float32),
            "global_obs": torch.tensor(self.global_obs[:self.size], dtype=torch.float32),
            "agent_indices": torch.tensor(self.agent_indices[:self.size], dtype=torch.long)
        }

        self.pos = 0
        self.size = 0
        return data
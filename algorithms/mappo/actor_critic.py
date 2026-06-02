import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal

class Actor(nn.Module):
    def __init__(self, obs_dim, action_dim, hidden_dim=64, action_scale=2.0):
        super().__init__()
        self.action_scale = action_scale
        self.fc1 = nn.Linear(obs_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.mean_head = nn.Linear(hidden_dim, action_dim)
        nn.init.constant_(self.mean_head.weight, 0.0)
        nn.init.constant_(self.mean_head.bias, 0.0)
        self.log_std = nn.Parameter(torch.ones(action_dim) * 0.5)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        mean = self.mean_head(x)
        mean = torch.clamp(mean, -self.action_scale, self.action_scale)
        return mean

    def get_distribution(self, x):
        mean = self.forward(x)
        std = torch.exp(self.log_std)
        return Normal(mean, std)

    def sample(self, x):
        dist = self.get_distribution(x)
        z = dist.sample()
        action = torch.clamp(z, -self.action_scale, self.action_scale)
        log_prob = dist.log_prob(z).sum(-1)
        return action, log_prob, z


class CentralizedCritic(nn.Module):
    def __init__(self, obs_dim, num_drones, hidden_dim=256):
        super().__init__()
        self.num_drones = num_drones
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, num_drones)   # 输出每个无人机的价值
        )
    def forward(self, x):
        return self.net(x)  # (batch, num_drones)
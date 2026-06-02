import torch
import torch.optim as optim
import numpy as np
from tqdm import tqdm
from .actor_critic import Actor, CentralizedCritic
from .buffer import ReplayBuffer
from config import SIM_CONFIG, MAPPO_CONFIG
import torch.nn.functional as F

class MAPPOTrainer:
    def __init__(self, obs_dim=36, action_dim=2, num_drones=None):
        if num_drones is None:
            num_drones = SIM_CONFIG["num_drones"]
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.num_drones = num_drones
        self.global_obs_dim = num_drones * obs_dim
        self.device = SIM_CONFIG["device"]

        print(f"使用设备：{self.device}")
        print(f"CUDA可用：{torch.cuda.is_available()}")
        if torch.cuda.is_available():
            print(f"当前GPU：{torch.cuda.get_device_name(0)}")

        # 网络
        self.actor = Actor(obs_dim, action_dim, MAPPO_CONFIG["hidden_dim"]).to(self.device)
        self.critic = CentralizedCritic(self.global_obs_dim, num_drones,
                                        MAPPO_CONFIG["hidden_dim"]).to(self.device)

        # 优化器
        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=MAPPO_CONFIG["lr"], eps=1e-5)
        self.critic_optimizer = optim.Adam(self.critic.parameters(), lr=MAPPO_CONFIG["lr"], eps=1e-5)

        # 缓冲区
        self.buffer = ReplayBuffer(obs_dim, action_dim, self.global_obs_dim,
                                   MAPPO_CONFIG["buffer_size"])

        # 超参数
        self.gamma = MAPPO_CONFIG["gamma"]
        self.gae_lambda = MAPPO_CONFIG["gae_lambda"]
        self.clip_param = MAPPO_CONFIG["clip_param"]
        self.value_clip = MAPPO_CONFIG.get("value_clip", 0.2)
        self.update_epochs = MAPPO_CONFIG["update_epochs"]
        self.num_minibatches = MAPPO_CONFIG["num_minibatches"]
        self.entropy_coef = MAPPO_CONFIG.get("entropy_coef", 0.05)

    def get_action(self, obs, deterministic=False):
        obs = torch.tensor(obs, dtype=torch.float32).to(self.device)
        with torch.no_grad():
            if deterministic:
                action = self.actor(obs)
            else:
                action, _, _ = self.actor.sample(obs)
        return action.cpu().numpy()

    def train(self, env, total_timesteps=MAPPO_CONFIG["total_timesteps"]):
        print(f"开始训练MAPPO，总步数：{total_timesteps}")
        global_step = 0
        pbar = tqdm(total=total_timesteps)

        from environment import env as create_env
        num_envs = 3
        envs = [create_env(scenario="scenario1", scenario_param=3) for _ in range(num_envs)]

        while global_step < total_timesteps:
            # 重置所有环境
            obs_list = []
            for e in envs:
                obs, _ = e.reset()
                obs_list.append(obs)

            episode_rewards = [0.0 for _ in range(num_envs)]
            env_dones = [False for _ in range(num_envs)]

            for step in range(SIM_CONFIG["total_steps"]):
                # 1. 收集当前所有未结束环境的观测
                all_obs = []
                env_agent_map = []   # (env_idx, agent_id, tensor_idx)
                for env_idx, obs in enumerate(obs_list):
                    if not env_dones[env_idx]:
                        for agent_id in obs:
                            tensor_idx = len(all_obs)
                            all_obs.append(obs[agent_id])
                            env_agent_map.append((env_idx, agent_id, tensor_idx))

                if not all_obs:
                    break

                # 2. Actor 推理
                obs_tensor = torch.tensor(all_obs, dtype=torch.float32).to(self.device)
                with torch.no_grad():
                    actions_tensor, log_probs_tensor, z_tensor = self.actor.sample(obs_tensor)

                # 3. 分发动作
                all_actions = [{} for _ in range(num_envs)]
                for env_idx, agent_id, tensor_idx in env_agent_map:
                    all_actions[env_idx][agent_id] = actions_tensor[tensor_idx].cpu().numpy()

                # 4. 环境步进，获取下一观测、奖励、终止标志、全局观测
                next_obs_list = [{} for _ in range(num_envs)]
                all_rewards = [{} for _ in range(num_envs)]
                all_truncations = [{} for _ in range(num_envs)]
                global_obs_current = [None] * num_envs   # 当前步的全局观测

                for env_idx in range(num_envs):
                    if not env_dones[env_idx]:
                        next_obs, rewards, terminations, truncations, _ = envs[env_idx].step(
                            all_actions[env_idx])
                        next_obs_list[env_idx] = next_obs
                        all_rewards[env_idx] = rewards
                        all_truncations[env_idx] = truncations
                        episode_rewards[env_idx] += sum(rewards.values())
                        if any(truncations.values()):
                            env_dones[env_idx] = True
                        # 获取当前步的全局观测（step后已生成）
                        global_obs_current[env_idx] = envs[env_idx].get_global_obs()

                # 5. 计算当前步所有未结束环境的价值（Critic）
                valid_envs = [i for i in range(num_envs) if not env_dones[i] and global_obs_current[i] is not None]
                values_matrix = np.zeros((num_envs, self.num_drones))
                if valid_envs:
                    global_batch = [global_obs_current[i] for i in valid_envs]
                    global_tensor = torch.tensor(np.array(global_batch), dtype=torch.float32).to(self.device)
                    with torch.no_grad():
                        all_values = self.critic(global_tensor)  # (valid_envs, num_drones)
                    for idx, env_idx in enumerate(valid_envs):
                        values_matrix[env_idx] = all_values[idx].cpu().numpy()

                # 6. 计算下一步的全局观测和价值（用于存储 next_value）
                #    需要先为下一步生成全局观测，再计算价值
                global_obs_next = [None] * num_envs
                for env_idx in range(num_envs):
                    if not env_dones[env_idx]:
                        # 从 next_obs_list 构造下一步的全局观测
                        next_obs_env = next_obs_list[env_idx]
                        global_list = []
                        for i in range(self.num_drones):
                            agent_key = f"drone_{i}"
                            if agent_key in next_obs_env:
                                global_list.append(next_obs_env[agent_key])
                            else:
                                # 如果无人机已损坏（或下一环境未提供），填零
                                global_list.append(np.zeros(self.obs_dim))
                        global_obs_next[env_idx] = np.concatenate(global_list)
                    else:
                        global_obs_next[env_idx] = None

                # 计算下一步的价值
                valid_envs_next = [i for i in range(num_envs) if not env_dones[i] and global_obs_next[i] is not None]
                next_values_matrix = np.zeros((num_envs, self.num_drones))
                if valid_envs_next:
                    global_batch_next = [global_obs_next[i] for i in valid_envs_next]
                    global_tensor_next = torch.tensor(np.array(global_batch_next), dtype=torch.float32).to(self.device)
                    with torch.no_grad():
                        all_values_next = self.critic(global_tensor_next)
                    for idx, env_idx in enumerate(valid_envs_next):
                        next_values_matrix[env_idx] = all_values_next[idx].cpu().numpy()

                # 7. 存储经验到 buffer
                for env_idx, agent_id, tensor_idx in env_agent_map:
                    if not env_dones[env_idx]:
                        drone_idx = int(agent_id.split('_')[1])
                        # 当前步价值
                        value = values_matrix[env_idx, drone_idx]
                        # 下一步价值（如果 done 则取 0）
                        done = all_truncations[env_idx][agent_id]  # bool
                        next_val = 0.0 if done else next_values_matrix[env_idx, drone_idx]

                        self.buffer.add(
                            obs=obs_list[env_idx][agent_id],
                            action=all_actions[env_idx][agent_id],
                            reward=all_rewards[env_idx][agent_id],
                            done=done,
                            value=value,
                            log_prob=log_probs_tensor[tensor_idx].item(),
                            z=z_tensor[tensor_idx].cpu().numpy(),
                            global_obs=global_obs_current[env_idx],
                            agent_idx=drone_idx,
                            next_value=next_val
                        )

                # 8. 更新状态
                obs_list = next_obs_list
                global_step += len(env_agent_map)
                pbar.update(len(env_agent_map))

                # 9. 模型更新
                if self.buffer.size >= 8192:
                    self.update()

                if global_step >= total_timesteps:
                    break

            # 打印每轮平均奖励
            valid_rewards = [r for r in episode_rewards if r != 0]
            if valid_rewards:
                avg_reward_per_step = np.mean(valid_rewards) / 500 / 30
                pbar.set_postfix({"avg_reward": f"{avg_reward_per_step:.2f}"})
                print(f"\n[DEBUG Train] 本轮每步平均奖励: {avg_reward_per_step:.2f}")

        torch.save(self.actor.state_dict(), "results/mappo_actor.pth")
        print("训练完成，模型已保存到 results/mappo_actor.pth")

    def update(self):
        data = self.buffer.get_data()  # 不再需要传入 last_value

        obs = data["obs"].to(self.device)
        actions = data["actions"].to(self.device)
        advantages = data["advantages"].to(self.device)
        returns = data["returns"].to(self.device)
        old_log_probs = data["log_probs"].to(self.device)
        z = data["z"].to(self.device)
        global_obs = data["global_obs"].to(self.device)
        agent_indices = data["agent_indices"].to(self.device)

        for _ in range(self.update_epochs):
            indices = torch.randperm(len(obs))
            minibatch_size = len(obs) // self.num_minibatches

            for start in range(0, len(obs), minibatch_size):
                end = start + minibatch_size
                batch_indices = indices[start:end]

                # ---- Actor 更新 ----
                new_dist = self.actor.get_distribution(obs[batch_indices])
                new_log_probs = new_dist.log_prob(z[batch_indices]).sum(-1)
                # tanh 修正
                # new_log_probs -= torch.log(1 - torch.tanh(z[batch_indices]) ** 2 + 1e-6).sum(-1)

                ratio = torch.exp(new_log_probs - old_log_probs[batch_indices])
                surr1 = ratio * advantages[batch_indices]
                surr2 = torch.clamp(ratio, 1 - self.clip_param, 1 + self.clip_param) * advantages[batch_indices]
                entropy = new_dist.entropy().mean()
                actor_loss = -torch.min(surr1, surr2).mean() - self.entropy_coef * entropy

                # ---- Critic 更新 ----
                # 获取 Critic 输出 (batch, num_drones)
                all_values = self.critic(global_obs[batch_indices])
                # 提取对应智能体的价值
                new_values = all_values[range(len(batch_indices)), agent_indices[batch_indices]]

                # 价值裁剪
                old_values = self.critic(global_obs[batch_indices]).detach()[range(len(batch_indices)), agent_indices[batch_indices]]
                value_pred_clipped = old_values + (new_values - old_values).clamp(-self.value_clip, self.value_clip)
                critic_loss_unclipped = F.mse_loss(new_values, returns[batch_indices])
                critic_loss_clipped = F.mse_loss(value_pred_clipped, returns[batch_indices])
                critic_loss = 0.5 * (critic_loss_unclipped + critic_loss_clipped)

                # ---- 梯度更新 ----
                self.actor_optimizer.zero_grad()
                actor_loss.backward()
                torch.nn.utils.clip_grad_norm_(self.actor.parameters(), 0.5)
                self.actor_optimizer.step()

                self.critic_optimizer.zero_grad()
                critic_loss.backward()
                torch.nn.utils.clip_grad_norm_(self.critic.parameters(), 0.5)
                self.critic_optimizer.step()

    def load_model(self, path="results/mappo_actor.pth"):
        self.actor.load_state_dict(torch.load(path, map_location=self.device))
        self.actor.eval()
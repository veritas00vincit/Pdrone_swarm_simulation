import numpy as np
from pettingzoo import ParallelEnv
from pettingzoo.utils import wrappers
from drone import Drone
from utils import update_communication_topology
from config import SIM_CONFIG, FORMATION_CONFIG, SCENARIO_CONFIG, DEBUG
import numpy as np
import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
import matplotlib.animation as animation
from matplotlib.patches import Circle
import matplotlib.animation as animation


def env(**kwargs):
    return DroneSwarmEnv(**kwargs)


class DroneSwarmEnv(ParallelEnv):
    metadata = {"render_modes": ["human", "rgb_array"], "name": "drone_swarm_v0"}

    def __init__(self, scenario="scenario1", scenario_param=3, render_mode=None):
        self.num_drones = SIM_CONFIG["num_drones"]
        self.possible_agents = [f"drone_{i}" for i in range(self.num_drones)]
        self.agents = self.possible_agents[:]
        self.scenario = scenario
        self.scenario_param = scenario_param
        self.drones = []
        self.current_step = 0
        self.render_mode = render_mode
        self.fig = None
        self.ax = None
        self.drone_scatter = None
        self.target_scatter = None
        self.comm_lines = []
        self.info_text = None
        # 预生成目标位置
        from algorithms.consensus import ConsensusController
        self.target_positions = ConsensusController().target_positions

        if DEBUG:
            print(f"[DEBUG Env] 目标位置形状: {self.target_positions.shape}")
            print(f"[DEBUG Env] 第一个目标位置: {self.target_positions[0]}")

    def reset(self, seed=None, options=None):
        if seed is not None:
            np.random.seed(seed)
        self.agents = self.possible_agents[:]
        # 初始化无人机时传入目标位置
        self.drones = [Drone(i, target_pos=self.target_positions[i % 30]) for i in range(self.num_drones)]
        self.current_step = 0
        # 初始化通信拓扑
        update_communication_topology(self.drones)
        # 返回观测
        observations = {}
        for i, agent in enumerate(self.agents):
            observations[agent] = self.drones[i].get_observation()
        if DEBUG:
            print(f"\n[DEBUG Env] 环境重置完成，步数: {self.current_step}")
        return observations, {}

    def step(self, actions):
        self.current_step += 1
        for i, agent in enumerate(self.agents):
            if self.drones[i].alive:
                self.drones[i].step(actions[agent])
        self._apply_scenario_logic()
        interference_factor = self._get_interference_factor()
        update_communication_topology(self.drones, interference_factor)
        rewards = self._calculate_rewards()
        terminations = {agent: False for agent in self.agents}
        truncations = {agent: self.current_step >= SIM_CONFIG["total_steps"] for agent in self.agents}

        observations = {}
        for i, agent in enumerate(self.agents):
            observations[agent] = self.drones[i].get_observation() if self.drones[i].alive else np.zeros(36)

        # 生成全局观测：拼接所有无人机的局部观测（损坏的填零）
        global_obs_list = []
        for i in range(self.num_drones):
            if self.drones[i].alive:
                global_obs_list.append(observations[f"drone_{i}"])
            else:
                global_obs_list.append(np.zeros(36))
        self.latest_global_obs = np.concatenate(global_obs_list)   # (num_drones*36,)

        return observations, rewards, terminations, truncations, {}

    def get_global_obs(self):
        return self.latest_global_obs

    def _apply_scenario_logic(self):
        """应用不同场景的逻辑"""
        if self.scenario == "scenario2":  # 节点损毁场景
            damage_times = SCENARIO_CONFIG["scenario2"]["damage_times"]
            damage_rate = self.scenario_param
            if self.current_step in damage_times:
                # 随机损毁指定比例的无人机
                num_damage = int(self.num_drones * damage_rate / 3)
                alive_indices = [i for i in range(self.num_drones) if self.drones[i].alive]
                if len(alive_indices) >= num_damage:
                    damage_indices = np.random.choice(alive_indices, num_damage, replace=False)
                    for idx in damage_indices:
                        self.drones[idx].alive = False
                    print(f"[DEBUG Scenario] 第{self.current_step}步，损毁了{num_damage}架无人机")

    def _get_interference_factor(self):
        """获取当前干扰因子"""
        if self.scenario == "scenario3":  # 电磁干扰场景
            return self.scenario_param
        return 1.0

    def render(self):
        if self.render_mode is None:
            return
        if self.fig is None:
            # 初始化画布
            plt.ion()  # 开启交互模式
            self.fig, self.ax = plt.subplots(figsize=(10, 10), dpi=100)
            self.ax.set_xlim(0, SIM_CONFIG["world_size"])
            self.ax.set_ylim(0, SIM_CONFIG["world_size"])
            self.ax.set_aspect('equal')
            self.ax.set_title('无人机集群编队控制仿真', fontsize=16)
            self.ax.set_xlabel('X坐标 (米)', fontsize=12)
            self.ax.set_ylabel('Y坐标 (米)', fontsize=12)
            self.ax.grid(True, alpha=0.3)
            # 绘制世界边界
            self.ax.add_patch(Circle((500, 500), 500, color='lightgray', alpha=0.1))
            # 绘制目标队形
            self.target_scatter = self.ax.scatter(
                self.target_positions[:, 0], self.target_positions[:, 1],
                color='green', marker='x', s=100, linewidth=2, label='目标位置'
            )
            # 初始化无人机散点
            self.drone_scatter = self.ax.scatter([], [], c=[], s=80, edgecolors='black', label='无人机')
            # 初始化信息文本
            self.info_text = self.ax.text(
                0.02, 0.98, '', transform=self.ax.transAxes,
                bbox=dict(facecolor='white', alpha=0.8),
                verticalalignment='top', fontsize=10
            )
            self.ax.legend(loc='upper right', fontsize=12)
        # 更新无人机位置和颜色
        alive_positions = []
        alive_colors = []
        for drone in self.drones:
            if drone.alive:
                alive_positions.append(drone.pos)
                alive_colors.append('blue')
            else:
                alive_positions.append(drone.pos)
                alive_colors.append('red')
        if alive_positions:
            alive_positions = np.array(alive_positions)
            self.drone_scatter.set_offsets(alive_positions)
            self.drone_scatter.set_color(alive_colors)
        # 更新通信拓扑连线
        for line in self.comm_lines:
            line.remove()
        self.comm_lines = []
        for drone in self.drones:
            if drone.alive:
                for neighbor in drone.neighbors:
                    if neighbor.alive and drone.id < neighbor.id:  # 避免重复绘制
                        line, = self.ax.plot(
                            [drone.pos[0], neighbor.pos[0]],
                            [drone.pos[1], neighbor.pos[1]],
                            color='gray', alpha=0.3, linewidth=1
                        )
                        self.comm_lines.append(line)
        # 更新信息文本
        from utils import calculate_metrics
        adj_matrix = update_communication_topology(self.drones, self._get_interference_factor())
        metrics = calculate_metrics(self.drones, self.target_positions, adj_matrix)
        info = (
            f"当前时间: {(self.current_step/2) * SIM_CONFIG['dt']:.1f}秒\n"
            f"存活无人机: {sum(d.alive for d in self.drones)}/{self.num_drones}\n"
            f"队形误差: {metrics['formation_error']:.2f}米\n"
            f"网络连通度: {metrics['connectivity'] * 100:.0f}%\n"
            f"场景: {self.scenario} (参数={self.scenario_param})"
        )
        self.info_text.set_text(info)
        # 刷新画布
        self.fig.canvas.draw()
        self.fig.canvas.flush_events()
        if self.render_mode == "rgb_array":
            # 返回RGB数组用于保存视频
            return np.array(self.fig.canvas.buffer_rgba())[:, :, :3]

    def close(self):
        if self.fig is not None:
            plt.close(self.fig)
            self.fig = None
            self.ax = None
            self.drone_scatter = None
            self.target_scatter = None
            self.comm_lines = []
            self.info_text = None
            plt.ioff()

    def _calculate_rewards(self):
        """三层递阶密集奖励：个体目标层 + 速度阻尼层 + 邻居一致性层"""
        rewards = {}
        for i, agent in enumerate(self.agents):
            drone = self.drones[i]
            if not drone.alive:
                rewards[agent] = -10.0
                continue
            # 第一层：个体目标层（势能奖励）
            pos_error = np.linalg.norm(drone.pos - drone.target_pos)
            reward_goal = -0.1 * pos_error
            # 第二层：速度阻尼层（抑制无谓振荡）
            vel_norm = np.linalg.norm(drone.vel)
            reward_vel = -0.05 * vel_norm
            # 第三层：邻居一致性层（继承二阶一致性先验）
            reward_cons = 0.0
            for neighbor in drone.neighbors:
                if not neighbor.alive:
                    continue
                # 期望相对位置 = 目标队形中两机的坐标差
                desired_rel_pos = self.target_positions[neighbor.id % 30] - drone.target_pos
                # 实际相对位置
                actual_rel_pos = neighbor.pos - drone.pos
                # 相对位置偏差（位置一致性）
                pos_dev = np.linalg.norm(actual_rel_pos - desired_rel_pos)
                # 速度偏差（速度一致性）
                vel_dev = np.linalg.norm(neighbor.vel - drone.vel)
                # λ3 = λ4 = 0.02，将位置和速度一致性误差转化为惩罚
                reward_cons += -0.02 * pos_dev - 0.02 * vel_dev
            # 总奖励 = 三层加权和
            reward = reward_goal + reward_vel + reward_cons
            # 收敛到2米以内给予一次性额外奖励，加速最终收敛
            if pos_error < 2.0:
                reward += 20.0
            rewards[agent] = reward
        return rewards






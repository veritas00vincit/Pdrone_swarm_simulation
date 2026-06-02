import numpy as np
from config import SIM_CONFIG, DEBUG
class Drone:
    def __init__(self, drone_id, init_pos=None, target_pos=None):
        self.id = drone_id
        if init_pos is None:
            self.pos = np.random.uniform(400, 600, size=2)
        else:
            self.pos = np.array(init_pos)
        # 恢复：使用队形目标（除非外部传入）
        if target_pos is None:
            from algorithms.consensus import ConsensusController
            controller = ConsensusController()
            self.target_pos = controller.target_positions[drone_id % 30]
        else:
            self.target_pos = np.array(target_pos)
        self.vel = np.zeros(2)
        self.acc = np.zeros(2)
        self.alive = True
        self.neighbors = []
        if drone_id == 0:
            print(f"[DEBUG Drone] 无人机0的目标位置: {self.target_pos}")
    def step(self, action):
        self.acc = np.clip(action, -SIM_CONFIG["max_accel"], SIM_CONFIG["max_accel"])
        self.vel += self.acc * SIM_CONFIG["dt"]
        speed = np.linalg.norm(self.vel)
        if speed > SIM_CONFIG["max_speed"]:
            self.vel = self.vel / speed * SIM_CONFIG["max_speed"]
        self.pos += self.vel * SIM_CONFIG["dt"]
        self.pos = np.clip(self.pos, 0, SIM_CONFIG["world_size"])
    def get_observation(self):
        # 核心观测：自身位置 + 速度 + 目标位置
        obs = np.concatenate([self.pos, self.vel, self.target_pos])
        # 恢复邻居信息（最多8个邻居）
        sorted_neighbors = sorted(self.neighbors,
                                  key=lambda n: np.linalg.norm(n.pos - self.pos))
        for neighbor in sorted_neighbors[:8]:
            if neighbor.alive:
                obs = np.concatenate([obs,
                                      neighbor.pos - self.pos,
                                      neighbor.vel - self.vel])
        # 固定为 36 维（自身6维 + 8*4 = 38，但代码取前36，保持兼容）
        if len(obs) < 36:
            obs = np.pad(obs, (0, 36 - len(obs)), mode='constant')
        obs = obs[:36]
        if DEBUG and self.id == 0 and np.random.rand() < 0.01:
            print(f"\n[DEBUG Observation] 无人机0观测:")
            print(f"  自身位置: {obs[0:2]}")
            print(f"  自身速度: {obs[2:4]}")
            print(f"  目标位置: {obs[4:6]}")
            print(f"  目标距离: {np.linalg.norm(obs[0:2] - obs[4:6]):.2f}m")
            print(f"  观测维度: {obs.shape}")
        return obs
import numpy as np
from config import FORMATION_CONFIG


class ConsensusController:
    def __init__(self, alpha=0.15, beta=0.1, Kp=6.0, Kd=2.0):
        """
        二阶编队一致性控制器（修复版）
        关键参数调整：降低一致性增益，确保主控制项始终主导
        Args:
            alpha: 相对位置一致性增益（原0.5 → 0.15）
            beta: 速度一致性增益（原0.3 → 0.1）
            Kp: 目标位置主控制增益（原8.0 → 6.0，保持主导地位）
            Kd: 速度阻尼增益（原3.0 → 2.0，防止震荡）
        """
        self.alpha = alpha
        self.beta = beta
        self.Kp = Kp
        self.Kd = Kd
        self.target_positions = self._generate_hexagon_formation()

    def _generate_hexagon_formation(self):
        """生成正六边形目标位置（与原工程完全一致，未修改）"""
        center = np.array(FORMATION_CONFIG["center"])
        side_length = FORMATION_CONFIG["side_length"]
        angles = np.linspace(0, 2 * np.pi, 6, endpoint=False)
        vertices = center + side_length * np.column_stack([np.cos(angles), np.sin(angles)])

        # 生成30个点的六边形队形（6个顶点+24个边上的点）
        target_positions = []
        for i in range(6):
            start = vertices[i]
            end = vertices[(i + 1) % 6]
            for j in range(5):
                t = j / 5
                target_positions.append(start + t * (end - start))
        return np.array(target_positions)

    def get_action(self, drone, drones, adj_matrix):
        """
        修正后的二阶编队一致性控制律（核心修复）
        接口完全保留原定义，100%兼容原工程调用
        Args:
            drone: 当前无人机对象
            drones: 所有无人机列表
            adj_matrix: 邻接矩阵（原接口保留，未使用）
        Returns:
            action: 加速度控制量 [ax, ay]
        """
        if not drone.alive:
            return np.zeros(2)

        # 获取当前无人机的目标位置（索引与原工程完全一致）
        target_pos = self.target_positions[drone.id % 30]

        # 主控制项：驱动无人机向自身目标位置移动
        pos_error = self.Kp * (target_pos - drone.pos)
        vel_error = self.Kd * (-drone.vel)  # 速度阻尼项，防止震荡

        # ====================== 核心修复：编队一致性项 ======================
        # 原错误：让所有无人机的绝对位置趋于一致（导致聚集）
        # 修复后：让无人机之间保持目标队形的相对位置不变
        for neighbor in drone.neighbors:
            # 计算期望的相对位置（目标队形中两个无人机的位置差）
            desired_rel_pos = self.target_positions[neighbor.id % 30] - target_pos
            # 计算实际的相对位置
            actual_rel_pos = neighbor.pos - drone.pos
            # 控制误差：实际相对位置与期望相对位置的偏差
            pos_error += self.alpha * (actual_rel_pos - desired_rel_pos)

            # 速度一致性项保持不变（保持集群整体运动协调）
            vel_error += self.beta * (neighbor.vel - drone.vel)

        # 移除原代码中多余的加速度限制（已在drone.py中统一实现）
        # 原代码：action = np.clip(action, -5.0, 5.0) → 重复限制会导致控制量不足
        action = pos_error + vel_error

        return action
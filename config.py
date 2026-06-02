import torch

DEBUG = False  # 正式训练设为False，调试时设为True

# 通用仿真参数
SIM_CONFIG = {
    "num_drones": 30,
    "world_size": 1000,
    "comm_radius": 200,
    "max_speed": 5,
    "max_accel": 2,
    "dt": 0.1,
    "total_steps": 2000,  # 100s = 1000步
    "seed": 42,
    #"device": torch.device("cuda" if torch.cuda.is_available() else "cpu")
    "device": torch.device("cuda")
}


# 目标队形参数（放宽收敛阈值到2米，更合理）
FORMATION_CONFIG = {
    "center": (500, 500),
    "side_length": 100,
    "tolerance": 2.0  # 从1.0改为2.0
}


# MAPPO训练参数（调整为更合理的值）
MAPPO_CONFIG = {
    "lr": 1e-4,              # 学习率提高到 1e-4（原本 3e-5）
    "gamma": 0.99,
    "buffer_size": 2048,     # 减小 buffer，更快触发更新
    "gae_lambda": 0.95,
    "clip_param": 0.2,
    "value_clip": 0.2,
    "update_epochs": 5,      # 减少更新轮数，防止过拟合
    "num_minibatches": 4,    # 减小 minibatch 数
    "hidden_dim": 256,
    "total_timesteps": 500000, # 减小总步数，快速验证
    "entropy_coef": 0.02
}


# 实验场景参数（不变）
SCENARIO_CONFIG = {
    "scenario1": {  # 节点随机移动
        "speeds": [3, 5, 7],
        "direction_change_interval": 50  # 每5秒变一次方向
    },
    "scenario2": {  # 节点随机损毁
        "damage_rates": [0.1, 0.2, 0.3],
        "damage_times": [200, 400, 600]  # 第20/40/60秒损毁
    },
    "scenario3": {  # 电磁干扰
        "interference_strengths": [0.8, 0.5, 0.2],
        "interference_center": (500, 500),
        "interference_radius": 300
    }
}







import os
from algorithms.mappo.trainer import MAPPOTrainer
from environment import env
from config import SIM_CONFIG, MAPPO_CONFIG, SCENARIO_CONFIG

def debug_train():
    """快速调试训练过程（只跑1万步）"""
    if not os.path.exists("results"):
        os.makedirs("results")

    print("=== 开始快速调试训练 ===")
    print("只运行1万步，用于排查问题")

    # 创建环境
    train_env = env(scenario="scenario1", scenario_param=3)

    # 创建训练器
    trainer = MAPPOTrainer(num_drones=SIM_CONFIG["num_drones"])

    # 只训练1万步
    trainer.train(train_env, total_timesteps=45000)

    print("\n=== 调试训练完成 ===")
    print("请查看上面的调试输出，重点关注：")
    print("1. 无人机0的目标位置是否正确（应该是正六边形的一个顶点）")
    print("2. 观测空间是否包含目标位置（第4-6个元素）")
    print("3. 当无人机靠近目标时，队形奖励是否增加")
    print("4. 动作范围是否在[-5, 5]之间")
    print("5. 梯度范数是否在合理范围（0.1-10之间）")
    print("6. Actor和Critic损失是否在下降")


if __name__ == "__main__":
    debug_train()
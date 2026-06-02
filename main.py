import torch
import numpy as np
from environment import DroneSwarmEnv
from algorithms.consensus import ConsensusController
from algorithms.mappo.trainer import MAPPOTrainer
from utils import update_communication_topology      # 新增
from config import SIM_CONFIG, MAPPO_CONFIG, SCENARIO_CONFIG


def main():
    # ====================== 第一步：训练 MAPPO 模型 ======================
    print("=== 开始训练 MAPPO 模型 ===")
    train_env = DroneSwarmEnv()
    trainer = MAPPOTrainer(num_drones=SIM_CONFIG["num_drones"])
    trainer.train(train_env, total_timesteps=MAPPO_CONFIG["total_timesteps"])
    torch.save(trainer.actor.state_dict(), "results/mappo_actor.pth")
    print("MAPPO 模型训练完成，已保存到 results/mappo_actor.pth")

    # ====================== 第二步：加载训练好的模型 ======================
    print("\n=== 加载训练好的模型 ===")
    mappo_trainer = MAPPOTrainer(num_drones=SIM_CONFIG["num_drones"])
    mappo_trainer.actor.load_state_dict(torch.load("results/mappo_actor.pth"))
    mappo_trainer.actor.eval()

    consensus_controller = ConsensusController()

    # ====================== 第三步：运行所有对比实验 ======================
    all_results = {}

    for scenario_name, scenario_params in SCENARIO_CONFIG.items():
        print(f"\n=== 正在运行：{scenario_name} ===")
        scenario_results = {}

        # 根据场景名称选择正确的参数列表
        if scenario_name == "scenario1":
            param_list = scenario_params["speeds"]
        elif scenario_name == "scenario2":
            param_list = scenario_params["damage_rates"]
        elif scenario_name == "scenario3":
            param_list = scenario_params["interference_strengths"]
        else:
            continue

        for param in param_list:
            print(f"\n参数 = {param}")

            # 运行一致性算法
            consensus_results = run_algorithm(
                controller=consensus_controller,
                scenario=scenario_name,
                param=param,
                algorithm_type="consensus"
            )

            # 运行 MAPPO 算法
            mappo_results = run_algorithm(
                controller=mappo_trainer,
                scenario=scenario_name,
                param=param,
                algorithm_type="mappo"
            )

            scenario_results[param] = {
                "consensus": consensus_results,
                "mappo": mappo_results
            }

        all_results[scenario_name] = scenario_results

    # ====================== 第四步：生成报告 ======================
    generate_report(all_results)
    print("\n所有实验完成！结果已保存到 results/ 目录")


def run_algorithm(controller, scenario, param, num_runs=10, algorithm_type="mappo"):
    """
    运行单个算法在单个场景单个参数下的多次实验，并返回统计结果。
    algorithm_type: "consensus" 或 "mappo"
    """
    success_count = 0
    convergence_times = []
    formation_errors = []
    connectivity_rates = []

    for i in range(num_runs):
        print(f"  第 {i + 1}/{num_runs} 次实验")
        seed = 42 + i
        env = DroneSwarmEnv(scenario=scenario, scenario_param=param)
        obs, _ = env.reset(seed=seed)

        converged = False
        convergence_step = SIM_CONFIG["total_steps"]

        for step in range(SIM_CONFIG["total_steps"]):
            # ---- 动作生成 ----
            if algorithm_type == "consensus":
                # 一致性算法：更新拓扑，然后为每个无人机计算动作
                interference = env._get_interference_factor()
                update_communication_topology(env.drones, interference)
                actions = {}
                for drone in env.drones:
                    if drone.alive:
                        actions[f"drone_{drone.id}"] = controller.get_action(
                            drone, env.drones, None
                        )
                    else:
                        actions[f"drone_{drone.id}"] = np.zeros(2)
            elif algorithm_type == "mappo":
                # MAPPO 算法：直接使用 Actor 推理
                actions = {}
                for agent_id in obs:
                    actions[agent_id] = controller.get_action(obs[agent_id], deterministic=True)
            else:
                raise ValueError(f"Unknown algorithm_type: {algorithm_type}")

            obs, rewards, terminations, truncations, infos = env.step(actions)

            # 检查是否收敛（基于存活无人机的平均误差）
            alive_drones = [d for d in env.drones if d.alive]
            if alive_drones:
                current_formation_error = np.mean(
                    [np.linalg.norm(d.pos - d.target_pos) for d in alive_drones]
                )
            else:
                current_formation_error = float('inf')

            if current_formation_error < 10.0 and not converged:
                converged = True
                convergence_step = step

            if all(terminations.values()) or all(truncations.values()):
                break

        # 收集最终指标
        alive_drones = [d for d in env.drones if d.alive]
        if alive_drones:
            final_formation_error = np.mean(
                [np.linalg.norm(d.pos - d.target_pos) for d in alive_drones]
            )
        else:
            final_formation_error = float('inf')
        formation_errors.append(final_formation_error)

        if converged:
            success_count += 1
            convergence_times.append(convergence_step * SIM_CONFIG["dt"])

        # 网络连通度（基于邻居数量）
        if alive_drones:
            connectivity = sum(len(d.neighbors) > 0 for d in alive_drones) / len(alive_drones)
        else:
            connectivity = 0.0
        connectivity_rates.append(connectivity * 100)

    # 统计
    success_rate = success_count / num_runs * 100
    avg_convergence_time = np.mean(convergence_times) if convergence_times else SIM_CONFIG["total_steps"] * SIM_CONFIG["dt"]
    std_convergence_time = np.std(convergence_times) if convergence_times else 0.0
    avg_formation_error = np.mean(formation_errors)
    std_formation_error = np.std(formation_errors)
    avg_connectivity = np.mean(connectivity_rates)
    std_connectivity = np.std(connectivity_rates)

    return {
        "success_rate": success_rate,
        "avg_convergence_time": avg_convergence_time,
        "std_convergence_time": std_convergence_time,
        "avg_formation_error": avg_formation_error,
        "std_formation_error": std_formation_error,
        "avg_connectivity": avg_connectivity,
        "std_connectivity": std_connectivity
    }


def generate_report(all_results):
    """
    自动生成 Markdown 格式的对比表格（简化版，仅打印关键指标）。
    """
    print("\n" + "=" * 60)
    print("实验结果报告")
    print("=" * 60)

    for scenario, params in all_results.items():
        print(f"\n### {scenario}")
        print("| 参数 | 算法 | 收敛时间(s) | 成功率(%) | 平均队形误差(m) | 平均连通度(%) |")
        print("|------|------|------------|----------|----------------|--------------|")
        for param, result in params.items():
            cons = result["consensus"]
            mappo = result["mappo"]
            print(f"| {param} | 一致性 | {cons['avg_convergence_time']:.1f}±{cons['std_convergence_time']:.1f} | "
                  f"{cons['success_rate']:.1f} | {cons['avg_formation_error']:.2f}±{cons['std_formation_error']:.2f} | "
                  f"{cons['avg_connectivity']:.1f}±{cons['std_connectivity']:.1f} |")
            print(f"| | MAPPO  | {mappo['avg_convergence_time']:.1f}±{mappo['std_convergence_time']:.1f} | "
                  f"{mappo['success_rate']:.1f} | {mappo['avg_formation_error']:.2f}±{mappo['std_formation_error']:.2f} | "
                  f"{mappo['avg_connectivity']:.1f}±{mappo['std_connectivity']:.1f} |")


if __name__ == "__main__":
    main()
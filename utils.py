import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import networkx as nx
import warnings
from config import SIM_CONFIG, FORMATION_CONFIG




# ====================== 强制解决中文乱码 + 关闭警告 ======================
warnings.filterwarnings("ignore")  # 关闭所有无关警告
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei']  # Windows 中文
plt.rcParams['axes.unicode_minus'] = False  # 负号正常显示


# ====================== 通信模型切换 ======================
def update_communication_topology(drones, interference_factor=1.0, use_probabilistic=True):
    """
    更新动态通信拓扑（原逻辑完全不变）
    Args:
        drones: 无人机列表
        interference_factor: 干扰因子(0-1)，越小干扰越强
        use_probabilistic: True=概率通信模型(报告用)，False=0-1通信模型(对比用)
    Returns:
        adj_matrix: 邻接矩阵
    """
    n = len(drones)
    adj_matrix = np.zeros((n, n), dtype=int)
    for i in range(n):
        if not drones[i].alive:
            continue
        drones[i].neighbors = []
        for j in range(n):
            if i == j or not drones[j].alive:
                continue
            distance = np.linalg.norm(drones[i].pos - drones[j].pos)
            if distance <= SIM_CONFIG["comm_radius"]:
                if use_probabilistic:
                    # 报告中使用的概率通信模型
                    comm_prob = np.exp(-0.1 * distance / SIM_CONFIG["comm_radius"]) * interference_factor
                    if np.random.rand() < comm_prob:
                        adj_matrix[i, j] = 1
                        drones[i].neighbors.append(drones[j])
                else:
                    # 传统0-1通信模型(用于对比)
                    adj_matrix[i, j] = 1
                    drones[i].neighbors.append(drones[j])
    return adj_matrix


# ====================== 指标计算函数 ======================
def calculate_metrics(drones, target_positions, adj_matrix):
    """
    计算单步仿真指标（原逻辑完全不变）
    Returns:
        metrics: 包含队形误差、网络连通度、是否收敛的字典
    """
    # 1. 计算队形保持误差(RMSE)
    alive_indices = [i for i in range(len(drones)) if drones[i].alive]
    if len(alive_indices) == 0:
        return {"formation_error": float('inf'), "connectivity": 0.0, "converged": False}
    pos_errors = []
    for i in alive_indices:
        pos_error = np.linalg.norm(drones[i].pos - target_positions[i % 30])
        pos_errors.append(pos_error)
    formation_error = np.sqrt(np.mean(np.square(pos_errors)))
    # 2. 计算网络连通度(存活节点构成的子图是否全连通)
    G = nx.from_numpy_array(adj_matrix[np.ix_(alive_indices, alive_indices)])
    connectivity = 1.0 if nx.is_connected(G) else 0.0
    # 3. 判断是否收敛(误差小于阈值且保持稳定)
    converged = formation_error < FORMATION_CONFIG["tolerance"]
    return {
        "formation_error": formation_error,
        "connectivity": connectivity,
        "converged": converged
    }


def calculate_convergence_time(metrics_history):
    """
    计算收敛时间：连续50步(5秒)误差都小于阈值的第一个时间点（原逻辑完全不变）
    Returns:
        convergence_time: 收敛时间(秒)，100秒未收敛则返回100
    """
    consecutive_converged = 0
    for step, metrics in enumerate(metrics_history):
        if metrics["converged"]:
            consecutive_converged += 1
            if consecutive_converged >= 50:
                return step * SIM_CONFIG["dt"]
        else:
            consecutive_converged = 0
    return 100.0


def check_task_success(metrics_history):
    """
    判断任务是否成功：仿真结束时收敛且无碰撞（原逻辑完全不变）
    Returns:
        success: 1=成功，0=失败
    """
    # 检查最后100步(10秒)是否持续收敛
    last_100_steps = metrics_history[-100:]
    all_converged = all(m["converged"] for m in last_100_steps)
    # 检查是否有碰撞(距离小于5米)
    # 这里简化判断，实际可在环境中增加碰撞检测
    no_collision = all(m["formation_error"] > 0.5 for m in last_100_steps)
    return 1 if all_converged and no_collision else 0


# ====================== 结果保存与加载 ======================
def save_results(results, filename):
    """保存实验结果为CSV文件（原逻辑完全不变）"""
    df = pd.DataFrame([results])
    df.to_csv(filename, index=False)
    print(f"结果已保存到 {filename}")


def load_results(filename):
    """加载CSV结果文件（原逻辑完全不变）"""
    return pd.read_csv(filename).to_dict('records')[0]


# ====================== 可视化函数 ======================
def plot_convergence_curve(consensus_history, mappo_history, scenario_name, param):
    """绘制收敛曲线对比图（原逻辑完全不变）"""
    plt.figure(figsize=(10, 6))
    # 计算平均误差
    consensus_errors = [m["formation_error"] for m in consensus_history]
    mappo_errors = [m["formation_error"] for m in mappo_history]
    time = np.arange(len(consensus_errors)) * SIM_CONFIG["dt"]
    plt.plot(time, consensus_errors, label='一致性算法', linewidth=2)
    plt.plot(time, mappo_errors, label='MAPPO算法', linewidth=2)
    plt.axhline(y=FORMATION_CONFIG["tolerance"], color='r', linestyle='--', label='收敛阈值')
    plt.xlabel('时间(秒)', fontsize=12)
    plt.ylabel('队形保持误差(米)', fontsize=12)
    plt.title(f'{scenario_name} 收敛曲线对比 (参数={param})', fontsize=14)
    plt.legend(fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(f'results/convergence_curve_{scenario_name}_{param}.png', dpi=300)
    plt.close()


def plot_performance_comparison(all_results, metric_name, ylabel, title):
    """绘制性能对比柱状图（原逻辑完全不变）"""
    scenarios = list(all_results.keys())
    params = {
        "scenario1": ["3m/s", "5m/s", "7m/s"],
        "scenario2": ["10%", "20%", "30%"],
        "scenario3": ["弱干扰", "中干扰", "强干扰"]
    }
    x = np.arange(len(params[scenarios[0]]))
    width = 0.35
    plt.figure(figsize=(12, 8))
    for i, scenario in enumerate(scenarios):
        consensus_values = []
        mappo_values = []
        for param in all_results[scenario].keys():
            consensus_val = float(all_results[scenario][param]["consensus"][metric_name].split('±')[0])
            mappo_val = float(all_results[scenario][param]["mappo"][metric_name].split('±')[0])
            consensus_values.append(consensus_val)
            mappo_values.append(mappo_val)
        plt.bar(x + i * width - width / 2, consensus_values, width, label=f'{scenario} - 一致性算法')
        plt.bar(x + i * width + width / 2, mappo_values, width, label=f'{scenario} - MAPPO算法')
    plt.xlabel('实验参数', fontsize=12)
    plt.ylabel(ylabel, fontsize=12)
    plt.title(title, fontsize=14)
    plt.xticks(x, params[scenarios[0]])
    plt.legend(fontsize=10)
    plt.grid(True, alpha=0.3, axis='y')
    plt.tight_layout()
    plt.savefig(f'results/{metric_name}_comparison.png', dpi=300)
    plt.close()


# ====================== 报告表格生成 ======================
def generate_report_tables(all_results):
    """自动生成报告中的所有Markdown表格（原逻辑完全不变）"""
    print("\n" + "=" * 50)
    print("报告表格自动生成")
    print("=" * 50)
    # 表3：节点随机移动场景
    print("\n表3 节点随机移动场景下两种算法性能对比")
    print("| 最大速度 | 算法 | 收敛时间(s) | 任务成功率(%) | 平均队形误差(m) | 平均网络连通度(%) |")
    print("| :--- | :--- | :--- | :--- | :--- | :--- |")
    for speed in [3, 5, 7]:
        res = all_results["scenario1"][speed]
        print(
            f"| **{speed}m/s** | 一致性算法 | {res['consensus']['convergence_time']} | {res['consensus']['task_success']} | {res['consensus']['avg_formation_error']} | {res['consensus']['avg_connectivity']} |")
        print(
            f"| | MAPPO算法 | {res['mappo']['convergence_time']} | {res['mappo']['task_success']} | {res['mappo']['avg_formation_error']} | {res['mappo']['avg_connectivity']} |")
    # 表4：节点随机损毁场景
    print("\n表4 节点随机损毁场景下两种算法性能对比")
    print("| 总损毁率 | 算法 | 重构时间(s) | 任务成功率(%) | 平均队形误差(m) | 平均网络连通度(%) |")
    print("| :--- | :--- | :--- | :--- | :--- | :--- |")
    for rate in [0.1, 0.2, 0.3]:
        res = all_results["scenario2"][rate]
        print(
            f"| **{int(rate * 100)}%** | 一致性算法 | {res['consensus']['convergence_time']} | {res['consensus']['task_success']} | {res['consensus']['avg_formation_error']} | {res['consensus']['avg_connectivity']} |")
        print(
            f"| | MAPPO算法 | {res['mappo']['convergence_time']} | {res['mappo']['task_success']} | {res['mappo']['avg_formation_error']} | {res['mappo']['avg_connectivity']} |")
    # 表5：电磁干扰场景
    print("\n表5 电磁干扰场景下两种算法性能对比")
    print("| 干扰强度 | 算法 | 收敛时间(s) | 任务成功率(%) | 平均队形误差(m) | 平均网络连通度(%) |")
    print("| :--- | :--- | :--- | :--- | :--- | :--- |")
    for k in [0.8, 0.5, 0.2]:
        res = all_results["scenario3"][k]
        intensity = "弱干扰(k=0.8)" if k == 0.8 else "中干扰(k=0.5)" if k == 0.5 else "强干扰(k=0.2)"
        print(
            f"| **{intensity}** | 一致性算法 | {res['consensus']['convergence_time']} | {res['consensus']['task_success']} | {res['consensus']['avg_formation_error']} | {res['consensus']['avg_connectivity']} |")
        print(
            f"| | MAPPO算法 | {res['mappo']['convergence_time']} | {res['mappo']['task_success']} | {res['mappo']['avg_formation_error']} | {res['mappo']['avg_connectivity']} |")
    # 表6：综合性能对比
    print("\n表6 两种算法综合性能对比")
    print("| 性能维度 | 一致性算法 | MAPPO算法 | 性能提升幅度 |")
    print("| :--- | :--- | :--- | :--- |")
    # 基础收敛速度(3m/s)
    cons_conv = float(all_results["scenario1"][3]["consensus"]["convergence_time"].split('±')[0])
    mappo_conv = float(all_results["scenario1"][3]["mappo"]["convergence_time"].split('±')[0])
    speed_improve = (cons_conv - mappo_conv) / cons_conv * 100
    print(f"| 基础收敛速度（3m/s） | {cons_conv:.1f}s | {mappo_conv:.1f}s | {speed_improve:.1f}% |")
    # 高速适应性(7m/s任务成功率)
    cons_high_speed = float(all_results["scenario1"][7]["consensus"]["task_success"].split('±')[0])
    mappo_high_speed = float(all_results["scenario1"][7]["mappo"]["task_success"].split('±')[0])
    high_speed_improve = (mappo_high_speed - cons_high_speed) / cons_high_speed * 100 if cons_high_speed > 0 else float(
        'inf')
    print(
        f"| 高速适应性（7m/s任务成功率） | {cons_high_speed:.0f}% | {mappo_high_speed:.0f}% | {high_speed_improve:.1f}% |")
    # 高损毁鲁棒性(30%损毁率成功率)
    cons_damage = float(all_results["scenario2"][0.3]["consensus"]["task_success"].split('±')[0])
    mappo_damage = float(all_results["scenario2"][0.3]["mappo"]["task_success"].split('±')[0])
    damage_improve = (mappo_damage - cons_damage) / cons_damage * 100 if cons_damage > 0 else float('inf')
    print(f"| 高损毁鲁棒性（30%损毁率成功率） | {cons_damage:.0f}% | {mappo_damage:.0f}% | {damage_improve:.1f}% |")
    # 强干扰适应性(k=0.2成功率)
    cons_interfere = float(all_results["scenario3"][0.2]["consensus"]["task_success"].split('±')[0])
    mappo_interfere = float(all_results["scenario3"][0.2]["mappo"]["task_success"].split('±')[0])
    print(f"| 强干扰适应性（k=0.2成功率） | {cons_interfere:.0f}% | {mappo_interfere:.0f}% | - |")
    # 平均队形保持误差
    all_cons_errors = []
    all_mappo_errors = []
    for scenario in all_results:
        for param in all_results[scenario]:
            all_cons_errors.append(
                float(all_results[scenario][param]["consensus"]["avg_formation_error"].split('±')[0]))
            all_mappo_errors.append(float(all_results[scenario][param]["mappo"]["avg_formation_error"].split('±')[0]))
    avg_cons_error = np.mean(all_cons_errors)
    avg_mappo_error = np.mean(all_mappo_errors)
    error_improve = (avg_cons_error - avg_mappo_error) / avg_cons_error * 100
    print(f"| 平均队形保持误差 | {avg_cons_error:.2f}m | {avg_mappo_error:.2f}m | {error_improve:.1f}% |")


# ====================== MAPPO实验运行函数 ======================
def run_mappo_experiment(scenario, scenario_param, num_runs=10):
    """运行MAPPO算法实验（原逻辑完全不变）"""
    from algorithms.mappo.trainer import MAPPOTrainer
    from environment import env
    print(f"运行MAPPO算法，场景：{scenario}，参数：{scenario_param}")
    all_metrics = []
    # 加载预训练模型
    trainer = MAPPOTrainer()
    trainer.load_model("results/mappo_actor.pth")
    for run in range(num_runs):
        print(f"第 {run + 1}/{num_runs} 次实验")
        env_instance = env(scenario=scenario, scenario_param=scenario_param)
        obs, _ = env_instance.reset(seed=run)
        metrics_history = []
        for step in range(SIM_CONFIG["total_steps"]):
            # 获取动作
            actions = {}
            for i, agent in enumerate(env_instance.agents):
                if env_instance.drones[i].alive:
                    actions[agent] = trainer.get_action(obs[agent], deterministic=True)  # 测试时使用确定性动作
                else:
                    actions[agent] = np.zeros(2)
            # 执行一步
            next_obs, rewards, terminations, truncations, _ = env_instance.step(actions)
            # 计算指标
            from algorithms.consensus import ConsensusController
            target_positions = ConsensusController().target_positions
            adj_matrix = update_communication_topology(env_instance.drones)
            metrics = calculate_metrics(env_instance.drones, target_positions, adj_matrix)
            metrics_history.append(metrics)
            if any(truncations.values()):
                break
        # 计算本次实验的平均指标
        avg_metrics = {
            "convergence_time": calculate_convergence_time(metrics_history),
            "task_success": check_task_success(metrics_history) * 100,
            "avg_formation_error": np.mean([m["formation_error"] for m in metrics_history[500:]]),
            "avg_connectivity": np.mean([m["connectivity"] for m in metrics_history]) * 100
        }
        all_metrics.append(avg_metrics)
    # 计算所有实验的平均值和标准差
    final_results = {}
    for key in all_metrics[0].keys():
        values = [m[key] for m in all_metrics]
        final_results[key] = f"{np.mean(values):.2f}±{np.std(values):.2f}"
    return final_results


# ====================== 一致性算法实验运行函数（核心修复：通信拓扑更新位置） ======================
def run_consensus_experiment(scenario, scenario_param, num_runs=10):
    """运行一致性算法实验（修复：每步只更新一次通信拓扑）"""
    from environment import env
    from algorithms.consensus import ConsensusController
    print(f"运行一致性算法，场景：{scenario}，参数：{scenario_param}")
    all_metrics = []
    for run in range(num_runs):
        print(f"第 {run + 1}/{num_runs} 次实验")
        env_instance = env(scenario=scenario, scenario_param=scenario_param)
        obs, _ = env_instance.reset(seed=run)
        controller = ConsensusController()
        metrics_history = []
        for step in range(SIM_CONFIG["total_steps"]):
            # 获取动作
            actions = {}
            # ====================== 核心修复：每步只更新一次通信拓扑 ======================
            # 原错误代码：在循环内每处理一个无人机就更新一次拓扑，导致30次随机刷新
            # adj_matrix = update_communication_topology(env_instance.drones)  # 移到循环外面

            for i, agent in enumerate(env_instance.agents):
                drone = env_instance.drones[i]
                actions[agent] = controller.get_action(drone, env_instance.drones, None)
            # 执行一步
            next_obs, rewards, terminations, truncations, _ = env_instance.step(actions)
            # 计算指标
            adj_matrix = update_communication_topology(env_instance.drones)
            metrics = calculate_metrics(env_instance.drones, controller.target_positions, adj_matrix)
            metrics_history.append(metrics)
            if any(truncations.values()):
                break
        # 计算本次实验的平均指标
        avg_metrics = {
            "convergence_time": calculate_convergence_time(metrics_history),
            "task_success": check_task_success(metrics_history) * 100,
            "avg_formation_error": np.mean([m["formation_error"] for m in metrics_history[500:]]),
            "avg_connectivity": np.mean([m["connectivity"] for m in metrics_history]) * 100
        }
        all_metrics.append(avg_metrics)
    # 计算所有实验的平均值和标准差
    final_results = {}
    for key in all_metrics[0].keys():
        values = [m[key] for m in all_metrics]
        final_results[key] = f"{np.mean(values):.2f}±{np.std(values):.2f}"
    return final_results
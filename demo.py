import numpy as np
# 强制使用TkAgg后端，解决PyCharm科学视图空白问题
import matplotlib
import os

matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
from environment import env
from algorithms.mappo.trainer import MAPPOTrainer
from algorithms.consensus import ConsensusController
from config import SIM_CONFIG
import matplotlib.animation as animation
# 补全所有缺失的导入
from utils import update_communication_topology, calculate_metrics, calculate_convergence_time, check_task_success


 # 查看系统能不能找到ffmpeg

def run_demo(scenario="scenario3", scenario_param=3, algorithm="consensus", save_video=False,
             video_name="formation_demo.mp4"):



    print(f"=== 开始演示 ===")
    print(f"场景: {scenario}, 参数: {scenario_param}")
    print(f"保存视频: {save_video}")
    print(os.popen("where ffmpeg").read())
    # 创建环境
    render_mode = "rgb_array" if save_video else "human"
    env_instance = env(scenario=scenario, scenario_param=scenario_param, render_mode=render_mode)
    obs, _ = env_instance.reset()

    if algorithm == "mappo":
        trainer = MAPPOTrainer()
        trainer.load_model("results/mappo_actor.pth")
    else:
        controller = ConsensusController()

    # 运行仿真
    frames = []
    metrics_history = []

    # ====================== 修复1：先渲染初始帧 ======================
    # 原代码丢失了初始状态的第一帧
    initial_frame = env_instance.render()
    if save_video and initial_frame is not None:
        frames.append(initial_frame)

    # 计算初始指标
    initial_adj_matrix = update_communication_topology(env_instance.drones)
    initial_metrics = calculate_metrics(env_instance.drones, env_instance.target_positions, initial_adj_matrix)
    metrics_history.append(initial_metrics)

    # ====================== 修复2：正确的循环终止条件 ======================
    # 同时检查terminations和truncations，并且确保运行完整的total_steps步
    for step in range(SIM_CONFIG["total_steps"]):
        print(f"\r当前时间: {(step/2 + 1) * SIM_CONFIG['dt']:.1f}秒", end="")


        # 获取动作
        actions = {}
        if algorithm == "mappo":
            for i, agent in enumerate(env_instance.agents):
                if env_instance.drones[i].alive:
                    actions[agent] = trainer.get_action(obs[agent], deterministic=True)
                else:
                    actions[agent] = np.zeros(2)
        else:
            adj_matrix = update_communication_topology(env_instance.drones)
            for i, agent in enumerate(env_instance.agents):
                drone = env_instance.drones[i]
                actions[agent] = controller.get_action(drone, env_instance.drones, adj_matrix)

        # 执行一步
        next_obs, rewards, terminations, truncations, _ = env_instance.step(actions)

        # 渲染当前帧
        frame = env_instance.render()
        if save_video and frame is not None:
            frames.append(frame)

        # 计算指标
        adj_matrix = update_communication_topology(env_instance.drones)
        metrics = calculate_metrics(env_instance.drones, env_instance.target_positions, adj_matrix)
        metrics_history.append(metrics)

        # ====================== 修复3：完整的终止条件判断 ======================
        # 只有当所有无人机都终止或者达到最大步数时才退出
        all_terminated = all(terminations.values())
        all_truncated = all(truncations.values())
        if all_terminated or all_truncated:
            print(f"\n仿真在第 {step + 1} 步提前结束")
            break

        obs = next_obs

    print("\n仿真完成！")
    env_instance.close()

    # 保存视频
    # 保存视频
    if save_video:
        if len(frames) == 0:
            print("错误：没有收集到任何帧，无法保存视频")
            return metrics_history

        print(f"正在保存视频到 {video_name}...")
        print(f"总帧数: {len(frames)}")

        try:
            fig, ax = plt.subplots(figsize=(10, 10), dpi=100)
            ax.axis('off')
            im = ax.imshow(frames[0])

            def update_frame(i):
                im.set_data(frames[i])
                return [im]

            ani = animation.FuncAnimation(
                fig, update_frame, frames=len(frames), interval=100, blit=False
            )

            # ====================== 关键修改：全局设置ffmpeg路径（唯一需要的） ======================
            # 这是所有matplotlib版本都支持的方式
            plt.rcParams['animation.ffmpeg_path'] = r"C:\anaconda\envs\drone_swarm\Library\bin\ffmpeg.exe"

            # 创建writer（旧版本不支持executable参数）
            writer = animation.FFMpegWriter(
                fps=10,
                bitrate=5000,
                codec='h264',
                extra_args=['-pix_fmt', 'yuv420p']
            )

            # ====================== 直接保存，不需要任何检测 ======================
            # 我们已经手动指定了路径，isAvailable()检测完全多余且不可靠
            ani.save(
                video_name,
                writer=writer,
                # 对于某些中间版本，executable参数在这里也可以用
                # 但全局设置已经足够，所以注释掉避免冲突
                # executable=r"C:\anaconda\envs\drone_swarm\Library\bin\ffmpeg.exe"
            )

            plt.close(fig)
            print(f"✅ 视频保存成功！文件大小: {os.path.getsize(video_name) / 1024 / 1024:.2f} MB")
            print(f"视频路径: {os.path.abspath(video_name)}")

        except Exception as e:
            print(f"❌ 视频保存失败：{str(e)}")
            import traceback
            traceback.print_exc()
            plt.close(fig)
            return metrics_history


    convergence_time = calculate_convergence_time(metrics_history)
    task_success = check_task_success(metrics_history) * 100
    avg_formation_error = np.mean([m["formation_error"] for m in metrics_history[500:]])

    return metrics_history


# 新增：导入os模块用于文件大小检查
import os

if __name__ == "__main__":

    """
    Args:
        scenario: 场景名称 (scenario1/scenario2/scenario3)
        scenario_param: 场景参数(难度)
        algorithm: 使用的算法 (map)
        save_video: 是否保存视频
    """
    # 示例1：运行scenario1的MAPPO算法实时演示
    run_demo(
        scenario="scenario1",
        scenario_param=1,
        algorithm="map",
        save_video=False
    )

    # 示例2：运行scenario2(20%损毁率)的一致性算法演示并保存视频
    # run_demo(
    #     scenario="scenario2",
    #     scenario_param=0.2,
    #     algorithm="map",
    #     save_video=True,
    #     video_name="consensus_damage_20%.mp4"
    # )

    # 示例3：运行scenario3(强干扰)的MAPPO算法演示并保存视频
    # run_demo(
    #     scenario="scenario3",
    #     scenario_param=0.2,
    #     algorithm="map",
    #     save_video=True,
    #     video_name="mappo_strong_interference.mp4"
    # )
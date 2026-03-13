import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from cacc_real_time_env import CACCRealTimeEnv
from mappo import MAPPO
from pi_mappo import PI_MAPPO
from baseline_agents import DQN_Agent, DDPG_Agent, Traditional_CACC, MPC_CACC

plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS', 'Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False
sns.set_theme(style="whitegrid", font=['SimHei', 'Arial Unicode MS'], rc={'axes.unicode_minus': False})


def generate_live_timeseries_charts():
    print("🚗 正在运行 1 回合仿真以抓取实时微观数据...")

    algorithms = ['Traditional_CACC', 'MPC_CACC', 'MAPPO', 'PI-MAPPO']  # 为防图表太乱，精选 4 个代表性算法
    agents = {
        'Traditional_CACC': Traditional_CACC(),
        'MPC_CACC': MPC_CACC(),
        'MAPPO': MAPPO(3, 9, 1),
        'PI-MAPPO': PI_MAPPO(3, 9, 1)
    }

    # 加载模型权重
    for algo in ['MAPPO', 'PI-MAPPO']:
        model_path = f'models/best_{algo.replace("-", "").lower()}.pth'
        if os.path.exists(model_path): agents[algo].load_models(model_path)

    env_config = {'scenario_type': 'straight', 'gui': False, 'max_steps_per_episode': 400}  # 取前 40 秒的数据
    env = CACCRealTimeEnv(env_config)

    all_step_data = []

    for algo in algorithms:
        states = env.reset()
        agent = agents[algo]
        for step in range(env_config['max_steps_per_episode']):
            actions = agent.select_action(states, exploration=False) if hasattr(agent,
                                                                                'select_action') else agent.get_actions(
                states, exploration=False)
            states, _, done, info = env.step(actions)

            # 记录跟驰车 1 (跟随领头车最紧的那辆车) 的实时状态
            v_ego = states[0][0]
            spacing = states[0][2]
            rel_speed = states[0][3]
            accel = states[0][1]
            ttc = spacing / abs(rel_speed) if rel_speed < -0.1 else 20.0  # 限制最高 TTC 为 20s

            all_step_data.append({
                'Time (s)': step * 0.1,
                'Algorithm': algo,
                'Spacing (m)': spacing,
                'TTC (s)': min(ttc, 20.0),
                'Acceleration (m/s²)': accel
            })
            if done: break
    env.close()

    df_steps = pd.DataFrame(all_step_data)

    # ==========================================
    # 开始绘制学术级 3x1 时序图
    # ==========================================
    fig, axes = plt.subplots(3, 1, figsize=(12, 12), sharex=True)
    my_palette = {'PI-MAPPO': '#9b59b6', 'MAPPO': '#2ecc71', 'Traditional_CACC': '#95a5a6', 'MPC_CACC': '#f39c12'}
    line_styles = {'PI-MAPPO': '-', 'MAPPO': '--', 'Traditional_CACC': '-.', 'MPC_CACC': ':'}

    # 1. 实时车间距图
    sns.lineplot(data=df_steps, x='Time (s)', y='Spacing (m)', hue='Algorithm', style='Algorithm',
                 palette=my_palette, dashes=line_styles, linewidth=2.5, ax=axes[0])
    axes[0].axhline(15.0, color='red', linestyle='--', linewidth=1.5, label='目标间距 (15m)')
    axes[0].set_title('微观时序动态：实时车间距跟踪 (Spacing)', fontsize=16, fontweight='bold')
    axes[0].set_ylabel('车间距 (m)', fontsize=13)
    axes[0].legend(loc='upper right', ncol=2)

    # 2. 实时 TTC 安全裕度图
    sns.lineplot(data=df_steps, x='Time (s)', y='TTC (s)', hue='Algorithm', style='Algorithm',
                 palette=my_palette, dashes=line_styles, linewidth=2.5, ax=axes[1])
    axes[1].axhline(2.5, color='red', linestyle='--', linewidth=1.5, label='安全红线 (TTC=2.5s)')
    axes[1].set_title('微观时序动态：碰撞时间余量 (TTC)', fontsize=16, fontweight='bold')
    axes[1].set_ylabel('TTC (s)', fontsize=13)
    axes[1].get_legend().remove()  # 避免图例重复

    # 3. 实时加速度平滑度图
    sns.lineplot(data=df_steps, x='Time (s)', y='Acceleration (m/s²)', hue='Algorithm', style='Algorithm',
                 palette=my_palette, dashes=line_styles, linewidth=2.5, ax=axes[2])
    axes[2].set_title('微观时序动态：实时加速度波动 (Acceleration)', fontsize=16, fontweight='bold')
    axes[2].set_ylabel('加速度 (m/s²)', fontsize=13)
    axes[2].set_xlabel('仿真时间 (秒)', fontsize=14)
    axes[2].get_legend().remove()

    plt.tight_layout()
    out_dir = "G:\CACC_py\ppo_4\evaluation_results_off\data\evaluation_results\plots"
    save_path = os.path.join(out_dir, "micro_timeseries_academic.png")
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✅ 微观实时动态图已生成: {save_path}")


if __name__ == "__main__":
    generate_live_timeseries_charts()
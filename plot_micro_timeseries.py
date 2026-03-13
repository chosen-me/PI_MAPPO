import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from cacc_real_time_env import CACCRealTimeEnv
from mappo import MAPPO
from pi_mappo import PI_MAPPO
from baseline_agents import DQN_Agent, DDPG_Agent, Traditional_CACC, MPC_CACC

# ==========================================
# 全局学术级图表格式设置
# ==========================================
plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS', 'Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False
sns.set_theme(style="whitegrid", font=['SimHei', 'Arial Unicode MS'], rc={'axes.unicode_minus': False})


def generate_individual_timeseries_charts():
    print("🚗 正在运行 1 回合仿真以抓取实时微观数据...")

    # 精选 4 个代表性算法，避免图例过于拥挤
    algorithms = ['Traditional_CACC', 'MPC_CACC', 'MAPPO', 'PI-MAPPO']
    agents = {
        'Traditional_CACC': Traditional_CACC(),
        'MPC_CACC': MPC_CACC(),
        'MAPPO': MAPPO(3, 9, 1),
        'PI-MAPPO': PI_MAPPO(3, 9, 1)
    }

    for algo in ['MAPPO', 'PI-MAPPO']:
        model_path = f'models/best_{algo.replace("-", "").lower()}.pth'
        if os.path.exists(model_path): agents[algo].load_models(model_path)

    # 截取前 400 步 (40秒) 作为分析窗口，此时动态变化最剧烈
    env_config = {'scenario_type': 'straight', 'gui': False, 'max_steps_per_episode': 400}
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

            # 记录跟驰车 1 的实时状态
            v_ego = states[0][0]
            spacing = states[0][2]
            rel_speed = states[0][3]
            accel = states[0][1]
            ttc = spacing / abs(rel_speed) if rel_speed < -0.1 else 20.0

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

    out_dir = "G:\CACC_py\ppo_4\evaluation_results_off\data\evaluation_results\plots"
    os.makedirs(out_dir, exist_ok=True)

    # 统一的高级学术配色，保证三张图的视觉连续性
    my_palette = {'PI-MAPPO': '#9b59b6', 'MAPPO': '#2ecc71', 'Traditional_CACC': '#95a5a6', 'MPC_CACC': '#f39c12'}

    # 通用的图表美化参数
    fig_size = (10, 5)  # 完美契合 PPT 宽屏比例
    line_width = 2.5
    title_font = 18
    label_font = 14
    tick_font = 12

    # ==========================================
    # 图 1：实时车间距跟踪 (Spacing)
    # ==========================================
    plt.figure(figsize=fig_size)
    ax1 = sns.lineplot(data=df_steps, x='Time (s)', y='Spacing (m)', hue='Algorithm', style='Algorithm',
                       palette=my_palette, linewidth=line_width)
    plt.axhline(15.0, color='red', linestyle='--', linewidth=2.0, label='目标间距 (15m)')

    plt.title('协同编队微观时序动态：实时车间距跟踪', fontsize=title_font, fontweight='bold', pad=15)
    plt.xlabel('仿真时间 (秒)', fontsize=label_font)
    plt.ylabel('车间距 (m)', fontsize=label_font)
    plt.xticks(fontsize=tick_font)
    plt.yticks(fontsize=tick_font)

    # 智能放置图例：放在图表外部右侧，绝对不遮挡曲线
    plt.legend(loc='center left', bbox_to_anchor=(1.02, 0.5), fontsize=12, title='对比算法', title_fontsize=13)

    save_path_1 = os.path.join(out_dir, "micro_spacing_academic.png")
    plt.savefig(save_path_1, dpi=300, bbox_inches='tight')
    plt.close()

    # ==========================================
    # 图 2：实时 TTC 安全裕度 (TTC)
    # ==========================================
    plt.figure(figsize=fig_size)
    ax2 = sns.lineplot(data=df_steps, x='Time (s)', y='TTC (s)', hue='Algorithm', style='Algorithm',
                       palette=my_palette, linewidth=line_width)
    plt.axhline(2.5, color='red', linestyle='--', linewidth=2.0, label='安全红线 (TTC=2.5s)')

    plt.title('协同编队微观时序动态：碰撞时间余量 (TTC)', fontsize=title_font, fontweight='bold', pad=15)
    plt.xlabel('仿真时间 (秒)', fontsize=label_font)
    plt.ylabel('TTC (s)', fontsize=label_font)
    plt.xticks(fontsize=tick_font)
    plt.yticks(fontsize=tick_font)

    plt.legend(loc='center left', bbox_to_anchor=(1.02, 0.5), fontsize=12, title='对比算法', title_fontsize=13)

    save_path_2 = os.path.join(out_dir, "micro_ttc_academic.png")
    plt.savefig(save_path_2, dpi=300, bbox_inches='tight')
    plt.close()

    # ==========================================
    # 图 3：实时加速度波动 (Acceleration / Comfort)
    # ==========================================
    plt.figure(figsize=fig_size)
    ax3 = sns.lineplot(data=df_steps, x='Time (s)', y='Acceleration (m/s²)', hue='Algorithm', style='Algorithm',
                       palette=my_palette, linewidth=line_width)

    plt.title('协同编队微观时序动态：实时加速度波动', fontsize=title_font, fontweight='bold', pad=15)
    plt.xlabel('仿真时间 (秒)', fontsize=label_font)
    plt.ylabel('加速度 (m/s²)', fontsize=label_font)
    plt.xticks(fontsize=tick_font)
    plt.yticks(fontsize=tick_font)

    plt.legend(loc='center left', bbox_to_anchor=(1.02, 0.5), fontsize=12, title='对比算法', title_fontsize=13)

    save_path_3 = os.path.join(out_dir, "micro_accel_academic.png")
    plt.savefig(save_path_3, dpi=300, bbox_inches='tight')
    plt.close()

    print(f"✅ 三张独立的高清微观时序图已生成至: {out_dir}")


if __name__ == "__main__":
    generate_individual_timeseries_charts()
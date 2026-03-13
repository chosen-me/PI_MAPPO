import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

# ==========================================
# 顶级学术图表全局设置
# ==========================================
# 设置中文字体（兼容 Windows 和 Mac）
plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS', 'Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False
# 设置学术风格背景
sns.set_theme(style="ticks", font=['SimHei', 'Arial Unicode MS'], rc={'axes.unicode_minus': False})


def generate_individual_boxplots():
    data_path = "G:\CACC_py\ppo_4\evaluation_results_off\data\comprehensive_metrics_report.csv"
    if not os.path.exists(data_path):
        print(f"找不到数据文件: {data_path}")
        return

    df = pd.read_csv(data_path)

    # ==========================================
    # 严谨的学术指标名称（完全去除主观描述文字）
    # 格式: (DataFrame列名, Y轴标签, 图表标题, 保存文件名后缀)
    # ==========================================
    metrics = [
        ('Spacing_Error', '间距绝对误差 (m)', '稳定性分析：车间距绝对误差分布', 'spacing_error'),
        ('Speed_Error', '跟驰速度误差 (m/s)', '效率性分析：跟驰速度误差分布', 'speed_error'),
        ('Avg_Jerk', '平均加加速度 (m/s³)', '舒适性分析：平均加加速度 (Jerk) 分布', 'avg_jerk'),
        ('TTC_Below_3s_Pct', 'TTC < 3s 危险状态占比 (%)', '安全性分析：碰撞时间危险裕度占比', 'ttc_danger')
    ]

    # 统一的高级学术配色，保证与微观时序图的视觉连贯性
    my_palette = {'PI-MAPPO': '#9b59b6', 'MAPPO': '#2ecc71', 'DQN': '#e74c3c',
                  'DDPG': '#3498db', 'Traditional_CACC': '#95a5a6', 'MPC_CACC': '#f39c12'}

    out_dir = "G:\CACC_py\ppo_4\evaluation_results_off\data\evaluation_results\plots"
    os.makedirs(out_dir, exist_ok=True)

    fig_size = (10, 6)  # 完美契合 PPT 单页展示的宽屏比例

    for col, ylabel, title, filename_suffix in metrics:
        plt.figure(figsize=fig_size)

        # 绘制箱线图
        # hue='Algorithm' 配合 dodge=False，让 Seaborn 自动生成与颜色对应的图例
        ax = sns.boxplot(x='Algorithm', y=col, hue='Algorithm', data=df,
                         palette=my_palette, width=0.6, linewidth=1.8, fliersize=4, dodge=False)

        # 设置学术感标题与标签
        plt.title(title, fontsize=18, fontweight='bold', pad=15)
        plt.ylabel(ylabel, fontsize=15, fontweight='bold')
        plt.xlabel('')  # 隐藏底部的 "Algorithm" 字样，让排版更简洁

        # 调整刻度字体大小，并微微倾斜防止算法名称重叠
        plt.xticks(fontsize=13, rotation=15)
        plt.yticks(fontsize=13)

        # 智能图例：强制放置在图表正右侧外部，绝对不遮挡箱体
        plt.legend(loc='center left', bbox_to_anchor=(1.02, 0.5), fontsize=12, title='对比算法', title_fontsize=14)

        # 添加浅色水平网格线，增强数据对齐的学术质感
        plt.grid(axis='y', linestyle='--', alpha=0.6)

        # 去除顶部和右侧的边框线 (Despine)，这是顶级学术期刊图表的标志性排版
        sns.despine()

        # 自动调整边缘，确保图例外侧不被裁剪
        plt.tight_layout()

        save_path = os.path.join(out_dir, f"macro_boxplot_{filename_suffix}_academic.png")
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()

    print(f"✅ 四张独立的高清学术箱线图已生成至: {out_dir}")


if __name__ == "__main__":
    generate_individual_boxplots()
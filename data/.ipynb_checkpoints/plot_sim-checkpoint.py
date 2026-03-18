

import pandas as pd
import matplotlib.pyplot as plt
from lifelines import KaplanMeierFitter
import os

# ====================== 文件读取 ======================
# 假设 df_sim.csv 与本脚本在同一文件夹下
data_path = os.path.join(os.getcwd(), "sim_ToE_1000_123.csv")
df = pd.read_csv(data_path)

# 确认列名（假设包含 id, time, event）
assert all(col in df.columns for col in ['id', 'time', 'event']), \
    f"df_sim.csv must contain columns: id, time, event; got {df.columns}"

# ---- 折叠到 subject-level（每个受试者一行）----
def subject_time(g):
    if (g['event'] == 1).any():
        t = g.loc[g['event'].eq(1), 'time'].min()
        e = 1
    else:
        t = g['time'].max()
        e = 0
    return pd.Series({'time': t, 'event': e})

df_subj = df.sort_values(['id', 'time']).groupby('id', as_index=False).apply(subject_time)

# ====================== 参数配置 ======================
LT_years = [3, 4.5, 6]   # 可按需修改
end_year = 8.0
unit_per_year = 1.0  # time 的单位（若 time 是“天”改为 365）

LT_marks = [y * unit_per_year for y in LT_years]
end_mark = end_year * unit_per_year
tmax = df_subj['time'].max()

# ====================== KM 曲线 ======================
kmf = KaplanMeierFitter()
kmf.fit(df_subj['time'], event_observed=df_subj['event'])

fig, ax = plt.subplots(figsize=(7, 5))
kmf.plot_survival_function(ax=ax, color='darkgreen', lw=2, label='KM estimate')
ymax = ax.get_ylim()[1]

# --- 标注 landmark ---
for y, t_mark in zip(LT_years, LT_marks):
    if t_mark <= tmax:
        ax.axvline(t_mark, color='blue', linestyle='--', linewidth=1.5, label=f'LT {y:g}y')
        ax.text(t_mark, ymax * 0.82, f'LT {y:g}y', rotation=90, color='blue', ha='right', va='top')

# --- 标注终止时间 ---
if end_mark <= tmax:
    ax.axvline(end_mark, color='black', linestyle='-', linewidth=2, label=f'End {end_year:g}y')
    ax.text(end_mark, ymax * 0.74, f'End {end_year:g}y', rotation=90, color='black', ha='right', va='top')

# --- 图形样式 ---
ax.set_title('Kaplan–Meier Curve (df_sim.csv)', fontsize=13)
ax.set_xlabel('Time')
ax.set_ylabel('Survival Probability')
ax.grid(alpha=0.3)

# 去重图例
handles, labels = ax.get_legend_handles_labels()
by_label = dict(zip(labels, handles))
ax.legend(by_label.values(), by_label.keys(), loc='best')

plt.tight_layout()
plt.savefig('km_curve_df_sim.png', dpi=300, bbox_inches='tight')
plt.close()
print("✅ Kaplan–Meier curve saved as 'km_curve_df_sim.png'")

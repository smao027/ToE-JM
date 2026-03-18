import pickle
import pandas as pd
import matplotlib.pyplot as plt
from lifelines import KaplanMeierFitter

# 读取数据（按需切换）
# with open('DIVAT_sim_1000_visit_1000_long_3_seed_1.pkl', 'rb') as f:
#     data = pickle.load(f)
data = pd.read_csv('pbc.csv')
df = pd.DataFrame(data)

# ---- 折叠到 subject-level（每个受试者一行：事件取最早事件时间，否则取最后一次观察）----
def subject_time(g):
    if (g['event'] == 1).any():
        t = g.loc[g['event'].eq(1), 'time'].min()
        e = 1
    else:
        t = g['time'].max()
        e = 0
    return pd.Series({'time': t, 'event': e})

df_subj = df.sort_values(['id', 'time']).groupby('id', as_index=False).apply(subject_time)

# 分位数（基于 subject-level）
quantiles = df_subj['time'].quantile([0.25, 0.5, 0.75])

# ===== 配置：Landmark & 终止时间（单位：年）；若 time 不是“年”，把 unit_per_year 改成相应换算 =====
LT_years = [2.5, 3.0, 3.5]
end_year = 8.0
unit_per_year = 1.0   # time 单位是“年”-> 1.0；若是“天”则改为 365（或 365.25）

LT_marks = [y * unit_per_year for y in LT_years]
end_mark = end_year * unit_per_year

tmax = df_subj['time'].max()

# ====================== 直方图 ======================
plt.figure()
plt.hist(df_subj['time'], bins=30, edgecolor='black', alpha=0.7)
ymax = plt.ylim()[1]


# LT 2.5/3/3.5 年（蓝色）
for y, t_mark in zip(LT_years, LT_marks):
    if t_mark <= tmax:
        plt.axvline(t_mark, color='blue', linestyle='--', linewidth=1.5,
                    label=f'LT {y:g}y')
        plt.text(t_mark, ymax*0.82, f'LT {y:g}y', rotation=90,
                 color='blue', ha='right', va='top')

# 终止时间 8 年（黑色）
if end_mark <= tmax:
    plt.axvline(end_mark, color='black', linestyle='-', linewidth=2,
                label=f'End {end_year:g}y')
    plt.text(end_mark, ymax*0.74, f'End {end_year:g}y', rotation=90,
             color='black', ha='right', va='top')

plt.xlabel('Time')
plt.ylabel('Frequency')
plt.title('Histogram of Time to Event with Quantiles & Landmarks')

# 去重图例
handles, labels = plt.gca().get_legend_handles_labels()
by_label = dict(zip(labels, handles))
plt.legend(by_label.values(), by_label.keys())

plt.savefig('histogram_with_LTs.png', dpi=300, bbox_inches='tight')
plt.close()

# ====================== KM 曲线 ======================
kmf = KaplanMeierFitter()
kmf.fit(df_subj['time'], event_observed=df_subj['event'])

ax = kmf.plot_survival_function()
ymax = ax.get_ylim()[1]

# 分位数（红色）
# LT 2.5/3/3.5 年（蓝色）
for y, t_mark in zip(LT_years, LT_marks):
    if t_mark <= tmax:
        ax.axvline(t_mark, color='blue', linestyle='--', linewidth=1.5,
                   label=f'LT {y:g}y')
        ax.text(t_mark, ymax*0.82, f'LT {y:g}y', rotation=90,
                color='blue', ha='right', va='top')

# 终止时间 8 年（黑色）
if end_mark <= tmax:
    ax.axvline(end_mark, color='black', linestyle='-', linewidth=2,
               label=f'End {end_year:g}y')
    ax.text(end_mark, ymax*0.74, f'End {end_year:g}y', rotation=90,
            color='black', ha='right', va='top')

ax.set_title('Kaplan–Meier Curve with Quantiles & Landmarks')
ax.set_xlabel('Time')
ax.set_ylabel('Survival Probability')

# 去重图例
handles, labels = ax.get_legend_handles_labels()
by_label = dict(zip(labels, handles))
ax.legend(by_label.values(), by_label.keys())

plt.savefig('km_curve_with_LTs.png', dpi=300, bbox_inches='tight')
plt.close()

import pickle
import pandas as pd
import matplotlib.pyplot as plt
from lifelines import KaplanMeierFitter

# 读取数据
with open('DIVAT_sim_1000_visit_1000_long_3_seed_1_censor_rate_0.59.pkl', 'rb') as f:
     data = pickle.load(f)
df = pd.DataFrame(data)

# ---- 关键：折叠为 subject-level ----
def subject_time(g):
    # 若有事件，取最早的事件时间；否则取最后一次观察（删失）
    if (g['event'] == 1).any():
        t = g.loc[g['event'].eq(1), 'time'].min()
        e = 1
    else:
        t = g['time'].max()
        e = 0
    return pd.Series({'time': t, 'event': e})

df_subj = df.sort_values(['id','time']).groupby('id', as_index=False).apply(subject_time)

print(df_subj.head())   # 每个 id 仅一行

# 分位数基于“每个受试者一行”的数据
quantiles = df_subj['time'].quantile([0.25, 0.35, 0.5])
year_unit = 182.5  # 如单位不是天，请按你的数据调整

# -------- 直方图（每个 patient 只计一次）--------
plt.figure()
plt.hist(df_subj['time'], bins=30, edgecolor='black', alpha=0.7)

ymax = plt.ylim()[1]
tmax = df_subj['time'].max()

# 分位数竖线
for q_level, q_value in quantiles.items():
    plt.axvline(q_value, color='red', linestyle='--', linewidth=1,
                label=f'{int(q_level*100)}% quantile')
    plt.text(q_value, ymax*0.9, f'{int(q_level*100)}%', rotation=90,
             color='red', ha='right', va='top')

# —— 终止时间线（t = 7500）——
end_t = 1200
plt.axvline(end_t, color='blue', linewidth=2, label='End time = 1200')
plt.text(end_t, ymax*0.82, 'End (1200)', rotation=90, color='blue', va='bottom', ha='left')

plt.xlabel('Time')
plt.ylabel('Frequency')
plt.title('Histogram of Time to Event with Quantile Landmarks')
plt.legend()
plt.savefig('histogram_0.59.png', dpi=300, bbox_inches='tight')
plt.close()


# -------- Kaplan–Meier（每个受试者一行）--------
kmf = KaplanMeierFitter()
kmf.fit(df_subj['time'], event_observed=df_subj['event'])

ax = kmf.plot_survival_function()
ymax = ax.get_ylim()[1]

# 分位数竖线
for q_level, q_value in quantiles.items():
    ax.axvline(q_value, linestyle='--', color='red',
               label=f'{int(q_level*100)}% quantile')
    ax.text(q_value, ymax*0.9, f'{int(q_level*100)}%', rotation=90,
            color='red', ha='right', va='top')

# —— 终止时间线（t = 7500）——
end_t = 1200
ax.axvline(end_t, color='blue', linewidth=2, label='End time = 1200')
ax.text(end_t, ymax*0.82, 'End (1200)', rotation=90, color='blue', va='bottom', ha='left')

ax.set_title('Kaplan–Meier Curve with Quantile Landmarks')
ax.set_xlabel('Time')
ax.set_ylabel('Survival Probability')
ax.legend()
plt.savefig('km_curve_0.59.png', dpi=300, bbox_inches='tight')
plt.close()


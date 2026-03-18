# # sim_binomial_visits.py
# import numpy as np
# import pandas as pd
# import scipy.integrate as integrate
# import scipy.optimize as optimize
# import argparse

# def simulate_toe_base(
#     I,
#     miss_rate=0.10,
#     opt="none",
#     seed=None,
#     p_visit=0.5,
#     VISIT_STEP=0.5,
#     censor_rate = 0.2,
#     visit_type = 'binomial'
# ):
#     """
#     Joint-model 风格模拟（精简版，无 thinning） + 逻辑回归标签版本：
#     1) inverse-CDF 生成事件时间 Ti（允许 nonPH 用数值积分）。
#     2) 删失 C ~ Exponential(lam_c)，观察终止时刻为 C（注意：不再用 min(Ti, C) 作为访视上限）。
#     3) 在 [0, C) 内以固定步长 VISIT_STEP 形成档期，按二项模型抽取实际访视，基线 t=0 必有一次访视。
#     4) 生成纵向 Y，并给出 S_i(t)（true survival prob）。
#     5) **逻辑回归式事件标签**：若 Ti < C，则该受试者所有行的 event = 1；否则全为 0。

#     返回
#     ----
#     DataFrame：逐访视一行，含 id/visit/obstime/Y1..Y3/X1..X2/time/event/event_time/true_prob 等。
#     """
#     if seed is not None:
#         np.random.seed(seed)

#     # ===== 纵向子模型参数 =====
#     beta0 = np.array([1.5, 2.0, 0.5])
#     beta1 = np.array([2.0, -1.0, 1.0])
#     betat = np.array([1.5, -1.0, 0.6])   # Y(t) 的时间系数
#     b_var = np.array([1.0, 1.5, 2.0])
#     e_var = np.array([1.0, 1.0, 1.0])
#     rho   = np.array([-0.2, 0.1, -0.3])

#     b_Sigma = np.diag(b_var)
#     b_Sigma[0,1] = b_Sigma[1,0] = np.sqrt(b_var[0]*b_var[1]) * rho[0]
#     b_Sigma[0,2] = b_Sigma[2,0] = np.sqrt(b_var[0]*b_var[2]) * rho[1]
#     b_Sigma[1,2] = b_Sigma[2,1] = np.sqrt(b_var[1]*b_var[2]) * rho[2]

#     X = np.random.normal(3, 1, size=I)
#     ranef = np.random.multivariate_normal(mean=[0,0,0], cov=b_Sigma, size=I)
#     mean_long = beta0 + np.outer(X, beta1)
#     eta_long0 = mean_long + ranef  # I x 3

#     # ===== 生存子模型 =====
#     if opt in ("none", "nonph"):
#         gamma = np.array([-4.0, -2.0])
#         alpha = np.array([0.2, -0.2, 0.4])
#         x1 = np.random.binomial(n=1, p=0.5, size=I)
#         x2 = np.random.normal(size=I)
#         W  = np.stack((x1, x2), axis=1)
#         base_X = W.copy()
#     elif opt == "interaction":
#         gamma = np.array([-4.0, -2.0, 3.0])
#         alpha = np.array([0.2, -0.2, 0.4])
#         x1 = np.random.binomial(n=1, p=0.5, size=I)
#         x2 = np.random.normal(size=I)
#         x3 = x1 * x2
#         W  = np.stack((x1, x2, x3), axis=1)
#         base_X = np.stack((x1, x2), axis=1)
#     else:
#         raise ValueError("opt must be 'none', 'interaction', or 'nonph'.")

#     eta_surv = W @ gamma + (eta_long0 @ alpha)  # I
#     scale_h  = np.exp(-7.0)                     # hazard scale（用于 S_i）
#     alpha_beta = float(alpha @ betat)           # 与时间的线性组合系数

#     # ===== 个体生存函数 S_i + 事件时间 Ti（inverse-CDF）=====
#     def S_i(tau, i):
#         if opt in ("none", "interaction"):
#             # h_i(t) = scale_h * exp(eta_surv[i] + alpha_beta * t)
#             A = scale_h * np.exp(eta_surv[i])
#             if abs(alpha_beta) < 1e-12:
#                 H = A * float(tau)
#             else:
#                 H = A * (np.exp(alpha_beta * float(tau)) - 1.0) / alpha_beta
#             return np.exp(-H)
#         else:
#             # nonph：数值积分
#             integrand = lambda u: scale_h * np.exp(eta_surv[i] + 3.0*x2[i]*np.sin(u) + alpha_beta*u)
#             H = integrate.quad(integrand, 0.0, float(tau), limit=200)[0]
#             return np.exp(-H)

#     U = np.random.uniform(size=I)
#     Ti = np.empty(I); Ti[:] = np.nan
#     for i in range(I):
#         f = lambda t: U[i] - S_i(t, i)   # 解 S_i(t) = U
#         Ti[i] = optimize.brentq(f, 0.0, 100.0)

#     # ===== 删失与观察上限 =====
    
#     if abs(censor_rate - 0.2) < 1e-8:
#         lam_c = 0.05   
#         C = np.random.exponential(scale=1/lam_c, size=I)+3
#     if abs(censor_rate - 0.33) < 1e-8:
#         lam_c = 0.1   
#         C = np.random.exponential(scale=1/lam_c, size=I)+3
#     elif abs(censor_rate - 0.4) < 1e-8:
#         lam_c = 0.13  
#         C = np.random.exponential(scale=1/lam_c, size=I)+3
#     elif abs(censor_rate - 0.6) < 1e-8:
#         lam_c = 0.18 
#         C = np.random.exponential(scale=1/lam_c, size=I)+1
    
#     # ---- 逻辑回归风格事件标签（个体常数）----
#     event_subject = (Ti < C).astype(int)   # NEW: 受试者是否曾发生事件（Ti < C）

#     # ===== 固定档期 + 二项模型生成访视（直到 C，而非 T_stop）=====
#         # ===== 固定档期 + 二项模型生成访视（直到事件或删失的最早时刻）=====
#     records = []
#     for i in range(I):
#         # 访视上限 = min(事件时间, 删失时间)，无事件则为 C[i]
#         bound = float(min(Ti[i], C[i]))

#         # 基线访问（t=0）
#         mu0  = eta_long0[i]
#         eps0 = np.random.multivariate_normal([0,0,0], np.diag(e_var))
#         Y0   = mu0 + eps0
#         records.append({
#             "id": i, "visit": 0, "obstime": 0.0,
#             "Y1": Y0[0], "Y2": Y0[1], "Y3": Y0[2],
#             "X1": base_X[i,0], "X2": base_X[i,1] if base_X.shape[1] >= 2 else np.nan,
#             "time": float(C[i]),                 # 仍存删失时间
#             "event": int(event_subject[i]),      # 个体级常数标签
#             "event_time": float(Ti[i]),
#             "true_prob": float(S_i(0.0, i))
#         })

#         # 候选档期（不含终止时刻）
#         if bound > 0:
#             candidate_times = np.arange(VISIT_STEP, bound - 1e-12, VISIT_STEP)
#         else:
#             candidate_times = np.array([], dtype=float)

#         n_slots = len(candidate_times)
#         if n_slots > 0:
#             if visit_type == 'all':
#                 chosen_times = candidate_times.copy()
        
#             else:
#                 # 原逻辑：先抽 K
#                 K = np.random.binomial(n=n_slots, p=p_visit)
#                 K = int(min(K, n_slots))
        
#                 if K > 0:
#                     if visit_type == 'binomial':
#                         pick_idx = np.random.choice(n_slots, size=K, replace=False)
#                         chosen_times = np.sort(candidate_times[pick_idx])
        
#                     elif visit_type == 'continuous':
#                         chosen_times = np.sort(
#                             np.random.uniform(low=0.0, high=bound, size=K)
#                         )
        
#                     else:
#                         raise ValueError(f"Unknown visit_type: {visit_type}")
#                 else:
#                     chosen_times = np.array([], dtype=float)
#         else:
#             chosen_times = np.array([], dtype=float)

#         # 逐次访问生成纵向观测
#         v_idx = 1
#         for s_visit in chosen_times:
#             mu  = eta_long0[i] + betat * s_visit
#             eps = np.random.multivariate_normal([0,0,0], np.diag(e_var))
#             Y   = mu + eps
#             if miss_rate > 0:
#                 miss_mask = (np.random.uniform(size=3) < miss_rate)
#                 Y[miss_mask] = np.nan

#             records.append({
#                 "id": i, "visit": v_idx, "obstime": float(s_visit),
#                 "Y1": Y[0], "Y2": Y[1], "Y3": Y[2],
#                 "X1": base_X[i,0], "X2": base_X[i,1] if base_X.shape[1] >= 2 else np.nan,
#                 "time": float(C[i]),
#                 "event": int(event_subject[i]),
#                 "event_time": float(Ti[i]),
#                 "true_prob": float(S_i(s_visit, i))
#             })
#             v_idx += 1

#         # ---------- 兜底：只有一次访视(仅基线) 且 发生事件 时，补一条在事件时刻的访视 ----------
#         # NEW: if only baseline visit and event occurred, add one visit exactly at Ti
#         if (v_idx == 1) and (Ti[i] > 0.0):
#             s_visit = float(np.minimum(Ti[i], C[i]))
#             mu  = eta_long0[i] + betat * s_visit
#             eps = np.random.multivariate_normal([0,0,0], np.diag(e_var))
#             Y   = mu + eps
#             if miss_rate > 0:
#                 miss_mask = (np.random.uniform(size=3) < miss_rate)
#                 Y[miss_mask] = np.nan

#             records.append({
#                 "id": i, "visit": v_idx, "obstime": s_visit,
#                 "Y1": Y[0], "Y2": Y[1], "Y3": Y[2],
#                 "X1": base_X[i,0], "X2": base_X[i,1] if base_X.shape[1] >= 2 else np.nan,
#                 "time": float(C[i]),
#                 "event": int(event_subject[i]),
#                 "event_time": float(Ti[i]),
#                 "true_prob": float(S_i(s_visit, i))
#             })
#             v_idx += 1

#     data = pd.DataFrame.from_records(records)
#     data["censor_time"] = data["time"]  # 原来的删失时间 (C)
    
#     # 按 id 取每个受试者的最后一次访视时间
#     last_visit = data.groupby("id")["obstime"].transform("max")

#     # 将 time 改成最后一次观测时间
#     data["time"] = np.minimum(data["event_time"], data["censor_time"])
#     true_records = []
#     for i in range(I):
#         # 每半年（VISIT_STEP）生成直到 max(Ti, C[i])
#         max_time = 15
#         full_times = np.arange(0.0, max_time + 1e-8, VISIT_STEP)

#         for t in full_times:
#             true_records.append({
#                 "id": i,
#                 "obstime": float(t),
#                 "predtime": float(t),
#                 "true_prob": float(S_i(t, i))
#             })

#     true_df = pd.DataFrame(true_records)
#     return data, true_df



# if __name__ == "__main__":
#     source = "ToE"
#     parser = argparse.ArgumentParser()
#     parser.add_argument('--I', type=int, default=1000, help='Number of subjects')
#     parser.add_argument('--miss_rate', type=float, default=0.0, help='Missing rate for longitudinal data')
#     parser.add_argument('--opt', type=str, default='none', choices=['none', 'interaction', 'nonph'], help='Model option')
#     parser.add_argument('--seed', type=int, default=123, help='Random seed')
#     parser.add_argument('--p_visit', type=float, default=0.7, help='Per-slot visit probability (Bernoulli/Binomial)')
#     parser.add_argument('--visit_step', type=float, default=0.5, help='Visit slot step (years), e.g., 0.5 = half-year')
#     parser.add_argument('--c_low', type=float, default=1.0, help='(unused; kept for compatibility) Lower bound of censoring time')
#     parser.add_argument('--c_high', type=float, default=15.0, help='(unused; kept for compatibility) Upper bound of censoring time')
#     parser.add_argument('--censor_rate', type=float, default=0.2, help='Censoring rate level (0.2, 0.4, 0.6)')
#     parser.add_argument('--visit_type', type=str, default='binomial', help='Fixed visit interval or continuous time binomial or continuous')
  
#     args = parser.parse_args()
#     valid_rates = {0.2, 0.33, 0.4, 0.6}
#     if args.censor_rate not in valid_rates:
#         raise ValueError(
#             f"Invalid censor_rate={args.censor_rate}. "
#             f"Allowed values are only 0.2, 0.33, 0.4, or 0.6."
#         )
#     df, true_df = simulate_toe_base(
#         I=args.I,
#         miss_rate=args.miss_rate,
#         opt=args.opt,
#         seed=args.seed,
#         p_visit=args.p_visit,
#         VISIT_STEP=args.visit_step,
#         censor_rate=args.censor_rate,
#         visit_type=args.visit_type
#     )

#     print(df.head())
#     print("N subjects:", df["id"].nunique())

#     # 由于 event 是个体常数，这里用 drop_duplicates 更直观
#     per_id = (
#         df.drop_duplicates("id")[["id", "event", "event_time", "time"]]
#     )
#     print("Censor rate (by id):", 1.0 - per_id["event"].mean())

#     print("=== Sample size (subjects) ===")
#     print(len(per_id))

#     print("\n=== Number of visits per subject ===")
#     print(df.groupby("id")["obstime"].count().describe())

#     print("\n=== Survival/stop time per subject ===")
#     print(per_id["time"].describe())

#     event_rate = per_id["event"].mean()
#     print(f"\nEvent rate: {event_rate:.3f}")
#     print(f"Censor rate: {1 - event_rate:.3f}")

#     outpath = f"./data/sim_{source}_{args.I}_{args.visit_type}_{args.seed}.csv"
#     df.to_csv(outpath, index=False)
#     print("Saved to:", outpath)


# sim_binomial_visits.py
import numpy as np
import pandas as pd
import scipy.integrate as integrate
import scipy.optimize as optimize
import argparse

def simulate_toe_base(
    I,
    miss_rate=0.10,
    opt="none",
    seed=None,
    p_visit=0.5,
    VISIT_STEP=0.5,
    censor_rate = 0.2,
    visit_type = 'binomial'
):
    """
    Joint-model 风格模拟（精简版，无 thinning） + 逻辑回归标签版本：
    1) inverse-CDF 生成事件时间 Ti（允许 nonPH 用数值积分）。
    2) 删失 C ~ Exponential(lam_c)，观察终止时刻为 C（注意：不再用 min(Ti, C) 作为访视上限）。
    3) 在 [0, C) 内以固定步长 VISIT_STEP 形成档期，按二项模型抽取实际访视，基线 t=0 必有一次访视。
    4) 生成纵向 Y，并给出 S_i(t)（true survival prob）。
    5) **逻辑回归式事件标签**：若 Ti < C，则该受试者所有行的 event = 1；否则全为 0。

    返回
    ----
    DataFrame：逐访视一行，含 id/visit/obstime/Y1..Y3/X1..X2/time/event/event_time/true_prob 等。
    """
    if seed is not None:
        np.random.seed(seed)

    # ===== 纵向子模型参数 =====
    beta0 = np.array([1.5, 2.0, 0.5])
    beta1 = np.array([2.0, -1.0, 1.0])
    betat = np.array([1.5, -1.0, 0.6])   # Y(t) 的时间系数
    b_var = np.array([1.0, 1.5, 2.0])
    e_var = np.array([1.0, 1.0, 1.0])
    rho   = np.array([-0.2, 0.1, -0.3])

    b_Sigma = np.diag(b_var)
    b_Sigma[0,1] = b_Sigma[1,0] = np.sqrt(b_var[0]*b_var[1]) * rho[0]
    b_Sigma[0,2] = b_Sigma[2,0] = np.sqrt(b_var[0]*b_var[2]) * rho[1]
    b_Sigma[1,2] = b_Sigma[2,1] = np.sqrt(b_var[1]*b_var[2]) * rho[2]

    X = np.random.normal(3, 1, size=I)
    ranef = np.random.multivariate_normal(mean=[0,0,0], cov=b_Sigma, size=I)
    mean_long = beta0 + np.outer(X, beta1)
    eta_long0 = mean_long + ranef  # I x 3

    # ===== 生存子模型 =====
    if opt in ("none", "nonph"):
        gamma = np.array([-4.0, -2.0])
        alpha = np.array([0.2, -0.2, 0.4])
        x1 = np.random.binomial(n=1, p=0.5, size=I)
        x2 = np.random.normal(size=I)
        W  = np.stack((x1, x2), axis=1)
        base_X = W.copy()
    elif opt == "interaction":
        gamma = np.array([-4.0, -2.0, 3.0])
        alpha = np.array([0.2, -0.2, 0.4])
        x1 = np.random.binomial(n=1, p=0.5, size=I)
        x2 = np.random.normal(size=I)
        x3 = x1 * x2
        W  = np.stack((x1, x2, x3), axis=1)
        base_X = np.stack((x1, x2), axis=1)
    elif opt == "nonlinear":
        gamma = np.array([-4.0, -2.0])
        gamma2 = np.array([0.5, 0.3])
        alpha = np.array([0.2, -0.2, 0.4])
        x1 = np.random.binomial(n=1, p=0.5, size=I)
        x2 = np.random.normal(size=I)
        W  = np.stack((x1, x2), axis=1)
        base_X = W.copy()
        Z = X 

    else:
        raise ValueError("opt must be 'none', 'interaction', or 'nonph'.")

    eta_surv = W @ gamma + (eta_long0 @ alpha)  # I
    if opt == "nonlinear":
        eta_surv0 = beta0 + np.outer(np.sin(Z), beta1) + ranef
        eta_surv = W @ gamma + ((W**2) @ gamma2) + (eta_surv0 @ alpha)
    scale_h  = np.exp(-7.0)                     # hazard scale（用于 S_i）
    alpha_beta = float(alpha @ betat)           # 与时间的线性组合系数
    
    # ===== 个体生存函数 S_i + 事件时间 Ti（inverse-CDF）=====
    def S_i(tau, i):
        if opt in ("none", "interaction", "nonlinear"):
            # h_i(t) = scale_h * exp(eta_surv[i] + alpha_beta * t)
            A = scale_h * np.exp(eta_surv[i])
            if abs(alpha_beta) < 1e-12:
                H = A * float(tau)
            else:
                H = A * (np.exp(alpha_beta * float(tau)) - 1.0) / alpha_beta
            return np.exp(-H)
        else:
            # nonph：数值积分
            g
            integrand = lambda u: scale_h * np.exp(eta_surv[i] + 3.0*x2[i]*np.sin(u) + alpha_beta*u)
            H = integrate.quad(integrand, 0.0, float(tau), limit=200)[0]
            return np.exp(-H)

    U = np.random.uniform(size=I)
    Ti = np.empty(I); Ti[:] = np.nan
    for i in range(I):
        f = lambda t: U[i] - S_i(t, i)   # 解 S_i(t) = U
        Ti[i] = optimize.brentq(f, 0.0, 100.0)

    # ===== 删失与观察上限 =====
    
    if abs(censor_rate - 0.2) < 1e-8:
        lam_c = 0.05   
        C = np.random.exponential(scale=1/lam_c, size=I)+3
    if abs(censor_rate - 0.33) < 1e-8:
        lam_c = 0.1   
        C = np.random.exponential(scale=1/lam_c, size=I)+3
    elif abs(censor_rate - 0.4) < 1e-8:
        lam_c = 0.13  
        C = np.random.exponential(scale=1/lam_c, size=I)+3
    elif abs(censor_rate - 0.6) < 1e-8:
        lam_c = 0.18 
        C = np.random.exponential(scale=1/lam_c, size=I)+1
    
    # ---- 逻辑回归风格事件标签（个体常数）----
    event_subject = (Ti < C).astype(int)   # NEW: 受试者是否曾发生事件（Ti < C）

    # ===== 固定档期 + 二项模型生成访视（直到 C，而非 T_stop）=====
        # ===== 固定档期 + 二项模型生成访视（直到事件或删失的最早时刻）=====
    records = []
    for i in range(I):
        # 访视上限 = min(事件时间, 删失时间)，无事件则为 C[i]
        bound = float(min(Ti[i], C[i]))

        # 基线访问（t=0）
        mu0  = eta_long0[i]
        eps0 = np.random.multivariate_normal([0,0,0], np.diag(e_var))
        Y0   = mu0 + eps0
        records.append({
            "id": i, "visit": 0, "obstime": 0.0,
            "Y1": Y0[0], "Y2": Y0[1], "Y3": Y0[2],
            "X1": base_X[i,0], "X2": base_X[i,1] if base_X.shape[1] >= 2 else np.nan,
            "time": float(C[i]),                 # 仍存删失时间
            "event": int(event_subject[i]),      # 个体级常数标签
            "event_time": float(Ti[i]),
            "true_prob": float(S_i(0.0, i))
        })

        # 候选档期（不含终止时刻）
        if bound > 0:
            candidate_times = np.arange(VISIT_STEP, bound - 1e-12, VISIT_STEP)
        else:
            candidate_times = np.array([], dtype=float)

        n_slots = len(candidate_times)
        if n_slots > 0:
            if visit_type == 'all':
                chosen_times = candidate_times.copy()
        
            else:
                # 原逻辑：先抽 K
                K = np.random.binomial(n=n_slots, p=p_visit)
                K = int(min(K, n_slots))
        
                if K > 0:
                    if visit_type == 'binomial':
                        pick_idx = np.random.choice(n_slots, size=K, replace=False)
                        chosen_times = np.sort(candidate_times[pick_idx])
        
                    elif visit_type == 'continuous':
                        chosen_times = np.sort(
                            np.random.uniform(low=0.0, high=bound, size=K)
                        )
        
                    else:
                        raise ValueError(f"Unknown visit_type: {visit_type}")
                else:
                    chosen_times = np.array([], dtype=float)
        else:
            chosen_times = np.array([], dtype=float)

        # 逐次访问生成纵向观测
        v_idx = 1
        for s_visit in chosen_times:
            mu  = eta_long0[i] + betat * s_visit
            eps = np.random.multivariate_normal([0,0,0], np.diag(e_var))
            Y   = mu + eps
            if miss_rate > 0:
                miss_mask = (np.random.uniform(size=3) < miss_rate)
                Y[miss_mask] = np.nan

            records.append({
                "id": i, "visit": v_idx, "obstime": float(s_visit),
                "Y1": Y[0], "Y2": Y[1], "Y3": Y[2],
                "X1": base_X[i,0], "X2": base_X[i,1] if base_X.shape[1] >= 2 else np.nan,
                "time": float(C[i]),
                "event": int(event_subject[i]),
                "event_time": float(Ti[i]),
                "true_prob": float(S_i(s_visit, i))
            })
            v_idx += 1

        # ---------- 兜底：只有一次访视(仅基线) 且 发生事件 时，补一条在事件时刻的访视 ----------
        # NEW: if only baseline visit and event occurred, add one visit exactly at Ti
        if (v_idx == 1) and (Ti[i] > 0.0):
            s_visit = float(Ti[i])  # 事件时刻；必定 <= bound
            mu  = eta_long0[i] + betat * s_visit
            eps = np.random.multivariate_normal([0,0,0], np.diag(e_var))
            Y   = mu + eps
            if miss_rate > 0:
                miss_mask = (np.random.uniform(size=3) < miss_rate)
                Y[miss_mask] = np.nan

            records.append({
                "id": i, "visit": v_idx, "obstime": s_visit,
                "Y1": Y[0], "Y2": Y[1], "Y3": Y[2],
                "X1": base_X[i,0], "X2": base_X[i,1] if base_X.shape[1] >= 2 else np.nan,
                "time": float(C[i]),
                "event": int(event_subject[i]),
                "event_time": float(Ti[i]),
                "true_prob": float(S_i(s_visit, i))
            })
            v_idx += 1

    data = pd.DataFrame.from_records(records)
    data["censor_time"] = data["time"]  # 原来的删失时间 (C)
    data["time"] = np.minimum(data["event_time"], data["censor_time"])  # 现为 stop_time
    # 按 id 取每个受试者的最后一次访视时间
    last_visit = data.groupby("id")["obstime"].transform("max")
    # data["time"] = last_visit
    true_records = []
    for i in range(I):
        # 每半年（VISIT_STEP）生成直到 max(Ti, C[i])
        max_time = 15
        full_times = np.arange(0.0, max_time + 1e-8, VISIT_STEP)

        for t in full_times:
            true_records.append({
                "id": i,
                "obstime": float(t),
                "predtime": float(t),
                "true_prob": float(S_i(t, i))
            })

    true_df = pd.DataFrame(true_records)
    return data, true_df



if __name__ == "__main__":
    source = "ToE"
    parser = argparse.ArgumentParser()
    parser.add_argument('--I', type=int, default=1000, help='Number of subjects')
    parser.add_argument('--miss_rate', type=float, default=0.0, help='Missing rate for longitudinal data')
    parser.add_argument('--opt', type=str, default='none', choices=['none', 'interaction', 'nonph', 'nonlinear'], help='Model option')
    parser.add_argument('--seed', type=int, default=123, help='Random seed')
    parser.add_argument('--p_visit', type=float, default=0.7, help='Per-slot visit probability (Bernoulli/Binomial)')
    parser.add_argument('--visit_step', type=float, default=0.5, help='Visit slot step (years), e.g., 0.5 = half-year')
    parser.add_argument('--c_low', type=float, default=1.0, help='(unused; kept for compatibility) Lower bound of censoring time')
    parser.add_argument('--c_high', type=float, default=15.0, help='(unused; kept for compatibility) Upper bound of censoring time')
    parser.add_argument('--censor_rate', type=float, default=0.2, help='Censoring rate level (0.2, 0.4, 0.6)')
    parser.add_argument('--visit_type', type=str, default='binomial', help='Fixed visit interval or continuous time binomial or continuous')
  
    args = parser.parse_args()
    valid_rates = {0.2, 0.33, 0.4, 0.6}
    if args.censor_rate not in valid_rates:
        raise ValueError(
            f"Invalid censor_rate={args.censor_rate}. "
            f"Allowed values are only 0.2, 0.33, 0.4, or 0.6."
        )
    df, true_df = simulate_toe_base(
        I=args.I,
        miss_rate=args.miss_rate,
        opt=args.opt,
        seed=args.seed,
        p_visit=args.p_visit,
        VISIT_STEP=args.visit_step,
        censor_rate=args.censor_rate,
        visit_type=args.visit_type
    )

    print(df.head())
    print("N subjects:", df["id"].nunique())

    # 由于 event 是个体常数，这里用 drop_duplicates 更直观
    per_id = (
        df.drop_duplicates("id")[["id", "event", "event_time", "time"]]
    )
    print("Censor rate (by id):", 1.0 - per_id["event"].mean())

    print("=== Sample size (subjects) ===")
    print(len(per_id))

    print("\n=== Number of visits per subject ===")
    print(df.groupby("id")["obstime"].count().describe())

    print("\n=== Survival/stop time per subject ===")
    print(per_id["time"].describe())

    event_rate = per_id["event"].mean()
    print(f"\nEvent rate: {event_rate:.3f}")
    print(f"Censor rate: {1 - event_rate:.3f}")

    outpath = f"./data/sim_{source}_{args.I}_{args.visit_type}_{args.censor_rate}_{args.opt}_{args.seed}.csv"
    df.to_csv(outpath, index=False)
    print("Saved to:", outpath)


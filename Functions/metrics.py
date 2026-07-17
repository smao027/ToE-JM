import torch
import numpy as np

from lifelines import KaplanMeierFitter

import os



def get_integrated(x, times):
    x = np.asarray(x, dtype=float)
    times = np.asarray(times, dtype=float)

    mask = ~np.isnan(x)               
    if mask.sum() < 2:                # 
        return np.nan

    area = np.trapz(x[mask], times[mask])
    return area / (times[mask][-1] - times[mask][0])


def MSE(y, yhat):
    mse = np.square(y-yhat)
    mse = np.nanmean(mse, axis=1) # average over time
    mse = np.nanmean(mse, axis=0) # average over subj
    return mse

    #censor time, death time 
    
def brier_fast(preds,events,times,kmf_c,LT,pred_times):

    batch_size,length = len(events),len(pred_times)
    events = np.asarray(events).reshape(-1).astype(bool)
    LT_factor = kmf_c.predict(LT)

 
    w1 = np.zeros([batch_size,length],dtype=np.float32)
    w2 = np.zeros([batch_size,length],dtype=np.float32)

    G1 = np.zeros([batch_size,length],dtype=np.float32)
    G2 = np.zeros([batch_size,length],dtype=np.float32)
    event_mat = np.repeat(events.reshape(-1,1),repeats=length,axis=1)
    times_mat = np.repeat(times.reshape(-1,1),repeats=length,axis=1)
    pred_times_mat = np.repeat(pred_times.reshape(1,-1),repeats=batch_size,axis=0)

    w1[(times_mat<=pred_times_mat) & (event_mat)] = 1
    
    G1= np.repeat((kmf_c.predict(times-1e-9).to_numpy() / LT_factor).reshape(-1,1),repeats=length,axis=1)
    w2[times_mat>pred_times_mat] = 1


    G2 = np.repeat((kmf_c.predict(pred_times).to_numpy() / LT_factor).reshape(1,-1),repeats=batch_size,axis=0)
    #epsilon = 1e-8

    #I will check the NA situation happens. check value of kmf_c, G1 or G2 is 0  kmf_c.predict(pred_times).
    
    #B_score = np.mean((w1*preds**2/(G1 + epsilon) + w2*(1-preds)**2/(G2 + epsilon)), axis=0)
    contribution = (w1*preds**2/G1 + w2*(1-preds)**2/G2)
    at_risk_mask = w1+w2 > 0
    contribution = np.where(at_risk_mask, contribution, 0.0)
    # B_score = np.nanmean(contribution, axis=0)
    B_score = np.nansum(contribution, axis = 0)/batch_size
    # B_score = np.nanmean((w1*preds**2/G1 + w2*(1-preds)**2/G2),axis=0)
    return B_score



def AUC(
    surv_pred,
    event,
    time,
    pred_times,
    span=0.05,
    h=None,
    kernel_type="uniform",
):
    """
    Python approximation of R tdROC empirical AUC.

    Parameters
    ----------
    surv_pred : array-like, shape (n, m) or (n,)
        Predicted survival probabilities.
    event : array-like, shape (n,)
        1 = event observed, 0 = censored
    time : array-like, shape (n,)
        Observed event/censoring times
    pred_times : array-like, shape (m,)
        Prediction times tau
    span : float
        Proportion of nearest neighbors used when h is None
    h : float or None
        Kernel bandwidth
    kernel_type : {"uniform", "Epanichnekov", "normal"}

    Returns
    -------
    aucs : np.ndarray, shape (m,)
    iauc : float
    """
    surv_pred = np.asarray(surv_pred, dtype=float)
    event = np.asarray(event, dtype=int).reshape(-1)
    time = np.asarray(time, dtype=float).reshape(-1)
    pred_times = np.asarray(pred_times, dtype=float).reshape(-1)

    if surv_pred.ndim == 1:
        surv_pred = surv_pred[:, None]

    n, m = surv_pred.shape

    if len(event) != n or len(time) != n:
        raise ValueError("Shape mismatch among surv_pred, event, and time.")
    if len(pred_times) != m:
        raise ValueError("pred_times length must match surv_pred.shape[1].")

    aucs = np.empty(m, dtype=float)
    aucs[:] = np.nan

    for j, tau in enumerate(pred_times):
        # tdROC uses X = risk score, larger means higher risk
        X = 1.0 - surv_pred[:, j]

        # Step 1: construct tdROC positive weights
        positive = np.zeros(n, dtype=float)

        for i in range(n):
            if time[i] > tau:
                positive[i] = 0.0

            elif time[i] <= tau and event[i] == 1:
                positive[i] = 1.0

            else:
                # censored before tau:
                # positive[i] = 1 - S(tau | X≈Xi) / S(time[i] | X≈Xi)

                # calc.kw
                if h is None and span is not None:
                    tmp0 = np.abs(X - X[i])
                    tmp1 = np.sort(tmp0)
                    k = int(np.ceil(n * span))
                    k = max(1, min(k, n))
                    tmp2 = tmp1[k - 1]
                    kw = (tmp0 <= tmp2).astype(float)

                elif h is not None:
                    x_new = (X - X[i]) / h

                    if kernel_type == "uniform":
                        kw = (np.abs(x_new) <= 1).astype(float) / (2 * h)
                    elif kernel_type == "Epanichnekov":
                        kw = 0.75 * (1 - x_new * x_new) * (np.abs(x_new) <= 1).astype(float) / h
                    else:
                        kw = (1 / np.sqrt(2 * np.pi)) * np.exp(-0.5 * x_new**2) / h
                else:
                    raise ValueError("Either span or h must be specified.")

                # weighted Kaplan-Meier at time[i] and tau
                eval_times = np.array([time[i], tau], dtype=float)

                uniq_event_times = np.sort(np.unique(time[event == 1]))
                S = 1.0
                surv_step_times = []
                surv_step_vals = []

                for t_ev in uniq_event_times:
                    at_risk = np.sum(kw[time >= t_ev])
                    d = np.sum(kw[(time == t_ev) & (event == 1)])

                    if at_risk > 0:
                        S *= (1.0 - d / at_risk)

                    surv_step_times.append(t_ev)
                    surv_step_vals.append(S)

                surv_step_times = np.asarray(surv_step_times, dtype=float)
                surv_step_vals = np.asarray(surv_step_vals, dtype=float)

                tmp_surv = np.ones(2, dtype=float)
                for z, et in enumerate(eval_times):
                    idx = np.searchsorted(surv_step_times, et, side="right") - 1
                    if idx >= 0:
                        tmp_surv[z] = surv_step_vals[idx]
                    else:
                        tmp_surv[z] = 1.0

                s_yi = max(tmp_surv[0], 1e-8)
                s_tau = tmp_surv[1]

                positive[i] = 1.0 - s_tau / s_yi
                positive[i] = min(max(positive[i], 0.0), 1.0)

        # Step 2: empirical AUC following AUC_calc2 with W2 = 0
        Xi = X[:, None]
        Xj = X[None, :]
        comp = (Xi > Xj).astype(float) + 0.5 * (Xi == Xj).astype(float)

        W1_i = positive[:, None]
        W1_j = positive[None, :]
        pair_w = W1_i * (1.0 - W1_j)

        denom = np.sum(pair_w)
        if denom <= 0:
            aucs[j] = np.nan
        else:
            numer = np.sum(pair_w * comp)
            aucs[j] = numer / denom

    valid = ~np.isnan(aucs)
    if np.sum(valid) == 0:
        iauc = np.nan
    elif np.sum(valid) == 1:
        iauc = aucs[valid][0]
    else:
        iauc = np.trapezoid(aucs[valid], pred_times[valid]) / (pred_times[valid][-1] - pred_times[valid][0])

    return aucs, iauc


def Brier(preds, event_test, time_test, event_train, time_train, LT, pred_times):
    preds = np.asarray(preds, dtype=float)
    event_test = np.asarray(event_test).reshape(-1)
    time_test = np.asarray(time_test).reshape(-1)
    event_train = np.asarray(event_train).reshape(-1)
    time_train = np.asarray(time_train).reshape(-1)
    pred_times = np.asarray(pred_times, dtype=float)

    if preds.ndim == 1:
        preds = preds[:, None]

    kmf_c = KaplanMeierFitter()
    # censoring distribution
    kmf_c.fit(time_train, event_observed=1 - event_train)

    bs = brier_fast(
        preds=preds,
        events=event_test,
        times=time_test,
        kmf_c=kmf_c,
        LT=LT,
        pred_times=pred_times
    )

    valid = ~np.isnan(bs)
    if np.sum(valid) == 0:
        ibs = np.nan
    elif np.sum(valid) == 1:
        ibs = float(bs[valid][0])
    else:
        x = pred_times[valid]
        y = bs[valid]
        ibs = float(np.trapezoid(y, x) / (x[-1] - x[0]))

    return bs, ibs


def Brier_cv(preds, event, time, LT, pred_times):
    preds = np.asarray(preds, dtype=float)
    event = np.asarray(event).reshape(-1)
    time = np.asarray(time).reshape(-1)
    pred_times = np.asarray(pred_times, dtype=float)

    if preds.ndim == 1:
        preds = preds[:, None]

    if preds.shape[0] != len(event) or preds.shape[0] != len(time):
        raise ValueError("Shape mismatch among preds, event, and time.")

    if preds.shape[1] != len(pred_times):
        raise ValueError("pred_times length must match preds.shape[1].")

    kmf_c = KaplanMeierFitter()

    # Estimate censoring distribution G(t) = P(C > t)
    # original event: 1 = true event, 0 = censored
    # censoring KM event: 1 = censoring happened
    kmf_c.fit(
        durations=time,
        event_observed=1 - event
    )

    bs = brier_fast(
        preds=preds,
        events=event,
        times=time,
        kmf_c=kmf_c,
        LT=LT,
        pred_times=pred_times
    )

    valid = ~np.isnan(bs)

    if np.sum(valid) == 0:
        ibs = np.nan
    elif np.sum(valid) == 1:
        ibs = float(bs[valid][0])
    else:
        x = pred_times[valid]
        y = bs[valid]
        ibs = float(np.trapezoid(y, x) / (x[-1] - x[0]))

    return bs, ibs
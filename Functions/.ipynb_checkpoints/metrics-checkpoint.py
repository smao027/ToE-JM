import torch
import numpy as np
import warnings

import rpy2.robjects as ro
import rpy2.robjects.numpy2ri
rpy2.robjects.numpy2ri.activate()
import os
r_script_path = os.path.join(os.path.dirname(__file__), "AUC_BS.r")
ro.r.source(r_script_path)
AUC_R = ro.globalenv['AUC']
Brier_R = ro.globalenv['Brier']


def get_integrated(x, times):
    """忽略 NaN 后做梯形积分，再标准化到 [min, max] 区间。"""
    x = np.asarray(x, dtype=float)
    times = np.asarray(times, dtype=float)

    mask = ~np.isnan(x)               # 只保留有效点
    if mask.sum() < 2:                # 少于两个点无法积分
        return np.nan

    area = np.trapz(x[mask], times[mask])
    return area / (times[mask][-1] - times[mask][0])

def AUC(x, event, time, pred_times):
    auc = AUC_R(surv=x, event=event, time=time, predtimes=pred_times)[0]
    iauc = get_integrated(auc, pred_times)
    return auc, iauc

def Brier(x, event, time, event_train, time_train, LT, pred_windows):
    bs = Brier_R(surv=x, event=event, time=time,
                 event_train=event_train, time_train=time_train,
                 LT = LT, DeltaT=pred_windows)
    ibs = get_integrated(bs, pred_windows)
    return bs, ibs


def MSE(y, yhat):
    mse = np.square(y-yhat)
    with warnings.catch_warnings():
        warnings.filterwarnings(action='ignore', message='Mean of empty slice')
        mse = np.nanmean(mse, axis=1) # average over time
    mse = np.nanmean(mse, axis=0) # average over subj
    return mse

    #censor time, death time 
    
def brier_fast(preds,events,times,kmf_c,LT,pred_times):
    batch_size,length = len(events),len(pred_times)
    w1 = np.zeros([batch_size,length],dtype=np.float32)
    w2 = np.zeros([batch_size,length],dtype=np.float32)

    G1 = np.zeros([batch_size,length],dtype=np.float32)
    G2 = np.zeros([batch_size,length],dtype=np.float32)
    event_mat = np.repeat(events.reshape(-1,1),repeats=length,axis=1)
    times_mat = np.repeat(times.reshape(-1,1),repeats=length,axis=1)
    pred_times_mat = np.repeat(pred_times.reshape(1,-1),repeats=batch_size,axis=0)

    LT_factor = kmf_c.predict(LT)

    w1[(times_mat<=pred_times_mat) & (event_mat)] = 1
    
    G1= np.repeat((kmf_c.predict(times-1e-9).to_numpy() / LT_factor).reshape(-1,1),repeats=length,axis=1)
    w2[times_mat>pred_times_mat] = 1


    G2 = np.repeat((kmf_c.predict(pred_times).to_numpy() / LT_factor).reshape(1,-1),repeats=batch_size,axis=0)
    #epsilon = 1e-8

    #I will check the NA situation happens. check value of kmf_c, G1 or G2 is 0  kmf_c.predict(pred_times).
    
    #B_score = np.mean((w1*preds**2/(G1 + epsilon) + w2*(1-preds)**2/(G2 + epsilon)), axis=0)

    B_score = np.nanmean((w1*preds**2/G1 + w2*(1-preds)**2/G2),axis=0)
    return B_score


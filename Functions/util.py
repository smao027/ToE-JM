import torch
import torch.nn as nn
import numpy as np
import pandas as pd
from torch.nn import functional as F
from Functions.wheel import MultiHeadAttention
    

def get_input(tensor):

    t = tensor.clone()

    for i in range(t.shape[0]):
        row = t[i]

        for j in range(row.shape[0]-1, -1, -1):
            if row[j] != 0:
                t[i, j] = 0  
                break  

    return t


def get_tensors_JM(df, d_long=3, d_base=2, obstime="obstime", missing=False):
    '''
    Changes batch data from dataframe to corresponding tensors for Transformer model

    Parameters
    ----------
    df : Pandas Dataframe

    Returns
    -------
    x :
        3d tensor of data with shape (I (subjects), J (visits w/ padding), K (covariates))
    e,t :
        1d tensor of event indicator and event times (I)
    mask :
        2d tensor (1-obs, 0-padding) with shape (I, J)
    obs_time:
        2d tensor of observation times with shape (I, J)

    '''
    df.loc[:,"id_new"] = df.groupby(by="id").ngroup()
    if "visit" not in df:
        df.loc[:,"visit"] = df.groupby(by="id").cumcount()
    
    I = len(np.unique(df.loc[:,"id"]))
    max_len = np.max(df.loc[:,"visit"]) + 1
    long = []
    for i in range(d_long):
        Y_str = "Y"+str(i+1)
        long.append(Y_str)
    base = []
    for i in range(d_base):
        base_str = "X"+str(i+1)
        base.append(base_str)
    x_base = torch.zeros(I, max_len, len(base))
    x_long = torch.zeros(I, max_len, len(long))
    mask = torch.zeros((I, max_len), dtype=torch.bool)
    obs_time = torch.zeros(I, max_len)
    for index, row in df.iterrows():
        ii = int(row.loc["id_new"])
        jj = int(row.loc["visit"])

        x_base[ii, jj].copy_(
        torch.from_numpy(row[base].to_numpy(dtype=np.float32, copy=False))
        )

        x_long[ii, jj].copy_(
        torch.from_numpy(row[long].to_numpy(dtype=np.float32, copy=False))
        )
        mask[ii,jj] = 1
        obs_time[ii,jj] = row.loc[obstime]
   
    e = torch.tensor(df.loc[df["visit"]==0,"event"].values).squeeze()
    t = torch.tensor(df.loc[df["visit"]==0,"time"].values).squeeze()
    
    # Missing-data option: keep a feature-level observed mask and replace NaNs
    # only for safe model computation. Existing calls still return 6 tensors.
    if missing:
        feature_observed = torch.isfinite(x_long) & mask.unsqueeze(-1)
        x_long = torch.nan_to_num(x_long, nan=0.0)
        x_base = torch.nan_to_num(x_base, nan=0.0)
        obs_time = torch.nan_to_num(obs_time, nan=0.0)
        return x_long, x_base, mask, e, t, obs_time, feature_observed

    return x_long, x_base, mask, e, t, obs_time



def init_weights(m):
    if type(m) == torch.nn.Linear:
        torch.nn.init.xavier_uniform_(m.weight)



def get_mask(pad = None, future = True, window = None):
    size = pad.shape[-1]
    mask = (pad != 0).unsqueeze(-2)
    if future:
        future_mask = np.triu(np.ones((1,size,size)), k=1).astype('uint8')==0
        if window is not None:
            win_mask = np.triu(np.ones((1,size,size)), k=-window+1).astype('uint8')==1
            future_mask = future_mask & win_mask

        mask = mask.cpu()
        mask = mask & future_mask
    return mask



class NoamOpt:
    "Optim wrapper that implements rate."
    def __init__(self, optimizer, model_size, warmup, factor):
        self.optimizer = optimizer
        self._step = 0
        self.warmup = warmup
        self.factor = factor
        self.model_size = model_size
        self._rate = 0
        
    def step(self):
        "Update parameters and rate"
        self._step += 1
        rate = self.rate()
        for p in self.optimizer.param_groups:
            p['lr'] = rate
        self._rate = rate
        self.optimizer.step()
        
    def rate(self, step = None):
        "Implement `lrate` above"
        if step is None:
            step = self._step
        return self.factor * \
            (self.model_size ** (-0.5) *
            min(step ** (-0.5), step * self.warmup ** (-1.5)))
        
def get_std_opt(optimizer, d_model, warmup_steps=200, factor=1):
    return NoamOpt(optimizer, d_model, warmup_steps, factor)

def count_params(module, trainable_only=False):
    if module is None:
        return 0
    if trainable_only:
        return sum(p.numel() for p in module.parameters() if p.requires_grad)
    return sum(p.numel() for p in module.parameters())


def pad_stack(vec_list, fill=np.nan):

    L = max(v.shape[-1] for v in vec_list)

    out = np.full((len(vec_list), L), fill, dtype=float)

    for i, v in enumerate(vec_list):

        v = np.asarray(v)
        if v.ndim == 2:
            v = np.nanmean(v, axis=0)

        elif v.ndim > 2:
            v = np.nanmean(v.reshape(-1, v.shape[-1]), axis=0)

        out[i, :v.shape[0]] = v

    return out
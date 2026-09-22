import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import math


def positional_encoding(batch_size, length, d_model, obs_time):
    """
    Positional Encoding for each visit
    
    Parameters
    ----------
    batch_size:
        Number of subjects in batch
    length:
        Number of visits
    d_model:
        Dimension of the model vector
    obs_time:
        Observed/recorded time of each visit
    """
    device = obs_time.device
    PE = torch.zeros((batch_size, length, d_model), device=device)
    if obs_time.ndim == 0:
        obs_time = obs_time.repeat(batch_size).unsqueeze(1)
    elif obs_time.ndim == 1:
        obs_time = obs_time.repeat(batch_size,1)
    obs_time = obs_time.to(device)
    pow0 = torch.pow(
        10000,
        torch.arange(0, d_model, 2, dtype=torch.float32, device=device) / d_model,
    )

    PE[:, :, 0::2] = torch.sin(torch.einsum('ij,k->ijk', obs_time, pow0))
    pow1 = torch.pow(
        10000,
        torch.arange(1, d_model, 2, dtype=torch.float32, device=device) / d_model,
    )
    PE[:, :, 1::2] = torch.cos(torch.einsum('ij,k->ijk', obs_time, pow1))

    return PE



class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, nhead, dropout = 0.1):
        super().__init__()
        
        self.d_model = d_model
        self.d_k = d_model // nhead
        self.nhead = nhead
        
        assert (
            d_model % nhead == 0
        ), "Embedding size (d_model) needs to be divisible by number of heads"
        
        self.q_linear = nn.Linear(d_model, d_model, bias=False)
        self.v_linear = nn.Linear(d_model, d_model, bias=False)
        self.k_linear = nn.Linear(d_model, d_model, bias=False)
        
        self.dropout = nn.Dropout(dropout)
        self.out = nn.Linear(d_model, d_model)
    
    def attention(self, query, key, value, d_k, mask = None, dropout=None, return_attn=False):

        scores = torch.matmul(query, key.transpose(-2, -1)) /  np.sqrt(d_k)

        if mask is not None:
            mask = mask.unsqueeze(1).to(scores.device)
            scores = scores.masked_fill(mask == 0, -float('inf'))
            
        scores = F.softmax(scores, dim=-1)
            
        if dropout is not None:
            scores = dropout(scores)
        
            
        output = torch.matmul(scores, value)

        
        if return_attn:
            return output, scores
        return output

    def forward(self, query, key, value, mask = None,return_attn=False):
        I = query.shape[0]
        
        # perform linear operation and split into N heads
        query = self.q_linear(query).view(I, -1, self.nhead, self.d_k)
        key = self.k_linear(key).view(I, -1, self.nhead, self.d_k)
        value = self.v_linear(value).view(I, -1, self.nhead, self.d_k)
        
        # transpose to get dimensions I * nhead * J * d_k
        query = query.transpose(1,2)
        key = key.transpose(1,2)
        value = value.transpose(1,2)

        # calculate attention
        # scores = self.attention(query, key, value, self.d_k, mask, self.dropout)

        if return_attn:
            scores, attn = self.attention(query, key, value, self.d_k, mask, self.dropout, return_attn=True)
        else:
            scores = self.attention(query, key, value, self.d_k, mask, self.dropout, return_attn=False)
            attn = None
        # concatenate heads and put through final linear layer
        concat = scores.transpose(1,2).contiguous()\
        .view(I, -1, self.d_model)
        output = self.out(concat)
        
        if return_attn:
            return output, attn   
        return output
        
class MixtureHeadAttention(nn.Module):

    def __init__(self, dim, num_heads=4, proj_drop=0.2, d_long=3
                 ):
        super().__init__()
        assert dim % num_heads == 0, f"dim {dim} should be divisible by num_heads {num_heads}."
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** 0.5

        self.q_linear = nn.Linear(dim, dim, bias=False)
        self.v_linear = nn.Linear(dim, dim, bias=False)
        self.k_linear = nn.Linear(dim, dim, bias=False)

        # head gating：对每个 token 产生 H 个权重
        self.head_gate_long = nn.Linear(dim, num_heads, bias=True)
        self.head_gate_surv = nn.Linear(dim, num_heads, bias=True)
        self.out_long = nn.Linear(dim, dim)
        self.out_surv = nn.Linear(dim, dim)
        self.proj_long = nn.Linear(dim, d_long)
        self.proj_surv = nn.Linear(dim, 1)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, q, k=None, v=None, mask=None, pred_time=None, return_attn=False):
        """
        x:    [B, N, C]
        mask: [B, N, N] 或可广播到 [B, 1, N, N]（True/1=可见，False/0=屏蔽）
        return: [B, N, C]
        """
        q = q+temporal_embedding(q.shape[0], q.shape[1], q.shape[2], pred_time)
        B, N, C = q.shape

        qh = self.q_linear(q).view(B, -1, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        k = self.k_linear(k).view(B, -1, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        v = self.v_linear(v).view(B, -1, self.num_heads, self.head_dim).permute(0, 2, 1, 3)


        scores = torch.matmul(qh, k.transpose(-2, -1)) / self.scale  # dot

        if mask is not None:
            mask = mask.unsqueeze(1).to(scores.device)
            scores = scores.masked_fill(mask == 0, -float('inf'))
        
        attn = F.softmax(scores, dim=-1)          # [B,H,N,N]
        heads = torch.matmul(attn, v).permute(0, 2, 1, 3)              # [B,H,N,d]

        gate_long = F.softmax(self.head_gate_long(q), dim=-1)     # [B,N,H]
        gate_surv = F.softmax(self.head_gate_surv(q), dim=-1)     # [B,N,H]

        heads_long = heads * gate_long.unsqueeze(-1)              # [B,N,H,d]
        heads_surv = heads * gate_surv.unsqueeze(-1)              # [B,N,H,d]

        y_long = heads_long.contiguous().view(B,-1,self.dim)                 # [B,N,C]
        y_surv = heads_surv.contiguous().view(B,-1,self.dim)   
        y_long = self.out_long(y_long)
        y_surv = self.out_surv(y_surv)
        y_long = self.proj_drop(self.proj_long(y_long))
        y_surv = torch.sigmoid(self.proj_drop(self.proj_surv(y_surv)))
        
        gate_long_hn = gate_long.permute(0, 2, 1)  # [B,H,N]
        gate_surv_hn = gate_surv.permute(0, 2, 1)  # [B,H,N]
        eff_long = (attn * gate_long_hn.unsqueeze(-1)).sum(dim=1)  # [B,N,N]
        eff_surv = (attn * gate_surv_hn.unsqueeze(-1)).sum(dim=1)  # [B,N,N]
        
        if return_attn:
            aux = {
                "attn": attn,                 # [B,H,N,N]
                "gate_long": gate_long,       # [B,N,H]
                "gate_surv": gate_surv,       # [B,N,H]
                "eff_long": eff_long,         # [B,N,N]
                "eff_surv": eff_surv,         # [B,N,N]
            }
            return y_long, y_surv, aux
        return y_long, y_surv


def temporal_embedding(batch_size, length, d_model, obs_time):
    """
    Positional Encoding for each visit
    
    Parameters
    ----------
    batch_size:
        Number of subjects in batch
    length:
        Number of visits
    d_model:
        Dimension of the model vector
    obs_time:
        Observed/recorded time of each visit
    """

    device = obs_time.device
    pe = torch.zeros(batch_size, length, d_model, device=device)
    _time = torch.log1p(obs_time).unsqueeze(-1)
    div_term = torch.exp(
        torch.arange(0, d_model, 2, device=device)
        * -(math.log(10000.0) / d_model)
    ).reshape(1, 1, -1)
    pe[..., 0::2] = torch.sin(_time * div_term)
    pe[..., 1::2] = torch.cos(_time * div_term)
    # pe = pe * non_pad_mask.unsqueeze(-1)
    return pe

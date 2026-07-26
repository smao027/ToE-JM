import torch
import torch.nn as nn

import torch.nn.functional as F

from Functions.wheel import positional_encoding, MultiHeadAttention,temporal_embedding, MixtureHeadAttention

class Decoder_Layer(nn.Module):
    """
    Decoder Block
    
    Parameters
    ----------
    d_model:
        Dimension of the input vector
    nhead:
        Number of heads
    dropout:
        The dropout value
    """
    
    def __init__(self,
                 d_model,
                 nhead,
                 dropout):
        super().__init__()
        
        self.dropout = nn.Dropout(dropout)
        
        self.Attention = MultiHeadAttention(d_model, nhead)
                
        self.feedForward = nn.Sequential(
            nn.Linear(d_model,64),
            nn.ReLU(),
            nn.Linear(64,d_model),
            nn.Dropout(dropout)
            )
        
        self.layerNorm1 = nn.LayerNorm(d_model)
        self.layerNorm2 = nn.LayerNorm(d_model)
        
    def forward(self, q, kv, mask, cache_attn = False):
        
        # Attention
        residual = q
        # x = self.Attention(query=q, key=kv, value=kv, mask = mask)

        if cache_attn:
            x, attn = self.Attention(query=q, key=kv, value=kv, mask=mask, return_attn=True)
            self._last_attn = attn.detach()  # attn: [B, H, Tq, Tk]
        else:
            x = self.Attention(query=q, key=kv, value=kv, mask=mask)
        x = self.dropout(x)
        x = self.layerNorm1(x + residual)
        
        # Feed Forward
        residual = x
        x = self.feedForward(x)
        x = self.layerNorm2(x + residual)
        
        return x


class Decoder(nn.Module):
    """
    Decoder Block
    
    Parameters
    ----------
    d_long:
        Number of longitudinal outcomes
    d_base:
        Number of baseline / time-independent covariates
    d_model:
        Dimension of the input vector
    nhead:
        Number of heads
    num_decoder_layers:
        Number of decoder layers to stack
    dropout:
        The dropout value
    """
    def __init__(self,
                 d_long,
                 d_base,
                 d_model,
                 nhead,
                 num_decoder_layers,
                 dropout):
        super().__init__()
        
        self.embedding = nn.Sequential(
            nn.Linear(d_long + d_base, d_model),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model)
            )
        
        self.decoder_layers = nn.ModuleList([Decoder_Layer(d_model,nhead,dropout)
                                             for _ in range(num_decoder_layers)])
        
    def forward(self, long, base, mask, obs_time):
        # Concatenate longitudinal and baseline data
        x = torch.cat((long, base), dim=2)
        
        # Linear Embedding
        x = self.embedding(x)
        
        # Positional Embedding

        x = x + positional_encoding(
            x.shape[0], x.shape[1], x.shape[2], obs_time)
        
        # Decoder Layers
        for layer in self.decoder_layers:
            decoding = layer(x, x, mask)

        return decoding


class Decoder_2(nn.Module):
    """
    Decoder Block with time embedding
    ----------
    d_long:
        Number of longitudinal outcomes
    d_base:
        Number of baseline / time-independent covariates
    d_model:
        Dimension of the input vector
    nhead:
        Number of heads
    num_decoder_layers:
        Number of decoder layers to stack
    dropout:
        The dropout value
    """
    def __init__(self,
                 d_long,
                 d_base,
                 d_model,
                 nhead,
                 num_decoder_layers,
                 dropout):
        super().__init__()
        
        self.embedding = nn.Sequential(
            nn.Linear(d_long + d_base, d_model),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model)
            )
        
        self.decoder_layers = nn.ModuleList([Decoder_Layer(d_model,nhead,dropout)
                                             for _ in range(num_decoder_layers)])

    
    def forward(self, long, base, mask, obs_time):
        # Concatenate longitudinal and baseline data
        x = torch.cat((long, base), dim=2)
        
        # Linear Embedding
        x = self.embedding(x)
        
        # Positional Embedding
 
        x = x + temporal_embedding(
            x.shape[0], x.shape[1], x.shape[2], obs_time)

        # Decoder Layers
        for layer in self.decoder_layers:
            x = layer(x, x, mask)

        return x


        
class Decoder_p(nn.Module):
    """
    Decoder Block
    
    Parameters_
    ----------
    d_model:
        Dimension of the input vector
    nhead:
        Number of heads
    num_decoder_layers:
        Number of decoder layers to stack
    dropout:
        The dropout value
    """
    def __init__(self,
                 d_model,
                 nhead,
                 num_decoder_layers,
                 dropout):
        super().__init__()

        self.decoder_layers = nn.ModuleList([Decoder_Layer(d_model,nhead,dropout)
                                             for _ in range(num_decoder_layers)])
        
    def forward(self, q, kv, mask, pred_time, cache_attn=False):
        # Positional Embedding
        
        q = q + positional_encoding(
            q.shape[0], q.shape[1], q.shape[2], pred_time)
        
        # Decoder Layers
        for layer in self.decoder_layers:
            x = layer(q, kv,mask, cache_attn=cache_attn)

        return x
        

class Expert(nn.Module):
    """
    Each expert is a small feed-forward subnetwork.
    Here, we map d_model -> d_ff -> d_model.
    """
    def __init__(self, d_model, d_ff):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.ReLU(),
            nn.Linear(d_ff, d_model)
        )

    def forward(self, x):
        # x: [B, T, d_model]
        return self.net(x)


class MMoEHead(nn.Module):
    """
    Shared Expert Pool + 2 Gating Networks (one for each task).
    Then each task does a final linear layer to get the actual prediction.
    """
    def __init__(self, d_model, d_ff, n_expert, d_long):
        """
        d_model: dimension of transformer output
        d_ff: hidden dimension inside each expert
        n_expert: number of experts
        d_long: dimension of the longitudinal output
        """
        super().__init__()

        self.experts = nn.ModuleList([
            Expert(d_model, d_ff) for _ in range(n_expert)
        ])

        self.gate_long = nn.Linear(d_model, n_expert)
        self.gate_surv = nn.Linear(d_model, n_expert)

        self.long_out = nn.Linear(d_model, d_long)  
        self.surv_out = nn.Linear(d_model, 1)       

        
    def forward(self, x):
        """
        x: [B, T, d_model] from the Transformer.
        Returns:
          long_pred: [B, T, d_long]
          surv_pred: [B, T, 1]
        """
        B, T, _ = x.shape

        expert_outs = []
        for expert in self.experts:
            e_out = expert(x)             # [B, T, d_model]
            expert_outs.append(e_out)

        expert_outs = torch.stack(expert_outs, dim=2)  #[B, T, d_model] => [B, T, n_expert, d_model]

        
        gate_logits_long = self.gate_long(x)              # [B, T, n_expert]
        gate_weights_long = F.softmax(gate_logits_long, dim=-1)  
        
        gate_weights_long = gate_weights_long.unsqueeze(-1)       # [B, T, n_expert, 1]


        long_combined = (expert_outs * gate_weights_long).sum(dim=2) #=> [B, T, d_model]


        gate_logits_surv = self.gate_surv(x)              # [B, T, n_expert]
        gate_weights_surv = F.softmax(gate_logits_surv, dim=-1)
        gate_weights_surv = gate_weights_surv.unsqueeze(-1)       # [B, T, n_expert, 1]

        surv_combined = (expert_outs * gate_weights_surv).sum(dim=2)


        long_pred = self.long_out(long_combined)    # [B, T, d_long]
        surv_logit = self.surv_out(surv_combined)    # [B, T, 1]
        surv_pred = torch.sigmoid(surv_logit)        

        return long_pred, surv_pred


class Transformer1(nn.Module):
    """
    An adaptation of the transformer model (Attention is All you Need)
    for survival analysis.
    
    Parameters
    ----------
    d_long:
        Number of longitudinal outcomes
    d_base:
        Number of baseline / time-independent covariates
    d_model:
        Dimension of the input vector (post embedding)
    nhead:
        Number of heads
    num_decoder_layers:
        Number of decoder layers to stack
    dropout:
        The dropout value
    """
    def __init__(self,
                 d_long,
                 d_base,
                 d_model = 32,
                 nhead = 4,
                 n_expert = 4,
                 d_ff = 64,  
                 num_decoder_layers = 3,
                 dropout = 0.2):
        super().__init__()
        self.decoder = Decoder(d_long, d_base, d_model, nhead, num_decoder_layers, dropout)

        self.decoder_pred = Decoder_p(d_model, nhead, 1, dropout)
        
        self.long = nn.Sequential(
            nn.Linear(d_model, d_long)
        )
        
        self.surv = nn.Sequential(
            nn.Linear(d_model, 1)
        )

    def forward(self, long, base, mask, obs_time, pred_time):        
        # Decoder Layers
        x = self.decoder(long, base, mask, obs_time)
        
        # Decoder Layer with prediction time embedding
        
        x = self.decoder_pred(x, x, mask, pred_time)
    

        long = self.long(x)
        surv = torch.sigmoid(self.surv(x))
        
        return long, surv


class Transformer3(nn.Module):
    """
    An adaptation of the transformer model (Attention is All you Need)
    
    Parameters
    ----------
    d_long:
        Number of longitudinal outcomes
    d_base:
        Number of baseline / time-independent covariates
    d_model:
        Dimension of the input vector (post embedding)
    nhead:
        Number of heads
    num_decoder_layers:
        Number of decoder layers to stack
    dropout:
        The dropout value
    """
    def __init__(self,
                 d_long,
                 d_base,
                 d_model = 32,
                 nhead = 4,
                 n_expert = 4,
                 d_ff = 64,  
                 num_decoder_layers = 3,
                 dropout = 0.0):
        super().__init__()
        self.decoder = Decoder_2(d_long, d_base, d_model, nhead, num_decoder_layers, dropout)

        self.moh_layer = MixtureHeadAttention(dim=d_model, num_heads=nhead, proj_drop=dropout, d_long=d_long)

    def forward(self, long, base, mask, obs_time, pred_time, return_attn=False):     
        # Decoder Layers
        x = self.decoder(long, base, mask, obs_time)

        if return_attn:
            long_out, surv_out, aux = self.moh_layer(q=x, k=x, v=x, mask=mask, pred_time=pred_time, return_attn=True)
            return long_out, surv_out, aux
        long,surv = self.moh_layer(q =x,k = x, v=x, mask = mask, pred_time = pred_time)

        return long, surv


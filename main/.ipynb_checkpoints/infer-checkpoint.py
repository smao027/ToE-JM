import torch
import numpy as np
import pandas as pd


# ===== DEBUG HELPERS =====
import torch, numpy as np

# ===== DEBUG HELPERS (替换你当前的 report_tensor) =====
import torch

def report_tensor(name, t):
    x = t.detach()
    shape = tuple(x.shape)
    dt = x.dtype

    if x.is_floating_point() or torch.is_complex(x):
        finite = torch.isfinite(x)
        n_nan = torch.isnan(x).sum().item()
        n_inf = torch.isinf(x).sum().item()
        msg = (f"[{name}] shape={shape} dtype={dt} "
               f"finite={int(finite.sum().item())}/{x.numel()} nan={n_nan} inf={n_inf}")
        if finite.any():
            xf = x[finite]
            msg += f" min={xf.min().item():.4g} max={xf.max().item():.4g} mean={xf.mean().item():.4g}"
        print(msg)

    elif dt == torch.bool:
        tot = x.numel()
        trues = int(x.sum().item())
        falses = tot - trues
        print(f"[{name}] shape={shape} dtype=bool trues={trues} falses={falses}")

    else:
        # 整型等非浮点
        xi = x.to(torch.float32)
        print(f"[{name}] shape={shape} dtype={dt} min={xi.min().item():.4g} "
              f"max={xi.max().item():.4g} mean={xi.mean().item():.4g}")
# ===== END =====


def dump_bad_batch(tag, payload: dict):
    import pickle, time
    fn = f"bad_{tag}_{int(time.time())}.pkl"
    with open(fn, "wb") as f: pickle.dump({k:(v.cpu().numpy() if torch.is_tensor(v) else v)
                                           for k,v in payload.items()}, f)
    print(f"[DUMP] wrote {fn}")
    return fn


import torch
import torch.nn as nn

def add_nan_hooks(model):
    def _mk_hook(mod_name):
        def _hook(mod, inp, out):
            def bad(x):
                return torch.is_tensor(x) and (torch.isnan(x) | torch.isinf(x)).any().item()

            ins  = inp  if isinstance(inp,  (tuple, list)) else (inp,)
            outs = out  if isinstance(out,  (tuple, list)) else (out,)

            hit_in  = any(bad(t) for t in ins)
            hit_out = any(bad(t) for t in outs)

            if hit_in or hit_out:
                print(f"\n[NaN/Inf] module={mod_name} ({mod.__class__.__name__})")
                # 输入/输出统计
                for i, t in enumerate(ins):
                    if torch.is_tensor(t):
                        fin = torch.isfinite(t)
                        print(f"  IN[{i}]: shape={tuple(t.shape)} finite={int(fin.sum())}/{t.numel()}",
                              end="")
                        if fin.any():
                            tf = t[fin]
                            print(f" min={tf.min().item():.4g} max={tf.max().item():.4g} mean={tf.mean().item():.4g}")
                        else:
                            print(" (no finite)")
                for i, t in enumerate(outs):
                    if torch.is_tensor(t):
                        fin = torch.isfinite(t)
                        print(f"  OUT[{i}]: shape={tuple(t.shape)} finite={int(fin.sum())}/{t.numel()}",
                              end="")
                        if fin.any():
                            tf = t[fin]
                            print(f" min={tf.min().item():.4g} max={tf.max().item():.4g} mean={tf.mean().item():.4g}")
                        else:
                            print(" (no finite)")

                # 如果是 Linear，额外打印权重/偏置的范围与是否有限
                if isinstance(mod, nn.Linear):
                    w = mod.weight.data
                    wf = torch.isfinite(w)
                    print(f"  WEIGHT: shape={tuple(w.shape)} finite={int(wf.sum())}/{w.numel()}",
                          end="")
                    if wf.any():
                        print(f" min={w[wf].min().item():.4g} max={w[wf].max().item():.4g} mean={w[wf].mean().item():.4g}")
                    else:
                        print(" (no finite)")
                    if mod.bias is not None:
                        b = mod.bias.data
                        bf = torch.isfinite(b)
                        print(f"  BIAS:   shape={tuple(b.shape)} finite={int(bf.sum())}/{b.numel()}",
                              end="")
                        if bf.any():
                            print(f" min={b[bf].min().item():.4g} max={b[bf].max().item():.4g} mean={b[bf].mean().item():.4g}")
                        else:
                            print(" (no finite)")

                where = "FORWARD INPUT" if hit_in else "FORWARD OUTPUT"
                raise RuntimeError(f"NaN/Inf detected in {where} of {mod_name} ({mod.__class__.__name__})")
        return _hook

    handles = []
    for name, m in model.named_modules():
        try:
            handles.append(m.register_forward_hook(_mk_hook(name)))
        except Exception:
            pass
    return handles


# ===== END DEBUG HELPERS =====


class GateTracker:
    def __init__(self, num_experts: int):
        self.E = num_experts
        self.sum_long = None   # shape [E]
        self.sum_surv = None   # shape [E]
        self.count = 0.0       # 有效 token 数（按 mask 计）
        self.epoch_summaries = []  # 保存每个 epoch 的均值

    @torch.no_grad()
    def observe(self, gate_long: torch.Tensor, gate_surv: torch.Tensor, valid_mask: torch.Tensor):
        """
        gate_long/surv: [B, T, E] (softmax 后的概率)
        valid_mask:     [B, T]    (1/True=有效token；0/False=pad/无效)
        """
        if gate_long.numel() == 0:
            return
        # 对齐 dtype/设备
        vm = valid_mask.to(gate_long.dtype)
        # 展平成 [B*T, E]，并按 mask 加权求和
        gl = gate_long.view(-1, self.E) * vm.view(-1, 1)
        gs = gate_surv.view(-1, self.E) * vm.view(-1, 1)

        s_long = gl.sum(dim=0)   # [E]
        s_surv = gs.sum(dim=0)   # [E]
        cnt    = vm.sum().item() # 标量

        if self.sum_long is None:
            self.sum_long = s_long.clone()
            self.sum_surv = s_surv.clone()
        else:
            self.sum_long += s_long
            self.sum_surv += s_surv
        self.count += cnt

    def epoch_end(self, epoch_idx: int):
        if self.count <= 0:
            mean_long = np.full(self.E, np.nan)
            mean_surv = np.full(self.E, np.nan)
        else:
            mean_long = (self.sum_long / self.count).cpu().numpy()  # 每个 expert 平均权重（总和≈1）
            mean_surv = (self.sum_surv / self.count).cpu().numpy()

        df = pd.DataFrame({
            "expert": np.arange(self.E),
            "gate_long_mean": mean_long,
            "gate_surv_mean": mean_surv,
            "delta": mean_long - mean_surv
        })
        df["epoch"] = epoch_idx
        self.epoch_summaries.append(df)

        # 清空累计器，进入下个 epoch
        self.sum_long = None
        self.sum_surv = None
        self.count = 0.0
        return df

    def save_csv(self, path: str):
        if not self.epoch_summaries:
            return
        out = pd.concat(self.epoch_summaries, ignore_index=True)
        out.to_csv(path, index=False)
        return out



##Import Package 
import torch
import argparse
import logging
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import pickle
import sys
import csv
import os

current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
sys.path.append(parent_dir)
from Functions.util import (get_tensors_JM, get_mask, init_weights, get_std_opt,get_input)
from Functions.loss import (long_loss, surv_loss)
from Functions.metrics import (AUC, Brier, MSE)
from Models.Gate import (Transformer2, Transformer1)
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from eval import long_eval, surv_eval
from datetime import datetime

def save_metrics_to_csv(metrics: dict, d_long: int, csv_path: str = "model_metrics.csv"):
    """
    Save metrics to CSV, expanding specific metrics (like 'mse', 'bs') into multiple columns.

    Parameters
    ----------
    metrics : dict
        Dictionary of metric_name -> value.
    d_long : int
        Number of longitudinal outcomes, controls expansion length.
    csv_path : str
        Output CSV path.
    """

    metrics_to_expand = ['mse']  # Only these metrics will be expanded

    row = {}
    for key, value in metrics.items():
        if key in metrics_to_expand and isinstance(value, (list, tuple)) and len(value) == d_long:
            for i in range(d_long):
                row[f"{key}_Y{i+1}"] = value[i]
        elif isinstance(value, (int, float, str)):
            row[key] = value
        else:
            row[key] = ";".join(map(str, value))

    row["timestamp"] = datetime.now().isoformat(timespec="seconds")

    file_exists = os.path.isfile(csv_path)

    if file_exists:
        with open(csv_path, mode="r") as f:
            existing_headers = f.readline().strip().split(',')
    else:
        existing_headers = list(row.keys())

    with open(csv_path, mode="a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=existing_headers)
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)

    print(f"Metrics saved to {csv_path}")


    ##Import Package 
import torch
import argparse
import logging
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import pickle
import sys
import csv
import os

current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
sys.path.append(parent_dir)
from Functions.util import (get_tensors_JM, get_mask, init_weights, get_std_opt,get_input)
from Functions.loss import (long_loss, surv_loss)
from Functions.metrics import (AUC, Brier, MSE)
from Models.Gate import (Transformer2, Transformer1)
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from eval import long_eval, surv_eval, surv_eval_pbc

from datetime import datetime



def data_preprocessing_cv(source, seed=123, n_folds=10):
    if source == 'JM':
        data = pd.read_pickle('../data/sims/nonph/I1000_J11/_nonph_I1000_J11_seed1.pkl')
    if source == "LSR":
        file_path = f"./data/DIVAT_sim_1000_visit_1000_long_3_seed_{seed}.pkl"
        data = pd.read_pickle(file_path)
        data["cum_hazard"] = data.groupby("id")["Zeta"].cumsum()
        data["true"] = np.exp(-data["cum_hazard"])
    if source == "pbc":
        data = pd.read_csv('../data/pbc.csv')
    print(data.head())
        

    valid_ids = data['id'].value_counts()
    valid_ids = valid_ids[valid_ids > 1].index  # Only keep IDs with more than one record
    data = data[data['id'].isin(valid_ids)].reset_index(drop=True)
    scaler = MinMaxScaler(feature_range=(0,1))
    data[['X1', 'X2']] = scaler.fit_transform(data[['X1', 'X2']])

    
    print(data.head())

    # Shuffle IDs for cross-validation
    np.random.seed(seed)
    shuffled_ids = np.random.permutation(data['id'].unique())
    fold_size = len(shuffled_ids) // n_folds

    folds = []
    for i in range(n_folds):
        test_ids = shuffled_ids[i * fold_size:(i + 1) * fold_size]
        train_ids = np.setdiff1d(shuffled_ids, test_ids)
        validation_size = int(0.1 * len(train_ids))
        validation_ids = train_ids[:validation_size]
        train_ids = train_ids[validation_size:]
        
        train_data = data[data["id"].isin(train_ids)]
        validation_data = data[data["id"].isin(validation_ids)]
        test_data = data[data["id"].isin(test_ids)]
        
        folds.append((train_ids, train_data, validation_ids, validation_data, test_ids, test_data, data))
    return folds

def train(train_id,  train_data, vali_id, vali_data,  args, fold=None):
    tracker = GateTracker(num_experts=args.n_expert)
    d_long = args.d_long; d_base = args.d_base
    logger = logging.getLogger(__name__)
    if fold is not None:
        logger.info(f"Running fold {fold} with parameters: d_base={args.d_base}, pred_steps={args.pred_steps}, n_epoch={args.n_epoch}")
    else:
        logger.info(f"Running with parameters: d_base={args.d_base}, pred_steps={args.pred_steps}, n_epoch={args.n_epoch}")
    
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    minmax_scaler = MinMaxScaler(feature_range=(-1,1))
    y_cols = [f"Y{i+1}" for i in range(d_long)]
    train_data.loc[:,y_cols] = minmax_scaler.fit_transform(train_data.loc[:,y_cols])
    vali_data.loc[:,y_cols] = minmax_scaler.transform(vali_data.loc[:,y_cols])
    print("start")

    if args.model == "Gate":
        model = Transformer2(d_long=d_long, d_base=args.d_base, d_model=args.d_model, nhead=args.nhead,n_expert= args.n_expert,
                    num_decoder_layers=args.num_decoder_layers)


    if args.model == "JM":
        model = Transformer1(d_long=d_long, d_base = args.d_base, d_model=args.d_model, nhead = args.nhead,
                    num_decoder_layers = args.num_decoder_layers)
    model.to('cuda')
    model.apply(init_weights)
    model = model.train()
    
    optimizer = torch.optim.Adam(model.parameters(), lr=0, betas=(0.9, 0.98), eps=1e-9)
    scheduler = get_std_opt(optimizer, d_model=args.d_model, warmup_steps=200, factor=0.2)

    curr_best = 100000000
    for epoch in range(args.n_epoch):
        
        for batch in range(0, len(train_id), args.batch_size):
            optimizer.zero_grad()
                
            indices = train_id[batch:batch+args.batch_size]
            if len(indices) == 1:  # 跳过空batch
                continue
            batch_data = train_data[train_data["id"].isin(indices)]
                
            batch_long, batch_base, batch_mask, batch_e, batch_t, obs_time = get_tensors_JM(batch_data.copy(),d_long = d_long, d_base = d_base)
            
            input_mask = get_input(batch_mask) #Remove the last non-zero Column
            batch_long_inp = (input_mask.unsqueeze(-1)*batch_long)[:,:-1,:].to('cuda'); batch_long_out = batch_long[:,1:,:].to('cuda') 
            batch_base_input = (input_mask.unsqueeze(-1)*batch_base)[:,:-1,:].to('cuda'); 
            batch_mask_inp = get_mask(input_mask[:,:-1]).to('cuda')
            batch_mask_out = batch_mask[:,1:].unsqueeze(2).to('cuda') 
            
            obs_time = obs_time.to('cuda')
            yhat_long, yhat_surv = model(batch_long_inp, batch_base_input, batch_mask_inp,
                            obs_time[:,:-1].to('cuda'), obs_time[:,1:].to('cuda'))
            loss1, _ = long_loss(yhat_long, batch_long_out, batch_mask_out)
            
            loss2 = surv_loss(yhat_surv, batch_mask, batch_e)
            loss = loss1 + args.weight*loss2
            
            loss.backward()
            scheduler.step()
            valid_mask = input_mask[:, :-1].to(yhat_long.device).bool()
            gate_long_btE = model.mmoe_layer.last_gate_weights_long    # [B,T,E]
            gate_surv_btE = model.mmoe_layer.last_gate_weights_surv    # [B,T,E]
            tracker.observe(gate_long_btE, gate_surv_btE, valid_mask)
            

        df_epoch = tracker.epoch_end(epoch_idx=epoch+1)
        print(df_epoch)  # 查看每个 expert 在两个任务上的平均 gate
        model = model.eval()
        vali_loss = 0
        tokens = 0
        for batch in range(0, len(vali_id), args.batch_size):
            indices = vali_id[batch:batch+args.batch_size]
            v_batch_data = vali_data[vali_data["id"].isin(indices)]
            v_batch_long, v_batch_base, v_batch_mask, v_batch_e, v_batch_t, v_obs_time = get_tensors_JM(v_batch_data.copy(),d_long = d_long, d_base = d_base)
            with torch.no_grad():
                input_mask = get_input(v_batch_mask)
                v_batch_long_inp = (input_mask.unsqueeze(-1)*v_batch_long)[:,:-1,:].to('cuda'); v_batch_long_out = v_batch_long[:,1:,:].to('cuda') 
                v_batch_base_input = (input_mask.unsqueeze(-1)*v_batch_base)[:,:-1,:].to('cuda'); 
                v_batch_mask_inp = get_mask(input_mask[:,:-1]).to('cuda')
                v_batch_mask_out = v_batch_mask[:,1:].unsqueeze(2).to('cuda') 
                v_obs_time = v_obs_time.to('cuda')
                yhat_long, yhat_surv = model(v_batch_long_inp, v_batch_base_input, v_batch_mask_inp,
                                v_obs_time[:,:-1].to('cuda'), v_obs_time[:,1:].to('cuda'))
                loss1, token = long_loss(yhat_long, v_batch_long_out, v_batch_mask_out)
                loss2 = surv_loss(yhat_surv, v_batch_mask, v_batch_e)

            
                
        vali_loss += loss1 + args.weight*loss2
        tokens += token
        

        vali_show = (vali_loss/tokens)
        #vali_values[seed,epoch] = vali_show
        if vali_show < curr_best:
            curr_best = vali_show
            print(f"updated at epoch: {epoch}")
            print(f"current best validation loss: {curr_best:.5f}")
            best_model = model.state_dict()

    tracker.save_csv(f"gate_stats_E{args.n_expert}_none_{args.seed}.csv")
    print(f'Training completed. Best validation loss: {curr_best:.5f}')
    
    # Save model with fold-specific name
    if fold is not None:
        model_path = f'../Saved_models/model_{args.source}_{args.model}_{args.seed}_{args.censor_rate}_fold_{fold}.pth'
    else:
        model_path = f'../Saved_models/model_{args.source}_{args.model}_{args.seed}_{args.censor_rate}.pth'
    torch.save(best_model, model_path)
    print(f'Model saved to {model_path}')


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run model with configurable parameters.")
    parser.add_argument("--model", type=str, default="Gate", help="Model type to use")
    parser.add_argument("--source", type=str, default="JM", help="Data source to use")
    parser.add_argument("--d_base", type=int, default=2, help="Baseline dimension parameter")
    parser.add_argument("--d_long", type=int, default=1, help="Longitudinal dimension parameter")
    parser.add_argument("--d_model", type=int, default=32, help="Dimension of the model")
    parser.add_argument("--nhead", type=int, default=4, help="Number of heads")
    parser.add_argument("--n_expert", type=int, default=4, help="Number of experts in the MoE model")
    parser.add_argument("--num_decoder_layers", type=int, default=7, help="Number of Encoders")
    parser.add_argument("--pred_steps", type=int, default=6, help="Prediction steps")
    parser.add_argument("--n_epoch", type=int, default=50, help="Number of epochs")
    parser.add_argument("--seed", type=int, default=6, help="Random seed for data generation")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size")
    parser.add_argument("--weight", type=float, default=0.1, help="Weight for the survival loss")
    parser.add_argument("--censor_rate", type=str, default="0.59", help="Censoring rate")
    parser.add_argument("--use_cv", action='store_true', help="Use cross-validation")
    parser.add_argument("--fold", type=int, default=10, help="Number of folds for cross-validation")

    args = parser.parse_args()

    if args.use_cv:
        folds = data_preprocessing_cv(source=args.source, seed=args.seed, n_folds=args.fold)
        mse_list, auc_list, iauc_list, bs_list, ibs_list = [], [], [], [], []
        for fold_idx, (train_id, train_data, validation_id, validation_data, test_id, test_data, data_all) in enumerate(folds):
            print(f"Training on fold {fold_idx + 1}/{args.fold}")
            train(train_id=train_id, train_data=train_data, vali_id= validation_id, vali_data= validation_data, args=args, fold=fold_idx + 1)
            
            # Perform fold-specific evaluation
            mse = long_eval(test_data=test_data, args=args, fold=fold_idx + 1)
            auc, iauc, bs, ibs = surv_eval_pbc(test_id=test_id, test_data=test_data, train_data=train_data, data_all=data_all, args=args, fold=fold_idx + 1)
            mse_list.append(mse)
            auc_list.append(auc)
            iauc_list.append(iauc)
            bs_list.append(bs)
            ibs_list.append(ibs)

        # Calculate average metrics across folds
        mse = np.nanmean(mse_list)
        auc = np.nanmean(auc_list, axis=0)
        iauc = np.nanmean(iauc_list)
        bs = np.nanmean(bs_list, axis=0)
        ibs = np.nanmean(ibs_list)
        print(mse, auc, iauc, bs, ibs)

    else:
        train_id, train_data, test_id, test_data, data_all = data_preprocessing(source=args.source, seed=args.seed)
        train(id=train_id, train_data=train_data, args=args)
        
    #     # Perform evaluation without cross-validation
    #     mse = long_eval(test_data=test_data, args=args)
    #     auc, iauc, bs, ibs = surv_eval_pbc(test_id=test_id, test_data=test_data, train_data=train_data, data_all=data_all, args=args)

    # metrics = {
    #     "mse":       mse,
    #     "auc":       auc,
    #     "iauc":      iauc,
    #     "bs":        bs,
    #     "ibs":       ibs,
    #     "weight":    args.weight,
    #     "seed":      args.seed,      
    #     "epoch":     args.n_epoch,      
    #     "model_name": args.model,
    #     "fold":      args.use_cv
    # }

    # save_metrics_to_csv(metrics, args.d_long, csv_path=f"../Results/pbc_cv_log_{args.pred_steps}.csv")

    
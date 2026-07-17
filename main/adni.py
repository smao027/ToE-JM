##Import Package 
from shutil import copy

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
from Models.Gate import (Transformer3, Transformer2, Transformer1)
import numpy as np
import copy
from sklearn.preprocessing import MinMaxScaler
from eval import long_eval, surv_eval, surv_eval_pbc, surv_eval_adni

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


def data_preprocessing_cv(seed=123, n_folds=10):
    nfolds = n_folds
    data = pd.read_csv('../data/df_adni.csv')

        
    data['X2'] = data['X2'].astype('category').cat.codes
    # data = data.drop(columns=["X3"])
    # data = data.rename(columns={"X4": "X3"})

    x_cols = [f"X{i+1}" for i in range(4)]
    y_cols = [f"Y{i+1}" for i in range(7)]
    data = data.copy()  # 避免视图赋值问题
    data[x_cols] = data[x_cols].apply(pd.to_numeric, errors='coerce').astype('Float64')
    data[y_cols] = data[y_cols].apply(pd.to_numeric, errors='coerce').astype('Float64')

    print(data.head())
    data = data[data["obstime"] <= data["time"]].reset_index(drop=True)
    valid_ids = data['id'].value_counts()
    valid_ids = valid_ids[valid_ids > 1].index  # Only keep IDs with more than one record
    data = data[data['id'].isin(valid_ids)].reset_index(drop=True)

    print(data.head())


        # Shuffle IDs for cross-validation
    np.random.seed(seed)
    ids = np.array(sorted(data["id"].unique()))
    id_event = data.groupby("id")["event"].max()
    ids_event1 = id_event[id_event == 1].index.values
    ids_event0 = id_event[id_event == 0].index.values

    ids_event1 = np.array(ids_event1, copy=True)
    ids_event0 = np.array(ids_event0, copy=True)

    np.random.shuffle(ids_event1)
    np.random.shuffle(ids_event0)

    fold_ids = [[] for _ in range(n_folds)]

    for i, idx in enumerate(ids_event1):
        fold_ids[i % n_folds].append(idx)
    for i, idx in enumerate(ids_event0):
        fold_ids[i % n_folds].append(idx)

    folds = []
    for i in range(n_folds):
        test_ids = fold_ids[i]
        train_ids = np.concatenate(fold_ids[:i] + fold_ids[i+1:])
        train_data = data[data["id"].isin(train_ids)]
        test_data = data[data["id"].isin(test_ids)]
        validation_size = int(1/9 * len(train_ids))
        validation_ids = train_ids[:validation_size]
        train_ids = train_ids[validation_size:]
        
        train_data = data[data["id"].isin(train_ids)]
        validation_data = data[data["id"].isin(validation_ids)]

        y_scaler = MinMaxScaler(feature_range=(-1, 1))
        x_scaler = MinMaxScaler(feature_range=(-1, 1))
        y_cols = [f"Y{i+1}" for i in range(7)]
        x_cols = [f"X{i+1}" for i in range(4)]
        train_data.loc[:, y_cols] = y_scaler.fit_transform(train_data.loc[:, y_cols])
        validation_data.loc[:, y_cols] = y_scaler.transform(validation_data.loc[:, y_cols])
        test_data.loc[:, y_cols] = y_scaler.transform(test_data.loc[:, y_cols])
        train_data.loc[:, x_cols] = x_scaler.fit_transform(train_data.loc[:, x_cols])
        validation_data.loc[:, x_cols] = x_scaler.transform(validation_data.loc[:, x_cols])
        test_data.loc[:, x_cols] = x_scaler.transform(test_data.loc[:, x_cols])
        folds.append((train_ids, train_data, validation_ids, validation_data, test_ids, test_data, data))
    return folds, data


def train(train_id,  train_data, vali_id, vali_data, args, fold=None):
    d_long = args.d_long; d_base = args.d_base
    logger = logging.getLogger(__name__)
    if fold is not None:
        logger.info(f"Running fold {fold} with parameters: d_base={args.d_base}, n_epoch={args.n_epoch}")
    else:
        logger.info(f"Running with parameters: d_base={args.d_base}, n_epoch={args.n_epoch}")
    
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    print("start")

    if args.model == "ToE":
        model = Transformer3(d_long=args.d_long, d_base=args.d_base, d_model=args.d_model, nhead=args.nhead,n_expert= args.n_expert,num_decoder_layers=args.num_decoder_layers)

    if args.model == "Gate":
        model = Transformer2(d_long=args.d_long, d_base=args.d_base, d_model=args.d_model, nhead=args.nhead,n_expert= args.n_expert,
                    num_decoder_layers=args.num_decoder_layers)
    if args.model == "JM":
        model = Transformer1(d_long=args.d_long, d_base = args.d_base, d_model=args.d_model, nhead = args.nhead,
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
            if len(indices) < 1:  # 跳过空batch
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
            if args.model == "JM":
                loss = loss1 + loss2
            if args.model == "ToE":
                loss1 = args.d_long*loss1/3
                loss = loss1 + args.weight*loss2
                ratio = loss1.item() / (args.weight*loss2.item() + 1e-8)

                print(
                    f"[epoch {epoch}] "
                    f"long_loss={loss1.item():.4f}, "
                    f"surv_loss={args.weight*loss2.item():.4f}, "
                    f"surv_over_long={ratio:.4f}"
                )
            if args.model == "Gate":
                loss = 3*loss1/args.d_long + args.weight*loss2
            
            loss.backward()
            scheduler.step()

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
            if args.model == "JM":
                vali_loss += loss1 + loss2
            if args.model == "ToE":
                vali_loss += 3*loss1/args.d_long + args.weight*loss2
            if args.model == "Gate":
                vali_loss += 3*loss1/args.d_long + args.weight*loss2
                
        
            tokens += token

        vali_show = (vali_loss/tokens)
        #vali_values[seed,epoch] = vali_show
        if vali_show < curr_best:
            curr_best = vali_show
            best_model = copy.deepcopy(model.state_dict())
    
    # Save model with fold-specific name
    if fold is not None:
        model_path = f'../Saved_models/model_{args.source}_{args.model}_{args.seed}_fold_{fold}.pth'
    else:
        model_path = f'../Saved_models/model_{args.source}_{args.model}_{args.seed}.pth'
    model.load_state_dict(best_model)
    torch.save(copy.deepcopy(model.state_dict()), model_path)
    print(f'Model saved to {model_path}')


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run model with configurable parameters.")
    parser.add_argument("--model", type=str, default="ToE", help="Model type to use")
    parser.add_argument("--source", type=str, default="adni", help="Data source to use")
    parser.add_argument("--d_base", type=int, default=4, help="Baseline dimension parameter")
    parser.add_argument("--d_long", type=int, default=4, help="Longitudinal dimension parameter")
    parser.add_argument("--d_model", type=int, default=32, help="Dimension of the model")
    parser.add_argument("--nhead", type=int, default=4, help="Number of heads")
    parser.add_argument("--n_expert", type=int, default=4, help="Number of experts in the MoE model")
    parser.add_argument("--num_decoder_layers", type=int, default=7, help="Number of Encoders")
    parser.add_argument("--n_epoch", type=int, default=50, help="Number of epochs")
    parser.add_argument("--seed", type=int, default=11, help="Random seed for data generation")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size")
    parser.add_argument("--weight", type=float, default=0.1, help="Batch size")
    parser.add_argument("--use_cv", action='store_true', help="Use cross-validation")
    parser.add_argument("--fold", type=int, default=10, help="Number of folds for cross-validation")
    
    args = parser.parse_args()
    if args.use_cv:
        folds,data = data_preprocessing_cv(seed=args.seed, n_folds=args.fold)
        _, _, _, e_all, t_all, _ = get_tensors_JM(data.copy(),d_long = args.d_long, d_base = args.d_base)
        mse_list, auc_list, iauc_list, bs_list, ibs_list = [], [], [], [], []
        total_pred,total_e,total_t = [],[],[]
     
        total_BS = []
        total_AUC = []

        for fold_idx, (train_id, train_data, validation_id, validation_data, test_id, test_data, data_all) in enumerate(folds):
            print(f"Training on fold {fold_idx + 1}/{args.fold}")
            train(train_id=train_id, train_data=train_data, vali_id = validation_id, vali_data = validation_data, args=args, fold=fold_idx + 1)

            mse = long_eval(test_data=test_data, args=args, fold=fold_idx + 1)
            mse_list.append(mse)
            pred, e, t = surv_eval_adni(test_id=test_id, test_data=test_data, train_data=train_data, data_all=data_all, args=args, fold=fold_idx + 1)
            #mse_list.append(mse)
            total_pred.append(pred)
            total_e.append(e)
            total_t.append(t)
            
        final_pred = [np.concatenate(arrays, axis=0) for arrays in zip(*total_pred)]
        final_e = [np.concatenate(arrays, axis=0) for arrays in zip(*total_e)]
        final_t = [np.concatenate(arrays, axis=0) for arrays in zip(*total_t)]

        landmark_times = [4]
        AUC_array = np.zeros((len(landmark_times), 5))
        iAUC_array = np.zeros((len(landmark_times)))
        
        BS_array = np.zeros((len(landmark_times), 5))
        iBS_array = np.zeros((len(landmark_times)))
        for LT_index, LT in enumerate(landmark_times):
            pred_times = np.array([LT + 1, LT + 2,LT + 3,LT + 4,LT + 5], dtype=float)

            pred_LT = final_pred[LT_index]   # shape: (N_LT, len(pred_times))
            e_LT    = final_e[LT_index]      # shape: (N_LT,)
            t_LT    = final_t[LT_index]      # shape: (N_LT,)
            
            auc, iauc = AUC(pred_LT, e_LT, t_LT, pred_times)
            print(iauc)
            AUC_array[LT_index, :] = auc
            iAUC_array[LT_index] = iauc
            
            bs, ibs = Brier(pred_LT, e_LT, t_LT, e_all.numpy(), t_all.numpy(), LT,np.array(pred_times))
            BS_array[LT_index, :] = bs
            iBS_array[LT_index] = ibs
        
        save_path = f"../Results/{args.source}_summary_metrics_longg.csv"
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        
        mse_mat = np.vstack(mse_list)          
        mse_mean = np.nanmean(mse_mat, axis=0) 
        mse_cols = {f"mse_Y{i+1}": float(mse_mean[i]) for i in range(args.d_long)}

        mse = np.nanmean(mse_list)
        metrics = pd.DataFrame({
            "auc":       [AUC_array.tolist()],
            "iauc":      [iAUC_array.tolist()],
            "bs":        [BS_array.tolist()],
            "ibs":       [iBS_array.tolist()],
            "seed":      args.seed,           
            "model_name": args.model,
            **mse_cols
        })
        if not os.path.exists(save_path):
            metrics.to_csv(save_path, index=False, header=True)
        else:
            metrics.to_csv(save_path, index=False, mode='a', header=False)
    
        print(f"\n✅ Evaluation complete. Results appended to {save_path}")


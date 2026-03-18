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
from Models.Gate import (Transformer3, Transformer2, Transformer1)
import numpy as np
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


def data_preprocessing(seed = 123):
    data = pd.read_csv('../data/adni_final.csv')
    print(data.head())
    data['X2'] = data['X2'].astype('category').cat.codes
    minmax_scaler = MinMaxScaler(feature_range=(-1,1))
    x_cols = ['X1', 'X3', 'X4']
    y_cols = [f"Y{i+1}" for i in range(7)]
    data = data.copy()  # 避免视图赋值问题
    data[x_cols] = data[x_cols].apply(pd.to_numeric, errors='coerce').astype('Float64')
    data[y_cols] = data[y_cols].apply(pd.to_numeric, errors='coerce').astype('Float64')

    data.loc[:,x_cols] = minmax_scaler.fit_transform(data.loc[:,x_cols])
    valid_ids = data['id'].value_counts()
    valid_ids = valid_ids[valid_ids > 1].index             # 只保留条数 >1 的 id
    data = data[data['id'].isin(valid_ids)].reset_index(drop=True)
    print(data.head())
    I = data['id'].nunique()
    random_id = range(I) #np.random.permutation(range(I))
    train_id = random_id[0:int(0.6*I)]
    test_id = random_id[int(0.4*I):I]
    
    train_data = data[data["id"].isin(train_id)]
    test_data = data[data["id"].isin(test_id)]

    return train_id, train_data, test_id, test_data, data


def data_preprocessing_cv(seed=123, n_folds=10):
    nfolds = n_folds
    data = pd.read_csv('../data/df_final.csv')
    print(data.head())
        
    data['X2'] = data['X2'].astype('category').cat.codes
    minmax_scaler = MinMaxScaler(feature_range=(-1,1))
    x_cols = ['X1', 'X3', 'X4']
    y_cols = [f"Y{i+1}" for i in range(7)]
    data = data.copy()  # 避免视图赋值问题
    data[x_cols] = data[x_cols].apply(pd.to_numeric, errors='coerce').astype('Float64')
    data[y_cols] = data[y_cols].apply(pd.to_numeric, errors='coerce').astype('Float64')

    data.loc[:,x_cols] = minmax_scaler.fit_transform(data.loc[:,x_cols])
    valid_ids = data['id'].value_counts()
    valid_ids = valid_ids[valid_ids > 1].index  # Only keep IDs with more than one record
    data = data[data['id'].isin(valid_ids)].reset_index(drop=True)
    print(data.head())

    # Shuffle IDs for cross-validation
    np.random.seed(seed)
    ids = data["id"].unique()
    ids = np.sort(ids)
    fold_ids = np.array_split(ids, nfolds)

    folds = []
    for i in range(nfolds):
        test_ids = fold_ids[i]
        train_ids = np.concatenate(fold_ids[:i] + fold_ids[i+1:])
        validation_size = int(0.1 * len(train_ids))
        validation_ids = train_ids[:validation_size]
        train_ids = train_ids[validation_size:]
        
        train_data = data[data["id"].isin(train_ids)]
        validation_data = data[data["id"].isin(validation_ids)]
        test_data = data[data["id"].isin(test_ids)]
        
        folds.append((train_ids, train_data, validation_ids, validation_data, test_ids, test_data, data))
    return folds


def train(train_id,  train_data, vali_id, vali_data,  args, fold=None):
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
    vali_data.loc[:,y_cols] = minmax_scaler.fit_transform(vali_data.loc[:,y_cols])
    print("start")

    if args.model == "ToE":
        model = Transformer3(d_long=args.d_long, d_base=args.d_base, d_model=args.d_model, nhead=args.nhead,n_expert= args.n_expert,
                    num_decoder_layers=args.num_decoder_layers)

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

        vali_loss += 3*loss1/args.d_long + args.weight*loss2
        tokens += token

        vali_show = (vali_loss/tokens)
        #vali_values[seed,epoch] = vali_show
        if vali_show < curr_best:
            curr_best = vali_show
            print(f"updated at epoch: {epoch}")
            print(f"current best validation loss: {curr_best:.2f}")
            best_model = model.state_dict()

    
    print(f'Training completed. Best validation loss: {curr_best:.2f}')
    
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
    parser.add_argument("--source", type=str, default="adni", help="Data source to use")
    parser.add_argument("--d_base", type=int, default=4, help="Baseline dimension parameter")
    parser.add_argument("--d_long", type=int, default=7, help="Longitudinal dimension parameter")
    parser.add_argument("--d_model", type=int, default=32, help="Dimension of the model")
    parser.add_argument("--nhead", type=int, default=4, help="Number of heads")
    parser.add_argument("--n_expert", type=int, default=4, help="Number of experts in the MoE model")
    parser.add_argument("--num_decoder_layers", type=int, default=7, help="Number of Encoders")
    parser.add_argument("--pred_steps", type=int, default=6, help="Prediction steps")
    parser.add_argument("--n_epoch", type=int, default=50, help="Number of epochs")
    parser.add_argument("--seed", type=int, default=11, help="Random seed for data generation")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size")
    parser.add_argument("--weight", type=float, default=1, help="Batch size")
    parser.add_argument("--censor_rate", type=str, default="0.59", help="Censoring rate")
    parser.add_argument("--use_cv", action='store_true', help="Use cross-validation")
    parser.add_argument("--fold", type=int, default=10, help="Number of folds for cross-validation")
    
    args = parser.parse_args()
    if args.use_cv:
        folds = data_preprocessing_cv(seed=args.seed, n_folds=args.fold)
        mse_list, auc_list, iauc_list, bs_list, ibs_list = [], [], [], [], []
        total_pred,total_e,total_t = [],[],[]
        for fold_idx, (train_id, train_data, validation_id, validation_data, test_id, test_data, data_all) in enumerate(folds):
            print(f"Training on fold {fold_idx + 1}/{args.fold}")
            train(train_id=train_id, train_data=train_data, vali_id= validation_id, vali_data= validation_data, args=args, fold=fold_idx + 1)
            
            # Perform fold-specific evaluation
            #mse = long_eval(test_data=test_data, args=args, fold=fold_idx + 1)
            pred, e, t = surv_eval_adni(test_id=test_id, test_data=test_data, train_data=train_data, data_all=data_all, args=args, fold=fold_idx + 1)
            #mse_list.append(mse)
            total_pred.append(pred)
            total_e.append(e)
            total_t.append(t)
        # Calculate average metrics across folds
        #mse = np.nanmean(mse_list)
        final_pred = [np.concatenate(arrays, axis=0) for arrays in zip(*total_pred)]
        final_e = [np.concatenate(arrays, axis=0) for arrays in zip(*total_e)]
        final_t = [np.concatenate(arrays, axis=0) for arrays in zip(*total_t)]
        eval_times = [2, 3, 4, 5]  # 绝对时间
        print(final_pred[0].shape)
        auc, _= AUC(final_pred[0], final_e[0], final_t[0], 2)
        print(auc)
        auc, _= AUC(final_pred[1], final_e[1], final_t[1], 3)
        print(auc)
        auc, _= AUC(final_pred[2], final_e[2], final_t[2], 4)
        print(auc)
        auc, _= AUC(final_pred[3], final_e[3], final_t[3], 5)
        print(auc)
            
        
            # # Brier / iBS：若你的 Brier 函数签名是 (.., LT, pred_windows)，
            # # 没有 LT 时可把 LT 设为 0、pred_windows=[u]（按绝对时间评估）。
            # bs, ibs = Brier(
            #     surv_pred, e1, t1,
            #     np.asarray(e_train).ravel(), np.asarray(t_train).ravel(),
            #     0.0, np.array([u], dtype=float)
            # )
            # BS_array[i_sim, j, :len(bs)] = bs
            # iBS_array[i_sim, j] = ibs
                
    # #mse = long_eval(test_data = test_data,args = args)
    # auc, iauc = surv_eval_adni(test_id = test_id, test_data = test_data, train_data = train_data, data_all = data_all, args = args)

    # metrics = {
    #     "mse":       mse,
    #     "auc":            auc,
    #     "iauc":           iauc,
    #     "bs":             bs,
    #     "ibs":            ibs,
    #     "weight":         args.weight,
    #     "seed":           args.seed,      
    #     "epoch":          args.n_epoch,      
    #     "model_name":     args.model 
    # }

    # save_metrics_to_csv(metrics, args.d_long, csv_path=f"../Results/pbc_metric_log_{args.pred_steps}.csv")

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


def data_preprocessing(source, seed = 123):
    if source == 'JM':
        data = pd.read_pickle('../data/simulated_data.pkl')
    if source == "LSR":
        file_path = f"./data/DIVAT_sim_1000_visit_1000_long_3_seed_{seed}.pkl"
        data = pd.read_pickle(file_path)
        data["cum_hazard"] = data.groupby("id")["Zeta"].cumsum()
        data["true"] = np.exp(-data["cum_hazard"])
        ## split train/test
    if source == "pbc":
        data = pd.read_csv('../data/pbc.csv')
        data['X1'] = data['X1'].astype('category').cat.codes
        data['X3'] = data['X3'].astype('category').cat.codes
    if source == "ToE":
        file_path = f"../data/JM_sim_1000_visit_1000_long_3_seed_{seed}.csv"
        data = pd.read_csv(file_path)
    print(data.head())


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


def train(id, data, d_long = 3, d_base = 2, pred_steps = 3,
         d_model = 32, nhead = 4, n_expert = 4, 
         num_decoder_layers = 7,n_epoch = 2, batch_size = 32,seed = 123, Model = "Gate",weight = 0.1,censor_rate = "0.59"):
    
    logger = logging.getLogger(__name__)
    logger.info(f"Running with parameters: d_base={d_base}, pred_steps={pred_steps}, n_epoch={n_epoch}")
    
    torch.manual_seed(seed)
    np.random.seed(seed)
    minmax_scaler = MinMaxScaler(feature_range=(-1,1))
    y_cols = [f"Y{i+1}" for i in range(d_long)]
    train_data.loc[:,y_cols] = minmax_scaler.fit_transform(train_data.loc[:,y_cols])
    print("start")
    train_long, train_base, train_mask, e_train, t_train, train_obs_time = get_tensors_JM(train_data.copy(),d_long = d_long, d_base = d_base)

    if Model == "Gate":
        model = Transformer2(d_long=d_long, d_base=d_base, d_model=d_model, nhead=nhead,n_expert= n_expert,
                    num_decoder_layers=num_decoder_layers)
    if Model == "JM":
        model = Transformer1(d_long=d_long, d_base=d_base, d_model=d_model, nhead=nhead,
                    num_decoder_layers=num_decoder_layers)
    model.to('cuda')
    model.apply(init_weights)
    model = model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=0, betas=(0.9, 0.98), eps=1e-9)
    scheduler = get_std_opt(optimizer, d_model=d_model, warmup_steps=200, factor=0.2)
    
    n_epoch = n_epoch 
    batch_size = batch_size 
    
        
    loss_values = []
    for epoch in range(n_epoch):
        running_loss = 0
        train_id = np.random.permutation(id)
        for batch in range(0, len(train_id), batch_size):
            optimizer.zero_grad()
                
            indices = train_id[batch:batch+batch_size]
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
            print("loss1", loss1)
            print("loss2", loss2)
            loss = loss1 + weight*loss2
            loss.backward()
            scheduler.step()
            running_loss += loss
            
        loss_values.append(running_loss.tolist())
    plt.plot((loss_values-np.min(loss_values))/(np.max(loss_values)-np.min(loss_values)), 'b-')
    plt.savefig('../plots/loss.png')
    plt.close()
    print('Training complete. Loss values saved to loss.png')
    torch.save(model.state_dict(), f'../Saved_models/model_{Model}_{seed}_{censor_rate}.pth')
    print('Model saved to model.pth')





if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run model with configurable parameters.")
    parser.add_argument("--model", type=str, default="Gate", help="Model type to use")
    parser.add_argument("--source", type=str, default="ToE", help="Data source to use")
    parser.add_argument("--d_base", type=int, default=2, help="Baseline dimension parameter")
    parser.add_argument("--d_long", type=int, default=3, help="Longitudinal dimension parameter")
    parser.add_argument("--d_model", type=int, default=32, help="Dimension of the model")
    parser.add_argument("--nhead", type=int, default=4, help="Number of heads")
    parser.add_argument("--num_decoder_layers", type=int, default=7, help="Number of Encoders")
    parser.add_argument("--pred_steps", type=int, default=6, help="Prediction steps")
    parser.add_argument("--n_epoch", type=int, default=50, help="Number of epochs")
    parser.add_argument("--seed", type=int, default=11, help="Random seed for data generation")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size")
    parser.add_argument("--weight", type=float, default=0.1, help="Batch size")
    parser.add_argument("--censor_rate", type=str, default="0.59", help="Censoring rate")
    parser.add_argument("--step", type=float, default=6, help="Prediction analysis step")
    parser.add_argument("--lasttime", type=float, default=0.3, help="Prediction end time")
    args = parser.parse_args()
    train_id, train_data, test_id, test_data, data_all= data_preprocessing(source = args.source, seed=args.seed)
    train(id = train_id, data = train_data, d_long = args.d_long, d_base = args.d_base, pred_steps = args.pred_steps, n_epoch = args.n_epoch,seed = args.seed,Model = args.model, weight = args.weight,censor_rate = args.censor_rate)
    mse = long_eval(test_data = test_data,args = args)
    auc, iauc, bs, ibs = surv_eval(test_id = test_id, test_data = test_data, train_data = train_data, data_all = data_all, args = args)

    metrics = {
        "mse":       mse,
        "auc":            auc,
        "iauc":           iauc,
        "bs":             bs,
        "ibs":            ibs,
        "weight":         args.weight,
        "seed":           args.seed,      
        "epoch":          args.n_epoch,      
        "model_name":     args.model 
    }

    save_metrics_to_csv(metrics, args.d_long, csv_path=f"../Results/pbc_metric_log_{args.pred_steps}.csv")

# ##Import Package 
# import torch
# import argparse
# import logging
# import numpy as np
# import pandas as pd
# import matplotlib.pyplot as plt
# from lifelines import KaplanMeierFitter
# import pickle
# import sys
# import csv
# import os
# import time
# current_dir = os.path.dirname(os.path.abspath(__file__))
# parent_dir = os.path.dirname(current_dir)
# sys.path.append(parent_dir)
# from Functions.util import (get_tensors_JM, get_mask, init_weights, get_std_opt,get_input)
# from Functions.loss import (long_loss, surv_loss)
# from Functions.metrics import (AUC, Brier, MSE, brier_fast)
# from Models.Gate import (Transformer2, Transformer1, Transformer3)
# import numpy as np
# from sklearn.preprocessing import MinMaxScaler
# from eval import long_eval, surv_eval, surv_eval_pbc, surv_eval_pbc_t

# from datetime import datetime

# def save_metrics_to_csv(metrics: dict, d_long: int, csv_path: str = "model_metrics.csv"):
#     """
#     Save metrics to CSV, expanding specific metrics (like 'mse', 'bs') into multiple columns.

#     Parameters
#     ----------
#     metrics : dict
#         Dictionary of metric_name -> value.
#     d_long : int
#         Number of longitudinal outcomes, controls expansion length.
#     csv_path : str
#         Output CSV path.
#     """

#     metrics_to_expand = ['mse']  # Only these metrics will be expanded

#     row = {}
#     for key, value in metrics.items():
#         if key in metrics_to_expand and isinstance(value, (list, tuple)) and len(value) == d_long:
#             for i in range(d_long):
#                 row[f"{key}_Y{i+1}"] = value[i]
#         elif isinstance(value, (int, float, str, np.float32)):  # Handle non-iterable types
#             row[key] = value
#         elif isinstance(value, (list, tuple)):  # Handle iterable types
#             row[key] = ";".join(map(str, value))
#         else:
#             row[key] = str(value)  # Fallback for other types

#     row["timestamp"] = datetime.now().isoformat(timespec="seconds")

#     file_exists = os.path.isfile(csv_path)

#     if file_exists:
#         with open(csv_path, mode="r") as f:
#             existing_headers = f.readline().strip().split(',')
#     else:
#         existing_headers = list(row.keys())

#     with open(csv_path, mode="a", newline="") as f:
#         writer = csv.DictWriter(f, fieldnames=existing_headers)
#         if not file_exists:
#             writer.writeheader()
#         writer.writerow(row)

#     print(f"Metrics saved to {csv_path}")


# def data_preprocessing(source, seed = 123):
#     if source == 'JM':
#         data = pd.read_pickle('./data/simulated_data.pkl')
#     if source == "LSR":
#         file_path = f"./data/DIVAT_sim_1000_visit_1000_long_3_seed_{seed}.pkl"
#         data = pd.read_pickle(file_path)
#         data["cum_hazard"] = data.groupby("id")["Zeta"].cumsum()
#         data["true"] = np.exp(-data["cum_hazard"])
#         ## split train/test
#     if source == "pbc":
#         data = pd.read_csv('../data/pbc.csv')
#     print(data.head())
#     data['X1'] = data['X1'].astype('category').cat.codes
#     data['X3'] = data['X3'].astype('category').cat.codes

#     valid_ids = data['id'].value_counts()
#     valid_ids = valid_ids[valid_ids > 1].index             # 只保留条数 >1 的 id
#     data = data[data['id'].isin(valid_ids)].reset_index(drop=True)
#     print(data.head())
#     I = data['id'].nunique()
#     random_id = range(I) #np.random.permutation(range(I))
#     train_id = random_id[0:int(0.6*I)]
#     test_id = random_id[int(0.4*I):I]

#     train_data = data[data["id"].isin(train_id)]
#     test_data = data[data["id"].isin(test_id)]

#     return train_id, train_data, test_id, test_data, data

# def data_preprocessing_cv(source, seed=123, n_folds=10):
#     if source == 'JM':
#         data = pd.read_pickle('./data/simulated_data.pkl')
#     if source == "LSR":
#         file_path = f"./data/DIVAT_sim_1000_visit_1000_long_3_seed_{seed}.pkl"
#         data = pd.read_pickle(file_path)
#         data["cum_hazard"] = data.groupby("id")["Zeta"].cumsum()
#         data["true"] = np.exp(-data["cum_hazard"])
#     if source == "pbc":
#         data = pd.read_csv('../data/pbc.csv')
#     print(data.head())
#     data['X1'] = data['X1'].astype('category').cat.codes
#     data['X3'] = data['X3'].astype('category').cat.codes
#     for col in ['obstime', 'time']:
#         if col in data.columns:
#             data[col] = data[col].astype(float) * 365.0
#     valid_ids = data['id'].value_counts()
#     valid_ids = valid_ids[valid_ids > 1].index  # Only keep IDs with more than one record
#     data = data[data['id'].isin(valid_ids)].reset_index(drop=True)
#     print(data.head())

#     # Shuffle IDs for cross-validation
#     np.random.seed(seed)
#     ids = np.array(sorted(data["id"].unique()))
#     id_event = data.groupby("id")["event"].max()
#     ids_event1 = id_event[id_event == 1].index.values
#     ids_event0 = id_event[id_event == 0].index.values

#     np.random.shuffle(ids_event1)
#     np.random.shuffle(ids_event0)

#     fold_ids = [[] for _ in range(n_folds)]

#     for i, idx in enumerate(ids_event1):
#         fold_ids[i % n_folds].append(idx)
#     for i, idx in enumerate(ids_event0):
#         fold_ids[i % n_folds].append(idx)

#     folds = []
#     for i in range(n_folds):
#         test_ids = fold_ids[i]
#         train_ids = np.concatenate(fold_ids[:i] + fold_ids[i+1:])
#         train_data = data[data["id"].isin(train_ids)]
#         test_data = data[data["id"].isin(test_ids)]
#         validation_size = int(1/9 * len(train_ids))
#         validation_ids = train_ids[:validation_size]
#         train_ids = train_ids[validation_size:]
        
#         train_data = data[data["id"].isin(train_ids)]
#         validation_data = data[data["id"].isin(validation_ids)]

        
#         folds.append((train_ids, train_data, validation_ids, validation_data, test_ids, test_data, data))
#     return folds, data

# def train(train_id,  train_data, vali_id, vali_data,  args, fold=None):
#     d_long = args.d_long; d_base = args.d_base
#     logger = logging.getLogger(__name__)
    
#     if fold is not None:
#         logger.info(f"Running fold {fold} with parameters: d_base={args.d_base}, pred_steps={args.pred_steps}, n_epoch={args.n_epoch}")
#     else:
#         logger.info(f"Running with parameters: d_base={args.d_base}, pred_steps={args.pred_steps}, n_epoch={args.n_epoch}")
    
#     torch.manual_seed(args.seed)
#     np.random.seed(args.seed)
#     minmax_scaler = MinMaxScaler(feature_range=(-1,1))
#     y_cols = [f"Y{i+1}" for i in range(d_long)]
#     train_data.loc[:,y_cols] = minmax_scaler.fit_transform(train_data.loc[:,y_cols])
#     vali_data.loc[:,y_cols] = minmax_scaler.transform(vali_data.loc[:,y_cols])
#     print("start")
#     if args.model == "ToE":
#         model = Transformer3(d_long=d_long, d_base=args.d_base, d_model=args.d_model, nhead=args.nhead,n_expert= args.n_expert,
#                     num_decoder_layers=args.num_decoder_layers)

#     if args.model == "Gate":
#         model = Transformer2(d_long=d_long, d_base=args.d_base, d_model=args.d_model, nhead=args.nhead,n_expert= args.n_expert,
#                     num_decoder_layers=args.num_decoder_layers)
#     if args.model == "JM":
#         model = Transformer1(d_long=d_long, d_base = args.d_base, d_model=args.d_model, nhead = args.nhead,
#                     num_decoder_layers = args.num_decoder_layers)
#     model.to('cuda')
#     model.apply(init_weights)
#     model = model.train()
#     optimizer = torch.optim.Adam(model.parameters(), lr=0, betas=(0.9, 0.98), eps=1e-9)
#     scheduler = get_std_opt(optimizer, d_model=args.d_model, warmup_steps=200, factor=0.2)

#     curr_best = 100000000
#     for epoch in range(args.n_epoch):
        
#         for batch in range(0, len(train_id), args.batch_size):
#             optimizer.zero_grad()
                
#             indices = train_id[batch:batch+args.batch_size]
#             if len(indices) == 1:  # 跳过空batch
#                 continue
#             batch_data = train_data[train_data["id"].isin(indices)]
                
#             batch_long, batch_base, batch_mask, batch_e, batch_t, obs_time = get_tensors_JM(batch_data.copy(),d_long = d_long, d_base = d_base)
#             input_mask = get_input(batch_mask) #Remove the last non-zero Column

#             batch_long_inp = (input_mask.unsqueeze(-1)*batch_long)[:,:-1,:].to('cuda'); batch_long_out = batch_long[:,1:,:].to('cuda') 
#             batch_base_input = (input_mask.unsqueeze(-1)*batch_base)[:,:-1,:].to('cuda'); 
#             batch_mask_inp = get_mask(input_mask[:,:-1]).to('cuda')
#             batch_mask_out = batch_mask[:,1:].unsqueeze(2).to('cuda') 
#             obs_time = obs_time.to('cuda')
#             yhat_long, yhat_surv = model(batch_long_inp, batch_base_input, batch_mask_inp,
#                             obs_time[:,:-1].to('cuda'), obs_time[:,1:].to('cuda'))
#             loss1, _ = long_loss(yhat_long, batch_long_out, batch_mask_out)
#             loss2 = surv_loss(yhat_surv, batch_mask, batch_e)
    
#             loss = loss1 + args.weight*loss2
#             loss.backward()
#             scheduler.step()


#         model = model.eval()
#         vali_loss = 0
#         tokens = 0
#         for batch in range(0, len(vali_id), args.batch_size):
#             indices = vali_id[batch:batch+args.batch_size]
#             v_batch_data = vali_data[vali_data["id"].isin(indices)]
#             v_batch_long, v_batch_base, v_batch_mask, v_batch_e, v_batch_t, v_obs_time = get_tensors_JM(v_batch_data.copy(),d_long = d_long, d_base = d_base)
#             with torch.no_grad():
#                 input_mask = get_input(v_batch_mask)
#                 v_batch_long_inp = (input_mask.unsqueeze(-1)*v_batch_long)[:,:-1,:].to('cuda'); v_batch_long_out = v_batch_long[:,1:,:].to('cuda') 
#                 v_batch_base_input = (input_mask.unsqueeze(-1)*v_batch_base)[:,:-1,:].to('cuda'); 
#                 v_batch_mask_inp = get_mask(input_mask[:,:-1]).to('cuda')
#                 v_batch_mask_out = v_batch_mask[:,1:].unsqueeze(2).to('cuda') 
#                 v_obs_time = v_obs_time.to('cuda')
#                 yhat_long, yhat_surv = model(v_batch_long_inp, v_batch_base_input, v_batch_mask_inp,
#                                 v_obs_time[:,:-1].to('cuda'), v_obs_time[:,1:].to('cuda'))
#                 loss1, token = long_loss(yhat_long, v_batch_long_out, v_batch_mask_out)
#                 loss2 = surv_loss(yhat_surv, v_batch_mask, v_batch_e)

#         vali_loss += loss1 + args.weight*loss2
#         tokens += token

#         vali_show = (vali_loss/tokens)
#         #vali_values[seed,epoch] = vali_show
#         if vali_show < curr_best:
#             curr_best = vali_show
#             best_model = model.state_dict()

    
#     print(f'Training completed. Best validation loss: {curr_best:.2f}')
    
#     # Save model with fold-specific name
#     if fold is not None:
#         model_path = f'../Saved_models/model_{args.source}_{args.model}_{args.seed}_fold_{fold}.pth'
#     else:
#         model_path = f'../Saved_models/model_{args.source}_{args.model}_{args.seed}.pth'
#     torch.save(best_model, model_path)
#     print(f'Model saved to {model_path}')


# if __name__ == "__main__":
#     parser = argparse.ArgumentParser(description="Run model with configurable parameters.")
#     parser.add_argument("--model", type=str, default="ToE", help="Model type to use")
#     parser.add_argument("--source", type=str, default="pbc", help="Data source to use")
#     parser.add_argument("--d_base", type=int, default=3, help="Baseline dimension parameter")
#     parser.add_argument("--d_long", type=int, default=1, help="Longitudinal dimension parameter")
#     parser.add_argument("--d_model", type=int, default=32, help="Dimension of the model")
#     parser.add_argument("--nhead", type=int, default=4, help="Number of heads")
#     parser.add_argument("--n_expert", type=int, default=4, help="Number of experts in the MoE model")
#     parser.add_argument("--num_decoder_layers", type=int, default=7, help="Number of Encoders")
#     parser.add_argument("--pred_steps", type=int, default=6, help="Prediction steps")
#     parser.add_argument("--n_epoch", type=int, default=50, help="Number of epochs")
#     parser.add_argument("--seed", type=int, default=1, help="Random seed for data generation")
#     parser.add_argument("--batch_size", type=int, default=32, help="Batch size")
#     parser.add_argument("--weight", type=float, default=0.1, help="Weight for the survival loss")
#     parser.add_argument("--censor_rate", type=str, default="0.59", help="Censoring rate")
#     parser.add_argument("--start", type=float, default=5, help="dynamic prediction start time")
#     parser.add_argument("--use_cv", action='store_true', help="Use cross-validation")
#     parser.add_argument("--fold", type=int, default=10, help="Number of folds for cross-validation")

#     args = parser.parse_args()

#     start = time.time()

#     if args.use_cv:
#         folds, data = data_preprocessing_cv(source=args.source, seed=args.seed, n_folds=args.fold)
#         _, _, _, e_all, t_all, _ = get_tensors_JM(data.copy(),d_long = args.d_long, d_base = args.d_base)
#         # mse_list, auc_list, iauc_list, bs_list, ibs_list = [], [], [], [], []
#         mse_list, pred_list, e_list, t_list = [], [], [], []
#         for fold_idx, (train_id, train_data, validation_id, validation_data, test_id, test_data, data_all) in enumerate(folds):

#             train(train_id=train_id, train_data=train_data, vali_id= validation_id, vali_data= validation_data, args=args, fold=fold_idx + 1)
            
#             # Perform fold-specific evaluation
#             mse = long_eval(test_data=test_data, args=args, fold=fold_idx + 1)
#             pred, e, t = surv_eval_pbc_t(test_id=test_id, test_data=test_data, train_data=train_data, data_all=data_all, args=args, fold=fold_idx + 1)
#             LT = args.start*365
#             step = 0.5*365
#             u_max = 8.0*365
#             pred_times = np.arange(np.ceil((LT + 1e-9)/step) * step, u_max + 1e-9, step)
#             auc, iauc = AUC(pred, np.array(e), np.array(t), np.array(pred_times))
#             _, _, _, train_e, train_t, _  = get_tensors_JM(train_data.copy(), d_long = args.d_long, d_base = args.d_base)
#             kmf_c = KaplanMeierFitter()
#             kmf_c.fit(train_t,~train_e)
#             bs= brier_fast(pred, e, t, kmf_c, LT, pred_times)
#             # print(f"[Fold {fold_idx + 1}] AUC = {auc}, iAUC = {iauc:.4f}, BS = {bs:.4f}, IBS = {ibs:.4f}")
#             print(f"[Fold {fold_idx + 1}] AUC = {auc}, iAUC = {iauc:.4f}, BS = {bs}")
#             mse_list.append(mse)
#             pred_list.append(pred)
#             e_list.append(e)
#             t_list.append(t)
#             # auc_list.append(auc)
#             # iauc_list.append(iauc)
#             # bs_list.append(bs)
#             # ibs_list.append(ibs)



#         final_pred =np.concatenate(pred_list, axis=0) 
#         final_e = np.concatenate(e_list, axis=0)
#         final_t = np.concatenate(t_list, axis=0)
        
#         save_dict = {
#             "e": np.array(final_e, dtype=int),
#             "t": np.array(final_t, dtype=float),
#         }

#         # 展开每个时间点的预测列
#         for j, pt in enumerate(pred_times):
#             col_name = f"pred_t{j+1}_time{pt:.2f}"
#             save_dict[col_name] = final_pred[:, j]

#         save_df = pd.DataFrame(save_dict)

#         csv_path = os.path.join(
#             "./Results",
#             f"{args.source}_{args.model}_seed{args.seed}_LT{LT}_cv_preds.csv"
#         )

#         file_exists = os.path.exists(csv_path)
#         # 追加写入：第一次写 header，之后不写 header
#         save_df.to_csv(csv_path,
#                        mode="a",
#                        header=not file_exists,
#                        index=False)

#         print(f"✅ Appended {len(save_df)} rows to {csv_path}")

#         LT = args.start*365
#         step = 0.5*365
#         u_max = 8.0*365
#         pred_times = np.arange(np.ceil((LT + 1e-9)/step) * step, u_max + 1e-9, step)
#         auc, iauc = AUC(final_pred, np.array(final_e), np.array(final_t), np.array(pred_times))
#         bs= brier_fast(final_pred, final_e, final_t,
#                     kmf_c, LT, pred_times)
#         print(f"Overall AUC: {auc}")
#         print(f"Overall IAUC: {iauc}")
#         bs, ibs = Brier(final_pred, np.array(final_e), np.array(final_t),  e_all.numpy(), t_all.numpy(), LT,np.array(pred_times))
#         print(f"Overall Brier Score: {bs}")
#         print(f"Overall Integrated Brier Score: {ibs}")
#         # for i in range(len(landmark_times)):
#         #     auc, _ = AUC(final_pred[i], final_e[i], final_t[i], np.array([i+2]))
#         #     print("Overall AUC for LT ", landmark_times[i], " is ", auc)
#         # Calculate average metrics across folds
#         mse = np.nanmean(mse_list)
#         # auc = np.nanmean(auc_list, axis=0)
#         # iauc = np.nanmean(iauc_list)
#         # bs = np.nanmean(bs_list, axis=0)
#         # ibs = np.nanmean(ibs_list)
#         # print(mse, auc, iauc, bs, ibs)

#     else:
#         train_id, train_data, test_id, test_data, data_all = data_preprocessing(source=args.source, seed=args.seed)
#         train(id=train_id, train_data=train_data, args=args)
        
#         # Perform evaluation without cross-validation
#         mse = long_eval(test_data=test_data, args=args)
#         auc, iauc, bs, ibs = surv_eval_pbc(test_id=test_id, test_data=test_data, train_data=train_data, data_all=data_all, args=args)
    
#     peak = torch.cuda.max_memory_allocated()
#     print(f"Peak memory used: {peak / 1024**2:.2f} MB")

#     end = time.time()
#     print("total time:", (end-start)/60)
    
#     metrics = {
#         "mse":       mse,
#         "auc":       auc,
#         "iauc":      iauc,
#         "bs":        bs,
#         "ibs":       ibs,
#         "weight":    args.weight,
#         "seed":      args.seed,           
#         "model_name": args.model
#     }

#     save_metrics_to_csv(metrics, args.d_long, csv_path=f"../Results/pbc_cv_{args.start}.csv")



##Import Package 
import torch
import argparse
import logging
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from lifelines import KaplanMeierFitter
import pickle
import sys
import csv
import os
import time
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
sys.path.append(parent_dir)
from Functions.util import (get_tensors_JM, get_mask, init_weights, get_std_opt,get_input)
from Functions.loss import (long_loss, surv_loss)
from Functions.metrics import (AUC, Brier, MSE, brier_fast)
from Models.Gate import (Transformer2, Transformer1, Transformer3)
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from eval import long_eval, surv_eval, surv_eval_pbc, surv_eval_pbc_t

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
        elif isinstance(value, (int, float, str, np.float32)):  # Handle non-iterable types
            row[key] = value
        elif isinstance(value, (list, tuple)):  # Handle iterable types
            row[key] = ";".join(map(str, value))
        else:
            row[key] = str(value)  # Fallback for other types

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
        data = pd.read_pickle('./data/simulated_data.pkl')
    if source == "LSR":
        file_path = f"./data/DIVAT_sim_1000_visit_1000_long_3_seed_{seed}.pkl"
        data = pd.read_pickle(file_path)
        data["cum_hazard"] = data.groupby("id")["Zeta"].cumsum()
        data["true"] = np.exp(-data["cum_hazard"])
        ## split train/test
    if source == "pbc":
        data = pd.read_csv('../data/pbc.csv')
    print(data.head())
    data['X1'] = data['X1'].astype('category').cat.codes
    data['X3'] = data['X3'].astype('category').cat.codes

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

def data_preprocessing_cv(source, seed=123, n_folds=10):
    if source == 'JM':
        data = pd.read_pickle('./data/simulated_data.pkl')
    if source == "LSR":
        file_path = f"./data/DIVAT_sim_1000_visit_1000_long_3_seed_{seed}.pkl"
        data = pd.read_pickle(file_path)
        data["cum_hazard"] = data.groupby("id")["Zeta"].cumsum()
        data["true"] = np.exp(-data["cum_hazard"])
    if source == "pbc":
        data = pd.read_csv('../data/pbc.csv')
    print(data.head())
    data['X1'] = data['X1'].astype('category').cat.codes
    data['X3'] = data['X3'].astype('category').cat.codes
    y_cols = ['Y1']
    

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
        y_scaler.fit(train_data.loc[:, y_cols])
        train_data = train_data.copy()
        validation_data = validation_data.copy()
        test_data = test_data.copy()

        train_data.loc[:, y_cols] = y_scaler.transform(train_data.loc[:, y_cols])
        validation_data.loc[:, y_cols] = y_scaler.transform(validation_data.loc[:, y_cols])
        test_data.loc[:, y_cols] = y_scaler.transform(test_data.loc[:, y_cols])

        
        folds.append((train_ids, train_data, validation_ids, validation_data, test_ids, test_data, data))
    return folds, data

def train(train_id,  train_data, vali_id, vali_data,  args, fold=None):
    d_long = args.d_long; d_base = args.d_base
    logger = logging.getLogger(__name__)
    
    if fold is not None:
        logger.info(f"Running fold {fold} with parameters: d_base={args.d_base}, pred_steps={args.pred_steps}, n_epoch={args.n_epoch}")
    else:
        logger.info(f"Running with parameters: d_base={args.d_base}, pred_steps={args.pred_steps}, n_epoch={args.n_epoch}")
    
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    print("start")
    if args.model == "ToE":
        model = Transformer3(d_long=d_long, d_base=args.d_base, d_model=args.d_model, nhead=args.nhead,n_expert= args.n_expert,
                    num_decoder_layers=args.num_decoder_layers)

    if args.model == "Gate":
        model = Transformer2(d_long=d_long, d_base=args.d_base, d_model=args.d_model, nhead=args.nhead,n_expert= args.n_expert,
                    num_decoder_layers=args.num_decoder_layers)
    if args.model == "JM":
        model = Transformer1(d_long=d_long, d_base = args.d_base, d_model=args.d_model, nhead = args.nhead,
                    num_decoder_layers = args.num_decoder_layers)
    model.to('cuda')
    model.apply(init_weights)

    optimizer = torch.optim.Adam(model.parameters(), lr=0, betas=(0.9, 0.98), eps=1e-9)
    scheduler = get_std_opt(optimizer, d_model=args.d_model, warmup_steps=200, factor=0.2)
    model = model.train()
    curr_best = 100000000
    for epoch in range(args.n_epoch):

        sum_long = 0
        sum_surv = 0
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
    
            if args.model == "JM":
                loss = loss1 + loss2
            if args.model == "ToE":
                loss = loss1 + args.weight*loss2
            loss.backward()
            scheduler.step()
            sum_long += float(loss1.detach().item())
            sum_surv += float(loss2.detach().item())
            
        if args.model == "ToE":
            target_w = sum_long / (sum_surv + 1e-8)
            eta = 0.1
            args.weight = float(np.exp((1-eta)*np.log(args.weight) + eta*np.log(target_w)))
            ratio_epoch = sum_long / (args.weight*sum_surv + 1e-8)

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
                    vali_loss += loss1 + args.weight*loss2
        vali_loss += loss1 + args.weight*loss2
        tokens += token

        vali_show = (vali_loss/tokens)
        #vali_values[seed,epoch] = vali_show
        if vali_show < curr_best:
            curr_best = vali_show
            best_model = model.state_dict()

    
    print(f'Training completed. Best validation loss: {curr_best:.2f}')
    
    # Save model with fold-specific name
    if fold is not None:
        model_path = f'../Saved_models/model_{args.source}_{args.model}_{args.seed}_fold_{fold}.pth'
    else:
        model_path = f'../Saved_models/model_{args.source}_{args.model}_{args.seed}.pth'
    torch.save(best_model, model_path)
    print(f'Model saved to {model_path}')


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run model with configurable parameters.")
    parser.add_argument("--model", type=str, default="ToE", help="Model type to use")
    parser.add_argument("--source", type=str, default="pbc", help="Data source to use")
    parser.add_argument("--d_base", type=int, default=3, help="Baseline dimension parameter")
    parser.add_argument("--d_long", type=int, default=1, help="Longitudinal dimension parameter")
    parser.add_argument("--d_model", type=int, default=32, help="Dimension of the model")
    parser.add_argument("--nhead", type=int, default=4, help="Number of heads")
    parser.add_argument("--n_expert", type=int, default=4, help="Number of experts in the MoE model")
    parser.add_argument("--num_decoder_layers", type=int, default=7, help="Number of Encoders")
    parser.add_argument("--pred_steps", type=int, default=6, help="Prediction steps")
    parser.add_argument("--n_epoch", type=int, default=50, help="Number of epochs")
    parser.add_argument("--seed", type=int, default=1, help="Random seed for data generation")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size")
    parser.add_argument("--weight", type=float, default=0.1, help="Weight for the survival loss")
    parser.add_argument("--censor_rate", type=str, default="0.59", help="Censoring rate")
    parser.add_argument("--start", type=float, default=5, help="dynamic prediction start time")
    parser.add_argument("--use_cv", action='store_true', help="Use cross-validation")
    parser.add_argument("--fold", type=int, default=10, help="Number of folds for cross-validation")

    args = parser.parse_args()

    start = time.time()

    if args.use_cv:
        folds, data = data_preprocessing_cv(source=args.source, seed=args.seed, n_folds=args.fold)
        _, _, _, e_all, t_all, _ = get_tensors_JM(data.copy(),d_long = args.d_long, d_base = args.d_base)
        # mse_list, auc_list, iauc_list, bs_list, ibs_list = [], [], [], [], []
        mse_list, pred_list, e_list, t_list = [], [], [], []
        for fold_idx, (train_id, train_data, validation_id, validation_data, test_id, test_data, data_all) in enumerate(folds):

            train(train_id=train_id, train_data=train_data, vali_id= validation_id, vali_data= validation_data, args=args, fold=fold_idx + 1)
            
            # Perform fold-specific evaluation
            mse = long_eval(test_data=test_data, args=args, fold=fold_idx + 1)
            pred, e, t = surv_eval_pbc_t(test_id=test_id, test_data=test_data, train_data=train_data, data_all=data_all, args=args, fold=fold_idx + 1)
            LT = args.start
            step = 0.5
            u_max = 8.0
            pred_times = np.arange(np.ceil((LT + 1e-9)/step) * step, u_max + 1e-9, step)
            auc, iauc = AUC(pred, np.array(e), np.array(t), np.array(pred_times))
            _, _, _, train_e, train_t, _  = get_tensors_JM(train_data.copy(), d_long = args.d_long, d_base = args.d_base)
            kmf_c = KaplanMeierFitter()
            kmf_c.fit(train_t,~train_e)
            bs= brier_fast(pred, e, t, kmf_c, LT, pred_times)
            # print(f"[Fold {fold_idx + 1}] AUC = {auc}, iAUC = {iauc:.4f}, BS = {bs:.4f}, IBS = {ibs:.4f}")
            print(f"[Fold {fold_idx + 1}] AUC = {auc}, iAUC = {iauc:.4f}, BS = {bs}")
            mse_list.append(mse)
            pred_list.append(pred)
            e_list.append(e)
            t_list.append(t)
            # auc_list.append(auc)
            # iauc_list.append(iauc)
            # bs_list.append(bs)
            # ibs_list.append(ibs)



        final_pred =np.concatenate(pred_list, axis=0) 
        final_e = np.concatenate(e_list, axis=0)
        final_t = np.concatenate(t_list, axis=0)
        
        save_dict = {
            "e": np.array(final_e, dtype=int),
            "t": np.array(final_t, dtype=float),
        }

        # 展开每个时间点的预测列
        for j, pt in enumerate(pred_times):
            col_name = f"pred_t{j+1}_time{pt:.2f}"
            save_dict[col_name] = final_pred[:, j]

        save_df = pd.DataFrame(save_dict)

        csv_path = os.path.join(
            "./Results",
            f"{args.source}_{args.model}_seed{args.seed}_LT{LT}_cv_preds.csv"
        )

        file_exists = os.path.exists(csv_path)
        save_df.to_csv(csv_path,
                       mode="a",
                       header=not file_exists,
                       index=False)

        print(f"✅ Appended {len(save_df)} rows to {csv_path}")

        LT = args.start
        step = 0.5
        u_max = 8.0
        pred_times = np.arange(np.ceil((LT + 1e-9)/step) * step, u_max + 1e-9, step)
        auc, iauc = AUC(final_pred, np.array(final_e), np.array(final_t), np.array(pred_times))
        bs= brier_fast(final_pred, final_e, final_t,
                    kmf_c, LT, pred_times)
        print(f"Overall AUC: {auc}")
        print(f"Overall IAUC: {iauc}")
        bs, ibs = Brier(final_pred, np.array(final_e), np.array(final_t),  e_all.numpy(), t_all.numpy(), LT,np.array(pred_times))
        print(f"Overall Brier Score: {bs}")
        print(f"Overall Integrated Brier Score: {ibs}")
        # for i in range(len(landmark_times)):
        #     auc, _ = AUC(final_pred[i], final_e[i], final_t[i], np.array([i+2]))
        #     print("Overall AUC for LT ", landmark_times[i], " is ", auc)
        # Calculate average metrics across folds
        mse = np.nanmean(mse_list)
        # auc = np.nanmean(auc_list, axis=0)
        # iauc = np.nanmean(iauc_list)
        # bs = np.nanmean(bs_list, axis=0)
        # ibs = np.nanmean(ibs_list)
        # print(mse, auc, iauc, bs, ibs)

    else:
        train_id, train_data, test_id, test_data, data_all = data_preprocessing(source=args.source, seed=args.seed)
        train(id=train_id, train_data=train_data, args=args)
        
        # Perform evaluation without cross-validation
        mse = long_eval(test_data=test_data, args=args)
        auc, iauc, bs, ibs = surv_eval_pbc(test_id=test_id, test_data=test_data, train_data=train_data, data_all=data_all, args=args)
    
    peak = torch.cuda.max_memory_allocated()
    print(f"Peak memory used: {peak / 1024**2:.2f} MB")

    end = time.time()
    print("total time:", (end-start)/60)
    
    metrics = {
        "mse":       mse,
        "auc":       auc,
        "iauc":      iauc,
        "bs":        bs,
        "ibs":       ibs,
        "weight":    args.weight,
        "seed":      args.seed,           
        "model_name": args.model
    }

    save_metrics_to_csv(metrics, args.d_long, csv_path=f"../Results/pbc_cv_{args.start}.csv")
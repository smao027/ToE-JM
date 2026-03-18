import os
import sys
import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import MinMaxScaler
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
sys.path.append(parent_dir)

from Functions.util import get_tensors_JM, get_mask
from Models.Gate import Transformer2, Transformer1, Transformer3
from Functions.metrics import (AUC, Brier, MSE, brier_fast)


def get_integrated(x, times):
    return np.trapz(x,times) / (max(times)-min(times))


    
def long_eval(test_data, args, fold=None):
    long_mse = np.zeros(args.d_long)  # 3 longitudinal outcomes
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    test_long, test_base, test_mask, e_test, t_test, t_time = get_tensors_JM(test_data.copy(), d_long=args.d_long, d_base=args.d_base)
    base_0 = test_base[:, 0, :].unsqueeze(1)
    long_pred = torch.zeros(test_long.shape[0], 0, test_long.shape[2]).to('cuda')
    if args.model == "ToE":
        model = Transformer3(d_long=args.d_long, d_base=args.d_base, d_model=args.d_model, nhead=args.nhead,
                             num_decoder_layers=args.num_decoder_layers)
    if args.model == "Gate":
        model = Transformer2(d_long=args.d_long, d_base=args.d_base, d_model=args.d_model, nhead=args.nhead,
                             num_decoder_layers=args.num_decoder_layers)
    if args.model == "JM":
        model = Transformer1(d_long=args.d_long, d_base=args.d_base, d_model=args.d_model, nhead=args.nhead,
                             num_decoder_layers=args.num_decoder_layers)

    # Load fold-specific model
    if fold is not None:
        model_path = f'../Saved_models/model_{args.source}_{args.model}_{args.seed}_fold_{fold}.pth'
    else:
        model_path = f'../Saved_models/model_{args.source}_{args.model}_{args.seed}.pth'
    model.load_state_dict(torch.load(model_path,weights_only=True))
    model.to('cuda')
    model = model.eval()

    for j in range(1, test_long.shape[1]):
        dec_long = test_long[:, :j, :]
        dec_base = base_0.expand([-1, dec_long.shape[1], -1])
        if args.model == "ToE":
            long_out,surv_out = model(dec_long.to('cuda'), dec_base.to('cuda'),
                             get_mask(test_mask[:, :j]).to('cuda'), t_time[:, :j].to('cuda'), t_time[:, j].unsqueeze(1).to('cuda'))
            long_out = long_out[:, -1, :].unsqueeze(1)
        if args.model == "Gate":
            long_out, surv_out = model(dec_long.to('cuda'), dec_base.to('cuda'),
                                       get_mask(test_mask[:, :j]).to('cuda'),
                                       t_time[:, :j].to('cuda'), t_time[:, j].unsqueeze(1).to('cuda'))
            long_out = long_out[:, -1, :].unsqueeze(1)
        if args.model == "JM":
            out = model.decoder(dec_long.to('cuda'), dec_base.to('cuda'), get_mask(test_mask[:, :j]).to('cuda'), t_time[:, :j])
            out = model.decoder_pred(out[:, -1, :].unsqueeze(1), out, test_mask[:, :j].unsqueeze(1), t_time[:, j].unsqueeze(1))
            long_out = model.long(out)
        long_pred = torch.cat((long_pred, long_out), dim=1)


    long_pred = long_pred.detach().cpu().numpy()   
    long_obs = test_long[:, 1:, :].cpu().numpy() 
    long_mask = test_mask[:, 1:].unsqueeze(2).repeat((1, 1, long_pred.shape[-1])).cpu().numpy()

    long_obs = np.ma.array(long_obs, mask=1 - long_mask)
    long_obs = long_obs.filled(fill_value=np.nan)

    long_mse = MSE(long_pred, long_obs)

    print("Longitudinal evaluation done")
    return long_mse
    

from lifelines import KaplanMeierFitter
def surv_eval(test_id, test_data, train_data, data_all, args, fold = None):
    
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    minmax_scaler = MinMaxScaler(feature_range=(-1,1))
    y_cols = [f"Y{i+1}" for i in range(args.d_long)]
    train_data.loc[:,y_cols] = minmax_scaler.fit_transform(train_data.loc[:,y_cols])
    test_data.loc[:,y_cols] = minmax_scaler.transform(test_data.loc[:,y_cols])
    pred_window_length = 6
    LT = np.quantile(train_data['time'], [0.1] )[0]
    pred_times = np.quantile(train_data['time'].unique(), np.linspace(0.1,0.9,pred_window_length+1))[1:]
    # q_LT   = float(0.3)    # 起始分位数，如 0.30
    # n_pred = int(6)          # 需要多少个预测时间点
    
    # # -------- 生成分位数向量 pred_q --------
    # INC = 0.05                       # 固定间隔
    # pred_q = q_LT + INC * np.arange(1, n_pred + 1)   # [0.30+0.05, 0.30+0.10, …]
    
    
    # # ---------------- 计算时间 ----------------
    # time_vals = np.unique(train_data['time'].to_numpy())
    # LT         = np.quantile(time_vals, q_LT)        # 基线 landmark
    # pred_times = np.quantile(time_vals, pred_q)      # 预测时间点数组
    

    #LT = np.quantile(train_data['time'], [LT_percentile] )[0]
    #pred_percentiles = LT_percentile + step_percent * np.arange(1, args.pred_steps+1)
    #pred_times = np.quantile(train_data['time'].unique(), pred_percentiles)
    
    # LT = 3.5
    # step = 0.5
    # u_max = 8.0
    # pred_times = np.arange(np.ceil((LT + 1e-9)/step) * step, u_max + 1e-9, step)
    _, _, _, train_e, train_t, _  = get_tensors_JM(data_all.copy(), d_long = args.d_long, d_base = args.d_base)
    kmf_c = KaplanMeierFitter()
    kmf_c.fit(train_t,~train_e)

    tmp_data = test_data.loc[test_data["time"]>LT,:]
    # Only keep longitudinal observations <= landmark time
    tmp_data = tmp_data.loc[tmp_data["obstime"]<=LT,:]
    surv_id = tmp_data["id"].unique()
    if args.model == "ToE":
        model = Transformer3(d_long=args.d_long, d_base=args.d_base, d_model=args.d_model, nhead=args.nhead,
                             num_decoder_layers=args.num_decoder_layers)
    if args.model == "Gate":
        model = Transformer2(d_long=args.d_long, d_base=args.d_base, d_model=args.d_model, nhead=args.nhead,
                             num_decoder_layers=args.num_decoder_layers)
    if args.model == "JM":
        model = Transformer1(d_long=args.d_long, d_base=args.d_base, d_model=args.d_model, nhead=args.nhead,
                            num_decoder_layers=args.num_decoder_layers)
    model.to(device="cuda")

    if fold is not None:
        model_path = f'../Saved_models/model_{args.source}_{args.model}_{args.seed}_fold_{fold}.pth'
    else:
        model_path = f'../Saved_models/model_{args.source}_{args.model}_{args.seed}.pth'
    model.load_state_dict(torch.load(model_path, weights_only=True))
    model.eval()
    batch_size = 1


    total_pred = []
    total_e = []
    total_t = []
    for batch in range(0, len(surv_id), batch_size):
        
        indices = surv_id[batch:batch+batch_size]
        batch_data = tmp_data[tmp_data["id"].isin(indices)]
        tmp_long, tmp_base, tmp_mask, e_tmp, t_tmp, obs_time = get_tensors_JM(batch_data.copy(), d_long = args.d_long, d_base = args.d_base)
        tmp_long = tmp_long.to('cuda'); tmp_base = tmp_base.to('cuda'); tmp_mask = tmp_mask.to('cuda'); obs_time = obs_time.to('cuda')
        base_0 = tmp_base[:,0,:].unsqueeze(1)       
        long_0 = tmp_long
        mask_T = torch.ones((long_0.shape[0],1), dtype=torch.bool).to('cuda')
        dec_long = long_0
        dec_base = base_0
        surv_pred = torch.zeros(long_0.shape[0],0,1).to('cuda')
        start_time = LT
        
        for pt in pred_times:
            dec_base = base_0.expand([-1,dec_long.shape[1],-1])
            with torch.no_grad():
                if args.model == "ToE":
                    out = model.decoder(dec_long, dec_base,
                                     get_mask(tmp_mask), obs_time)
                    long_out,surv_out = model.moh_layer(out[:, -1, :].unsqueeze(1), out, out, tmp_mask.unsqueeze(1), torch.tensor(pt).to('cuda'))
                if args.model == "Gate":
                    out = model.decoder(dec_long, dec_base, get_mask(tmp_mask), obs_time)
                    long_out,surv_out = model.mmoe_layer(out[:,-1,:].unsqueeze(1), out, tmp_mask.unsqueeze(1), torch.tensor(pt).to('cuda'))
                if args.model == "JM":
                    out = model.decoder(dec_long, dec_base, get_mask(tmp_mask), obs_time)
                    out = model.decoder_pred(out[:,-1,:].unsqueeze(1), out, tmp_mask.unsqueeze(1), torch.tensor(pt))
                    surv_out = torch.sigmoid(model.surv(out)).to('cuda')
                    long_out = model.long(out)
            dec_long = torch.cat((dec_long, long_out), dim=1)
            tmp_mask = torch.cat((tmp_mask, mask_T), dim=1)
            obs_time = torch.cat((obs_time, torch.tensor(pt).expand([obs_time.shape[0],1]).to('cuda')),dim=1)
            surv_pred = torch.cat((surv_pred, surv_out), dim=1)

        
        surv_pred = surv_pred.squeeze(-1).detach().cpu().numpy()
        surv_pred = surv_pred.cumprod(axis=1)
        total_pred.append(surv_pred)

        total_e.append(e_tmp.cpu().numpy().reshape(-1))
        total_t.append(t_tmp.cpu().numpy().reshape(-1))

    total_pred = np.concatenate(total_pred,axis=0)
    total_e = np.concatenate(total_e,axis=0)
    total_t = np.concatenate(total_t,axis=0)
    save_dict = {
        "e": np.array(total_e, dtype=int),
        "t": np.array(total_t, dtype=float),
    }

        # 展开每个时间点的预测列
    for j, pt in enumerate(pred_times):
        col_name = f"pred_t{j+1}_time{pt:.2f}"
        save_dict[col_name] = total_pred[:, j]

    save_df = pd.DataFrame(save_dict)

    csv_path = os.path.join(
        "./Results",
        f"{args.source}_{args.model}_seed{args.seed}_LT{LT}_cv_preds.csv"
    )

    file_exists = os.path.exists(csv_path)
    # 追加写入：第一次写 header，之后不写 header
    save_df.to_csv(csv_path,
                   mode="a",
                   header=not file_exists,
                   index=False)

    print(f"✅ Appended {len(save_df)} rows to {csv_path}")

    auc, iauc = AUC(total_pred, np.array(total_e), np.array(total_t), np.array(pred_times))
    print("auc", auc, "iauc", iauc)
    bs= brier_fast(total_pred, total_e.reshape(len(surv_id)), total_t.reshape(len(surv_id)),
                    kmf_c, LT, pred_times)
    ibs = get_integrated(bs,pred_times)

    return auc, iauc, bs, ibs

# def long_eval(test_data, args, fold = None):
#     long_mse = np.zeros(args.d_long)  # 3 longitudinal outcomes
#     torch.manual_seed(args.seed)
#     np.random.seed(args.seed)
#     minmax_scaler = MinMaxScaler(feature_range=(-1,1))
#     y_cols = [f"Y{i+1}" for i in range(args.d_long)]

#     test_data.loc[:,y_cols] = minmax_scaler.fit_transform(test_data.loc[:,y_cols])
#     test_long, test_base, test_mask, e_test, t_test, t_time = get_tensors_JM(test_data.copy(),d_long = args.d_long, d_base = args.d_base)    
#     base_0 = test_base[:,0,:].unsqueeze(1)
#     long_pred = torch.zeros(test_long.shape[0],0,test_long.shape[2]).to('cuda')
#     if args.model == "ToE":
#         model = Transformer3(d_long=args.d_long, d_base=args.d_base, d_model=args.d_model, nhead=args.nhead,
#                              num_decoder_layers=args.num_decoder_layers)
#     if args.model == "Gate":
#         model = Transformer2(d_long=args.d_long, d_base=args.d_base, d_model=args.d_model, nhead=args.nhead,
#                              num_decoder_layers=args.num_decoder_layers)
#     if args.model == "JM":
#         model = Transformer1(d_long=args.d_long, d_base=args.d_base, d_model=args.d_model, nhead=args.nhead,
#                             num_decoder_layers=args.num_decoder_layers)

#     if fold is not None:
#         model_path = f'../Saved_models/model_{args.source}_{args.model}_{args.seed}_{args.censor_rate}_fold_{fold}.pth'
#     else:
#         model_path = f'../Saved_models/model_{args.source}_{args.model}_{args.seed}_{args.censor_rate}.pth'
#     model.to('cuda')
#     model = model.eval()
    
#     for j in range(1,test_long.shape[1]):
#         dec_long = test_long[:,:j,:]
#         dec_base = base_0.expand([-1,dec_long.shape[1],-1])
#         if args.model == "ToE":
#             long_out,surv_out = model(dec_long.to('cuda'), dec_base.to('cuda'), 
#                                 get_mask(test_mask[:,:j]).to('cuda'),
#                                 t_time[:,:j].to('cuda'),t_time[:,j].unsqueeze(1).to('cuda'))
#             long_out = long_out[:,-1,:].unsqueeze(1)
#         if args.model == "Gate":
#             long_out,surv_out = model(dec_long.to('cuda'), dec_base.to('cuda'), 
#                                 get_mask(test_mask[:,:j]).to('cuda'),
#                                 t_time[:,:j].to('cuda'),t_time[:,j].unsqueeze(1).to('cuda'))
#             long_out = long_out[:,-1,:].unsqueeze(1)
#         if args.model == "JM":
#             out = model.decoder(dec_long.to('cuda'), dec_base.to('cuda'), get_mask(test_mask[:,:j]).to('cuda'), t_time[:,:j])
#             out = model.decoder_pred(out[:,-1,:].unsqueeze(1), out, test_mask[:,:j].unsqueeze(1), t_time[:,j].unsqueeze(1))
#             long_out = model.long(out)
#         long_pred = torch.cat((long_pred, long_out), dim=1)
#     original_shape = long_pred.shape
#     long_pred = minmax_scaler.inverse_transform(long_pred.detach().cpu().numpy().reshape(-1,original_shape[-1]))
#     long_obs = minmax_scaler.inverse_transform(test_long[:,1:,:].cpu().numpy().reshape(-1,original_shape[-1]))
#     long_pred = long_pred.reshape(original_shape)
#     long_obs = long_obs.reshape(original_shape)
#     long_mask = test_mask[:,1:].unsqueeze(2).repeat((1,1,long_pred.shape[-1])).cpu().numpy()
    
#     long_obs = np.ma.array(long_obs, mask=1-long_mask)
#     long_obs = long_obs.filled(fill_value=np.nan)
    
#     long_mse = MSE(long_pred, long_obs)

#     print("Longitudinal evaluation done")
#     return long_mse
    

# from lifelines import KaplanMeierFitter
# def surv_eval(test_id, test_data, train_data, data_all, args, fold = None):
    
#     torch.manual_seed(args.seed)
#     np.random.seed(args.seed)
#     minmax_scaler = MinMaxScaler(feature_range=(-1,1))
#     y_cols = [f"Y{i+1}" for i in range(args.d_long)]
#     train_data.loc[:,y_cols] = minmax_scaler.fit_transform(train_data.loc[:,y_cols])
#     test_data.loc[:,y_cols] = minmax_scaler.transform(test_data.loc[:,y_cols])

#     q_LT   = float(args.lasttime)    # 起始分位数，如 0.30
#     n_pred = int(args.step)          # 需要多少个预测时间点
    
#     # -------- 生成分位数向量 pred_q --------
#     INC = 0.05                       # 固定间隔
#     pred_q = q_LT + INC * np.arange(1, n_pred + 1)   # [0.30+0.05, 0.30+0.10, …]
    
    
#     # ---------------- 计算时间 ----------------
#     time_vals = np.unique(train_data['time'].to_numpy())
#     LT         = np.quantile(time_vals, q_LT)        # 基线 landmark
#     pred_times = np.quantile(time_vals, pred_q)      # 预测时间点数组
    
        
#     _, _, _, train_e, train_t, _  = get_tensors_JM(train_data.copy(), d_long = args.d_long, d_base = args.d_base)
#     kmf_c = KaplanMeierFitter()
#     kmf_c.fit(train_t,~train_e)

#     tmp_data = test_data.loc[test_data["time"]>LT,:]
#     # Only keep longitudinal observations <= landmark time
#     tmp_data = tmp_data.loc[tmp_data["obstime"]<=LT,:]
#     surv_id = tmp_data["id"].unique()
#     if args.model == "ToE":
#         model = Transformer3(d_long=args.d_long, d_base=args.d_base, d_model=args.d_model, nhead=args.nhead,
#                              num_decoder_layers=args.num_decoder_layers)
#     if args.model == "Gate":
#         model = Transformer2(d_long=args.d_long, d_base=args.d_base, d_model=args.d_model, nhead=args.nhead,
#                              num_decoder_layers=args.num_decoder_layers)
#     if args.model == "JM":
#         model = Transformer1(d_long=args.d_long, d_base=args.d_base, d_model=args.d_model, nhead=args.nhead,
#                             num_decoder_layers=args.num_decoder_layers)
#     model.to(device="cuda")
#     if fold is not None:
#         model_path = f'../Saved_models/model_{args.source}_{args.model}_{args.seed}_{args.censor_rate}_fold_{fold}.pth'
#     else:
#         model_path = f'../Saved_models/model_{args.source}_{args.model}_{args.seed}_{args.censor_rate}.pth'
#     model.eval()
#     batch_size = 1

#     total_pred = []
#     total_e = []
#     total_t = []
#     for batch in range(0, len(surv_id), batch_size):
        
#         indices = surv_id[batch:batch+batch_size]
#         batch_data = tmp_data[tmp_data["id"].isin(indices)]
#         tmp_long, tmp_base, tmp_mask, e_tmp, t_tmp, obs_time = get_tensors_JM(batch_data.copy(), d_long = args.d_long, d_base = args.d_base)
#         tmp_long = tmp_long.to('cuda'); tmp_base = tmp_base.to('cuda'); tmp_mask = tmp_mask.to('cuda'); obs_time = obs_time.to('cuda')
#         base_0 = tmp_base[:,0,:].unsqueeze(1)       
#         long_0 = tmp_long
#         mask_T = torch.ones((long_0.shape[0],1), dtype=torch.bool).to('cuda')
#         dec_long = long_0
#         dec_base = base_0
#         surv_pred = torch.zeros(long_0.shape[0],0,1).to('cuda')
#         start_time = LT
        
#         for pt in pred_times:
#             dec_base = base_0.expand([-1,dec_long.shape[1],-1])
#             with torch.no_grad():
#                 if args.model == "ToE":
#                     out = model.decoder(dec_long, dec_base, get_mask(tmp_mask), obs_time)
#                     long_out,surv_out = model.moh_layer(out[:,-1,:].unsqueeze(1), out, out, tmp_mask.unsqueeze(1), torch.tensor(pt).to('cuda'))
#                 if args.model == "Gate":
#                     out = model.decoder(dec_long, dec_base, get_mask(tmp_mask), obs_time)
#                     long_out,surv_out = model.mmoe_layer(out[:,-1,:].unsqueeze(1), out, tmp_mask.unsqueeze(1), torch.tensor(pt).to('cuda'))
#                 if args.model == "JM":
#                     out = model.decoder(dec_long, dec_base, get_mask(tmp_mask), obs_time)
#                     out = model.decoder_pred(out[:,-1,:].unsqueeze(1), out, tmp_mask.unsqueeze(1), torch.tensor(pt))
#                     surv_out = torch.sigmoid(model.surv(out)).to('cuda')
#                     long_out = model.long(out)
#             dec_long = torch.cat((dec_long, long_out), dim=1)
#             tmp_mask = torch.cat((tmp_mask, mask_T), dim=1)
#             obs_time = torch.cat((obs_time, torch.tensor(pt).expand([obs_time.shape[0],1]).to('cuda')),dim=1)
#             surv_pred = torch.cat((surv_pred, surv_out), dim=1)
            
        
#         surv_pred = surv_pred.squeeze(-1).detach().cpu().numpy()
#         surv_pred = surv_pred.cumprod(axis=1)
#         total_pred.append(surv_pred)
        
#         total_e.append(e_tmp.cpu().numpy().reshape(-1))
#         total_t.append(t_tmp.cpu().numpy().reshape(-1))

#     total_pred = np.concatenate(total_pred,axis=0)
#     total_e = np.concatenate(total_e,axis=0)
#     total_t = np.concatenate(total_t,axis=0)
#     # ---------- save all values into one sheet (and csv) ----------
#     # name total_pred columns by the actual pred_times values
#     pt = np.asarray(pred_times, dtype=float)
#     pt_cols = [f"{t:.4f}" for t in pt]          # e.g., '12.5000' as column name

#     df_out = pd.DataFrame(total_pred, columns=pt_cols)
#     df_out["event"] = total_e.reshape(-1)
#     df_out["time"]  = total_t.reshape(-1)

#     # single CSV
#     csv_path = f"{args.source}_pred_event_time_step{total_pred.shape[1]}.csv"
#     df_out.to_csv(csv_path, index=False)

#     # optional: single Excel sheet if openpyxl is installed
#     try:
#         xlsx_path = f"{args.source}_pred_event_time_step{total_pred.shape[1]}.xlsx"
#         df_out.to_excel(xlsx_path, index=False, sheet_name="predictions")
#     except Exception:
#         pass

#     print(f"[saved] {csv_path} with pred columns named by pred_times: {pt_cols}")

#     auc, iauc = AUC(total_pred, np.array(total_e), np.array(total_t), np.array(pred_times))
#     bs= brier_fast(total_pred, total_e.reshape(len(surv_id)), total_t.reshape(len(surv_id)),
#                     kmf_c, LT, pred_times)
#     ibs = get_integrated(bs,pred_times)

#     return auc, iauc, bs, ibs
def surv_eval_pbc_t(test_id, test_data, train_data, data_all, args, fold=None):
    torch.manual_seed(args.seed)
    
    np.random.seed(args.seed)
    minmax_scaler = MinMaxScaler(feature_range=(-1,1))
    y_cols = [f"Y{i+1}" for i in range(args.d_long)]
    train_data.loc[:,y_cols] = minmax_scaler.fit_transform(train_data.loc[:,y_cols])
    test_data.loc[:,y_cols] = minmax_scaler.transform(test_data.loc[:,y_cols])
    
    LT = args.start
    step = 0.5
    u_max = 8.0
    pred_times = np.arange(np.ceil((LT + 1e-9)/step) * step, u_max + 1e-9, step)
    
    _, _, _, train_e, train_t, _ = get_tensors_JM(data_all.copy(), d_long=args.d_long, d_base=args.d_base)

    kmf_c = KaplanMeierFitter()
    kmf_c.fit(train_t, ~train_e)
    if args.model == "ToE":
        model = Transformer3(d_long=args.d_long, d_base=args.d_base, d_model=args.d_model, nhead=args.nhead,
                             num_decoder_layers=args.num_decoder_layers)
    if args.model == "Gate":
        model = Transformer2(d_long=args.d_long, d_base=args.d_base, d_model=args.d_model, nhead=args.nhead,
                             num_decoder_layers=args.num_decoder_layers)
    if args.model == "JM":
        model = Transformer1(d_long=args.d_long, d_base=args.d_base, d_model=args.d_model, nhead=args.nhead,
                             num_decoder_layers=args.num_decoder_layers)
    model.to(device="cuda")
    
    # Load fold-specific model
    if fold is not None:
        model_path = f'../Saved_models/model_{args.source}_{args.model}_{args.seed}_fold_{fold}.pth'
    else:
        model_path = f'../Saved_models/model_{args.source}_{args.model}_{args.seed}.pth'
    model.load_state_dict(torch.load(model_path,weights_only=True))
    model.eval()
    
    batch_size = 1
    total_pred = []            
    total_e = []
    total_t = []
    tmp_data = test_data.loc[test_data["time"] > LT, :]
    tmp_data = tmp_data.loc[tmp_data["obstime"] <= LT, :]
    surv_id = tmp_data["id"].unique()
    for batch in range(0, len(surv_id), batch_size):
        indices = surv_id[batch:batch+batch_size]
        batch_data = tmp_data[tmp_data["id"].isin(indices)]
        tmp_long, tmp_base, tmp_mask, e_tmp, t_tmp, obs_time = get_tensors_JM(batch_data.copy(), d_long=args.d_long, d_base=args.d_base)
        tmp_long = tmp_long.to('cuda'); tmp_base = tmp_base.to('cuda'); tmp_mask = tmp_mask.to('cuda'); obs_time = obs_time.to('cuda')
        base_0 = tmp_base[:,0,:].unsqueeze(1)
        long_0 = tmp_long
        mask_T = torch.ones((long_0.shape[0],1), dtype=torch.bool).to('cuda')
        dec_long = long_0
        dec_base = base_0
        surv_pred = torch.zeros(long_0.shape[0],0,1).to('cuda')
        
        for pt in pred_times:
            dec_base = base_0.expand([-1,dec_long.shape[1],-1])
            with torch.no_grad():
                if args.model == "ToE":
                    out = model.decoder(dec_long, dec_base,
                                     get_mask(tmp_mask), obs_time)
                    long_out, surv_out = model.moh_layer(out[:, -1, :].unsqueeze(1), out, out, tmp_mask.unsqueeze(1), torch.tensor(pt).to('cuda'))
                if args.model == "Gate":
                    out = model.decoder(dec_long, dec_base, get_mask(tmp_mask), obs_time)
                    long_out, surv_out = model.mmoe_layer(out[:,-1,:].unsqueeze(1), out, tmp_mask.unsqueeze(1), torch.tensor(pt).to('cuda'))
                if args.model == "JM":
                    out = model.decoder(dec_long, dec_base, get_mask(tmp_mask), obs_time)
                    out = model.decoder_pred(out[:,-1,:].unsqueeze(1), out, tmp_mask.unsqueeze(1), torch.tensor(pt))
                    surv_out = torch.sigmoid(model.surv(out)).to('cuda')
                    long_out = model.long(out)
            dec_long = torch.cat((dec_long, long_out), dim=1)
            tmp_mask = torch.cat((tmp_mask, mask_T), dim=1)
            obs_time = torch.cat((obs_time, torch.tensor(pt).expand([obs_time.shape[0],1]).to('cuda')), dim=1)
            surv_pred = torch.cat((surv_pred, surv_out), dim=1)
        
        surv_pred = surv_pred.squeeze(-1).detach().cpu().numpy()
        surv_pred = surv_pred.cumprod(axis=1)
        total_pred.append(surv_pred)
        total_e.append(e_tmp.cpu().numpy().reshape(-1))
        total_t.append(t_tmp.cpu().numpy().reshape(-1))

    total_pred = np.concatenate(total_pred, axis=0)
    total_e = np.concatenate(total_e, axis=0)
    total_t = np.concatenate(total_t, axis=0)

    return total_pred, total_e, total_t

def surv_eval_pbc(test_id, test_data, train_data, data_all, args):
    
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)





    
    #LT = [2.5,3, 3.5]
    LT = 2.5
    step = 0.5
    u_max = 8.0

    # 从 L 开始，每 0.5 年到 8 年
    
    # LT_percentile = 0.3
    #step_percent = 0.1
    #LT = np.quantile(train_data['time'], [LT_percentile] )[0]
    #pred_percentiles = LT_percentile + step_percent * np.arange(1, args.pred_steps+1)
    #pred_times = np.quantile(train_data['time'].unique(), pred_percentiles)
    
        
    _, _, _, train_e, train_t, _  = get_tensors_JM(train_data.copy(), d_long = args.d_long, d_base = args.d_base)
    kmf_c = KaplanMeierFitter()
    kmf_c.fit(train_t,~train_e)



    if args.model == "Gate":
        model = Transformer2(d_long=args.d_long, d_base=args.d_base, d_model=args.d_model, nhead=args.nhead,
                             num_decoder_layers=args.num_decoder_layers)
    if args.model == "JM":
        model = Transformer1(d_long=args.d_long, d_base=args.d_base, d_model=args.d_model, nhead=args.nhead,
                            num_decoder_layers=args.num_decoder_layers)
    model.to(device="cuda")
    
    model.load_state_dict(torch.load(f'../Saved_models/model_{args.model}_{args.seed}.pth'))
    model.eval()
    batch_size = 1

    total_pred = []
    total_e = []
    total_t = []
    pred_times = np.arange(np.ceil((LT + 1e-9)/step) * step, u_max + 1e-9, step)
    tmp_data = test_data.loc[test_data["time"]>LT,:]
    # Only keep longitudinal observations <= landmark time
    tmp_data = tmp_data.loc[tmp_data["obstime"]<=LT,:]
    surv_id = tmp_data["id"].unique()
    for batch in range(0, len(surv_id), batch_size):
        
        indices = surv_id[batch:batch+batch_size]
        batch_data = tmp_data[tmp_data["id"].isin(indices)]
        tmp_long, tmp_base, tmp_mask, e_tmp, t_tmp, obs_time = get_tensors_JM(batch_data.copy(), d_long = args.d_long, d_base = args.d_base)
        tmp_long = tmp_long.to('cuda'); tmp_base = tmp_base.to('cuda'); tmp_mask = tmp_mask.to('cuda'); obs_time = obs_time.to('cuda')
        base_0 = tmp_base[:,0,:].unsqueeze(1)       
        long_0 = tmp_long
        mask_T = torch.ones((long_0.shape[0],1), dtype=torch.bool).to('cuda')
        dec_long = long_0
        dec_base = base_0
        surv_pred = torch.zeros(long_0.shape[0],0,1).to('cuda')
        start_time = LT
        
        for pt in pred_times:
            dec_base = base_0.expand([-1,dec_long.shape[1],-1])
            with torch.no_grad():
                if args.model == "Gate":
                    out = model.decoder(dec_long, dec_base, get_mask(tmp_mask), obs_time)
                    long_out,surv_out = model.mmoe_layer(out[:,-1,:].unsqueeze(1), out, tmp_mask.unsqueeze(1), torch.tensor(pt).to('cuda'))
                if args.model == "JM":
                    out = model.decoder(dec_long, dec_base, get_mask(tmp_mask), obs_time)
                    out = model.decoder_pred(out[:,-1,:].unsqueeze(1), out, tmp_mask.unsqueeze(1), torch.tensor(pt))
                    surv_out = torch.sigmoid(model.surv(out)).to('cuda')
                    long_out = model.long(out)
            dec_long = torch.cat((dec_long, long_out), dim=1)
            tmp_mask = torch.cat((tmp_mask, mask_T), dim=1)
            obs_time = torch.cat((obs_time, torch.tensor(pt).expand([obs_time.shape[0],1]).to('cuda')),dim=1)
            surv_pred = torch.cat((surv_pred, surv_out), dim=1)
            
        
        surv_pred = surv_pred.squeeze(-1).detach().cpu().numpy()
        surv_pred = surv_pred.cumprod(axis=1)
        total_pred.append(surv_pred)
        
        total_e.append(e_tmp.cpu().numpy().reshape(-1))
        total_t.append(t_tmp.cpu().numpy().reshape(-1))

    total_pred = np.concatenate(total_pred,axis=0)
    total_e = np.concatenate(total_e,axis=0)
    total_t = np.concatenate(total_t,axis=0)
    auc, iauc = AUC(total_pred, np.array(total_e), np.array(total_t), np.array(pred_times))
    print(auc)
    print(iauc)
    bs= brier_fast(total_pred, total_e.reshape(len(surv_id)), total_t.reshape(len(surv_id)),
                    kmf_c, LT, pred_times)
    ibs = get_integrated(bs,pred_times)
    print(bs)
    print(ibs)
    return auc, iauc, bs, ibs



def surv_eval_adni(test_id, test_data, train_data, data_all, args, fold = None):
    
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    landmark_times = [4]
        
    _, _, _, train_e, train_t, _  = get_tensors_JM(train_data.copy(), d_long = args.d_long, d_base = args.d_base)
    kmf_c = KaplanMeierFitter()
    kmf_c.fit(train_t,~train_e)
    if args.model == "ToE":
        model = Transformer3(d_long=args.d_long, d_base=args.d_base, d_model=args.d_model, nhead=args.nhead,
                             num_decoder_layers=args.num_decoder_layers)

    if args.model == "Gate":
        model = Transformer2(d_long=args.d_long, d_base=args.d_base, d_model=args.d_model, nhead=args.nhead,
                             num_decoder_layers=args.num_decoder_layers)
    if args.model == "JM":
        model = Transformer1(d_long=args.d_long, d_base=args.d_base, d_model=args.d_model, nhead=args.nhead,
                            num_decoder_layers=args.num_decoder_layers)
    model.to(device="cuda")
    if fold is not None:
        model_path =  f'../Saved_models/model_{args.source}_{args.model}_{args.seed}_fold_{fold}.pth'
    else:
        model_path = f'../Saved_models/model_{args.source}_{args.model}_{args.seed}.pth'
        
    model.load_state_dict(torch.load(model_path, weights_only = True))
    model.eval()
    
    batch_size = 1

    pred_out = []
    e_out = []
    t_out = []
    auc_list, bs_list = [] , []   # 可选：收集每个 landmark 的指标

    for LT_index, LT in enumerate(landmark_times):
        
        pred_times = np.array([LT + 1, LT + 2, LT + 3, LT + 4, LT + 5], dtype=float)
        tmp_data = test_data.loc[test_data["time"] > LT, :]
        tmp_data = tmp_data.loc[tmp_data["obstime"] <= LT, :]
        surv_id = tmp_data["id"].unique()
        # <<< 每个 landmark 内部重新收集 >>>
        total_pred, total_e, total_t = [], [], []
    
        for batch in range(0, len(surv_id), batch_size):
            indices = surv_id[batch:batch + batch_size]
            batch_data = tmp_data[tmp_data["id"].isin(indices)]
    
            tmp_long, tmp_base, tmp_mask, e_tmp, t_tmp, obs_time = get_tensors_JM(
                batch_data.copy(), d_long=args.d_long, d_base=args.d_base
            )

            device = 'cuda'
            tmp_long = tmp_long.to(device)
            tmp_base = tmp_base.to(device)
            tmp_mask = tmp_mask.to(device)
            obs_time = obs_time.to(device)
    
            base_0 = tmp_base[:, 0, :].unsqueeze(1)
            dec_long = tmp_long
            dec_base = base_0
            surv_pred = torch.zeros(dec_long.shape[0], 0, 1, device=device)
            mask_T = torch.ones((dec_long.shape[0], 1), dtype=torch.bool, device=device)
            
            for pt in pred_times:
                dec_base = base_0.expand([-1, dec_long.shape[1], -1])
                with torch.no_grad():
                    if args.model == "ToE":
                        out = model.decoder(dec_long, dec_base, get_mask(tmp_mask), obs_time)
                        long_out,surv_out = model.moh_layer(out[:,-1,:].unsqueeze(1), out, out, tmp_mask.unsqueeze(1), torch.tensor(pt).to('cuda'))

                    
                    if args.model == "Gate":
                        out = model.decoder(dec_long, dec_base, get_mask(tmp_mask), obs_time)
                        long_out, surv_out = model.mmoe_layer(
                            out[:, -1, :].unsqueeze(1), out, tmp_mask.unsqueeze(1), torch.tensor(pt, device=device)
                        )
                    if args.model == "JM":
                        out = model.decoder(dec_long, dec_base, get_mask(tmp_mask), obs_time)
                        out = model.decoder_pred(out[:, -1, :].unsqueeze(1), out, tmp_mask.unsqueeze(1), torch.tensor(pt, device=device))
                        surv_out = torch.sigmoid(model.surv(out)).to(device)
                        long_out = model.long(out)
    
                dec_long = torch.cat((dec_long, long_out), dim=1)
                tmp_mask = torch.cat((tmp_mask, mask_T), dim=1)
                obs_time = torch.cat((obs_time, torch.tensor(pt, device=device).expand([obs_time.shape[0], 1])), dim=1)
                surv_pred = torch.cat((surv_pred, surv_out), dim=1)
    
            # 本 batch 的累计生存：沿时间轴累乘
            surv_pred = surv_pred.squeeze(-1).detach().cpu().numpy()   # [B_batch, n_pred]
            surv_pred = surv_pred.cumprod(axis=1)
    
            total_pred.append(surv_pred)
            total_e.append(e_tmp.cpu().numpy().reshape(-1))
            total_t.append(t_tmp.cpu().numpy().reshape(-1))
            
        total_pred = np.concatenate(total_pred, axis=0)
        total_e    = np.concatenate(total_e, axis=0)
        total_t    = np.concatenate(total_t, axis=0)
        pred_out.append(total_pred)
        e_out.append(total_e)
        t_out.append(total_t)

    return pred_out, e_out, t_out


    
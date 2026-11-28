##Import Package 
import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import argparse
import pickle
import sys
import os
import time
import copy
sys.path.append('..')
from Functions.util import (get_tensors_JM, get_mask, init_weights, get_std_opt, get_input, count_params, pad_stack)
from Functions.loss import (long_loss, surv_loss)
from Functions.metrics import (MSE, AUC, Brier)
from Models.Gate import (Transformer1, Transformer3)
from Simulations.data_simulation_JM import simulate_JM_base
from Simulations.data_simulation_toe import simulate_toe_base
from sklearn.preprocessing import MinMaxScaler
torch.manual_seed(0)


    
def data_preprocessing(source, seed, args):
    if source == 'JM':

        data, true_df = simulate_JM_base(I=1000, obstime = [0,1,2,3,4,5,6,7,8,9,10], miss_rate=0, opt="none", seed=seed)

        data = data[data["obstime"] <= data["time"]].reset_index(drop=True)

        I = data['id'].nunique()


        id_event = data.groupby("id")["event"].max()
        ids_event1 = id_event[id_event == 1].index.values
        ids_event0 = id_event[id_event == 0].index.values
        np.random.seed(seed)
        np.random.shuffle(ids_event1)
        np.random.shuffle(ids_event0)
        def split_ids(arr, ratios=(0.7, 0.15, 0.15)):
            n = len(arr)
            n_train = int(ratios[0] * n)
            n_vali = int(ratios[1] * n)
            return arr[:n_train], arr[n_train:n_train+n_vali], arr[n_train+n_vali:]
    
        train_e, vali_e, test_e = split_ids(ids_event1)
        train_c, vali_c, test_c = split_ids(ids_event0)
    
        train_id = np.concatenate([train_e, train_c])
        vali_id  = np.concatenate([vali_e, vali_c])
        test_id  = np.concatenate([test_e, test_c])
    
        np.random.shuffle(train_id)
        np.random.shuffle(vali_id)
        np.random.shuffle(test_id)

        train_data = data[data["id"].isin(train_id)]
        vali_data = data[data["id"].isin(vali_id)]
        test_data = data[data["id"].isin(test_id)]
    
        minmax_scaler = MinMaxScaler(feature_range=(-1,1))
        train_data.loc[:,["Y1","Y2","Y3"]] = minmax_scaler.fit_transform(train_data.loc[:,["Y1","Y2","Y3"]])
        vali_data.loc[:,["Y1","Y2","Y3"]] = minmax_scaler.transform(vali_data.loc[:,["Y1","Y2","Y3"]])
        test_data.loc[:,["Y1","Y2","Y3"]] = minmax_scaler.transform(test_data.loc[:,["Y1","Y2","Y3"]])
        true_df.loc[:, ["true_Y1", "true_Y2", "true_Y3"]] = minmax_scaler.transform(true_df[["true_Y1", "true_Y2", "true_Y3"]].values)
    if source == "ToE":
        data, true_df = simulate_toe_base(I=args.I, miss_rate=0, opt=args.opt, seed=seed,censor_rate = args.censor, visit_type = args.visit_type)

        data = data[data["obstime"] <= data["time"]].reset_index(drop=True)
        valid_ids = data['id'].value_counts()
        valid_ids = valid_ids[valid_ids > 1].index  # Only keep IDs with more than one record
        data = data[data['id'].isin(valid_ids)].reset_index(drop=True)

        I = data['id'].nunique()

        ids = np.array(sorted(data["id"].unique()))

        id_event = data.groupby("id")["event"].max()
        ids_event1 = np.array(id_event[id_event == 1].index.to_numpy(), copy=True)
        ids_event0 = np.array(id_event[id_event == 0].index.to_numpy(), copy=True)
    
        np.random.seed(seed)
        np.random.shuffle(ids_event1)
        np.random.shuffle(ids_event0)
    
        def split_ids(arr, ratios=(0.7, 0.15, 0.15)):
            n = len(arr)
            n_train = int(ratios[0] * n)
            n_vali = int(ratios[1] * n)
            return arr[:n_train], arr[n_train:n_train+n_vali], arr[n_train+n_vali:]
    
        train_e, vali_e, test_e = split_ids(ids_event1)
        train_c, vali_c, test_c = split_ids(ids_event0)
    
        train_id = np.concatenate([train_e, train_c])
        vali_id  = np.concatenate([vali_e, vali_c])
        test_id  = np.concatenate([test_e, test_c])
    
        np.random.shuffle(train_id)
        np.random.shuffle(vali_id)
        np.random.shuffle(test_id)

        train_data = data[data["id"].isin(train_id)]
        vali_data = data[data["id"].isin(vali_id)]
        test_data = data[data["id"].isin(test_id)]
        minmax_scaler = MinMaxScaler(feature_range=(-1,1))
        train_data.loc[:,["Y1","Y2","Y3"]] = minmax_scaler.fit_transform(train_data.loc[:,["Y1","Y2","Y3"]])
        vali_data.loc[:,["Y1","Y2","Y3"]] = minmax_scaler.transform(vali_data.loc[:,["Y1","Y2","Y3"]])
        test_data.loc[:,["Y1","Y2","Y3"]] = minmax_scaler.transform(test_data.loc[:,["Y1","Y2","Y3"]])
        true_df.loc[:, ["true_Y1", "true_Y2", "true_Y3"]] = minmax_scaler.transform(true_df[["true_Y1", "true_Y2", "true_Y3"]].values)
    return train_id, train_data, test_id, test_data, vali_id, vali_data, data, true_df


def main(args):
    train_id, train_data, test_id, test_data,  vali_id, vali_data, data_all, true_df = data_preprocessing(source = args.source,seed = args.seed,args=args)
    print(train_data.head())
    print("start")
    train_long, train_base, train_mask, e_train, t_train, train_obs_time = get_tensors_JM(train_data.copy(),d_long = args.d_long, d_base = args.d_base)
    
    if args.model == "JM":
        model = Transformer1(d_long=args.d_long, d_base=args.d_base, d_model=args.d_model, nhead=args.nhead,
                             num_decoder_layers=args.num_decoder_layers)
    elif args.model == "ToE":
        model = Transformer3(d_long=args.d_long, d_base=args.d_base, d_model=args.d_model, nhead=args.nhead,
                             num_decoder_layers=args.num_decoder_layers,dropout = args.dropout)

    
    total_params = count_params(model, trainable_only=True)
    torch.cuda.reset_peak_memory_stats('cuda')
    train_start_time = time.perf_counter()
    
    model.to('cuda')
    model.apply(init_weights)
    
    optimizer = torch.optim.Adam(model.parameters(), lr=0, betas=(0.9, 0.98), eps=1e-9)
    scheduler = get_std_opt(optimizer, d_model=args.d_model, warmup_steps=200, factor=0.2)

    n_epoch = args.n_epoch 
    batch_size = args.batch_size 
    weight = float(args.weight)
    loss_values = []
    eta = 0.1
    curr_best = 1000000
    for epoch in range(n_epoch):
        epoch_weight = weight
        sum_long = 0
        sum_surv = 0
        model = model.train()
        running_loss = 0
        train_id = np.random.permutation(train_id)
        for batch in range(0, len(train_id), batch_size):
            optimizer.zero_grad()
                
            indices = train_id[batch:batch+batch_size]
            batch_data = train_data[train_data["id"].isin(indices)]
            batch_long, batch_base, batch_mask, batch_e, batch_t, obs_time = get_tensors_JM(batch_data.copy(),d_long = args.d_long, d_base = args.d_base)

            input_mask = get_input(batch_mask) #Remove the last non-zero Column
            batch_long_inp = (input_mask.unsqueeze(-1)*batch_long)[:,:-1,:].to('cuda');
            batch_long_out = batch_long[:,1:,:].to('cuda') 
            batch_base_input = (input_mask.unsqueeze(-1)*batch_base)[:,:-1,:].to('cuda'); 
            batch_mask_inp = get_mask(input_mask[:,:-1]).to('cuda')
            batch_mask_out = batch_mask[:,1:].unsqueeze(2).to('cuda') 
            obs_time = obs_time.to('cuda')

            
            yhat_long, yhat_surv = model(batch_long_inp, batch_base_input, batch_mask_inp,
                            obs_time[:,:-1].to('cuda'), obs_time[:,1:].to('cuda'))
            loss1,_ = long_loss(yhat_long, batch_long_out, batch_mask_out)
            loss2 = surv_loss(yhat_surv, batch_mask, batch_e)
            
            if args.model == "JM":
                loss = loss1 + loss2
                
            if args.model == "ToE":
                loss = loss1 + epoch_weight*loss2
                sum_long += float(loss1.detach().item())
                sum_surv += float(loss2.detach().item())

            loss.backward()
            scheduler.step()
            running_loss += loss
        
        loss_values.append(running_loss.tolist())

        model = model.eval()
        vali_loss = 0
        tokens = 0
        for batch in range(0, len(vali_id), args.batch_size):
            indices = vali_id[batch:batch+args.batch_size]
                
            v_batch_data = vali_data[vali_data["id"].isin(indices)]
            v_batch_long, v_batch_base, v_batch_mask, v_batch_e, v_batch_t, v_obs_time = get_tensors_JM(v_batch_data.copy(),d_long = args.d_long, d_base = args.d_base)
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
                loss = loss1 + loss2
            if args.model == "ToE":
                loss = loss1 + epoch_weight*loss2

            vali_loss += loss
            tokens += token

        vali_show = (vali_loss/tokens)
        #vali_values[seed,epoch] = vali_show
        if vali_show < curr_best:
            curr_best = vali_show
            best_model = copy.deepcopy(model.state_dict())

        if args.model == "ToE":
            target_w = sum_long / (sum_surv + 1e-8)
            weight = float(np.exp((1-eta)*np.log(weight) + eta*np.log(target_w)))

    train_end_time = time.perf_counter()
    train_time_sec = train_end_time - train_start_time

    peak_mem_bytes = torch.cuda.max_memory_allocated('cuda')
    peak_mem_mb = peak_mem_bytes / (1024 ** 2)
    peak_mem_gb = peak_mem_bytes / (1024 ** 3)

    print(f"Training time: {train_time_sec:.2f} sec")
    print(f"Peak GPU memory: {peak_mem_mb:.2f} MB ({peak_mem_gb:.2f} GB)")
    print(f"Total params: {total_params:,}")
    plt.plot((loss_values-np.min(loss_values))/(np.max(loss_values)-np.min(loss_values)), 'b-')
    plt.savefig('../plots/loss.png')
    plt.close()
    print('Training complete. Loss values saved to loss.png')

    ##Evaluation
    if args.source == "ToE":
        landmark_times = [4, 6.5, 9]

    if args.source == "JM":
        landmark_times = [1, 2, 3, 4, 5]
        args.pred_steps = 2

    pred_windows = list(range(1, args.pred_steps + 1))
    n_landmarks = len(landmark_times)
    n_windows = len(pred_windows)
    multistep_MSE_array = np.zeros((len(landmark_times), len(pred_windows)))
    AUC_array = np.zeros((n_landmarks, n_windows))
    iAUC_array = np.zeros(n_landmarks)
    true_AUC_array = np.zeros((n_landmarks, n_windows))
    true_iAUC_array = np.zeros(n_landmarks)

    BS_array = np.zeros((n_landmarks, n_windows))
    iBS_array = np.zeros(n_landmarks)
    true_BS_array = np.zeros((n_landmarks, n_windows))
    true_iBS_array = np.zeros(n_landmarks)

    long_mse = np.zeros((args.d_long))  # 3 longitudinal outcomes
    all_surv = []
    all_long = []

    for LT_index, LT in enumerate(landmark_times):
        attn_surv_vecs = []
        attn_long_vecs = []
        pred_times = [x+LT for x in pred_windows]
        print(pred_times)


        # Only keep subjects with survival time > landmark time
        tmp_data = test_data.loc[test_data["time"]>LT,:]
        tmp_id = np.unique(tmp_data["id"].values)
        tmp_all = data_all.loc[data_all["id"].isin(tmp_id),:]
        
        # Only keep longitudinal observations <= landmark time
        tmp_data = tmp_data.loc[tmp_data["obstime"]<=LT,:]
        true_df = true_df.loc[true_df["id"].isin(tmp_id),:]

        true_sub = true_df.loc[true_df["predtime"].isin(pred_times + [LT]), ["id", "predtime", "true_prob", "true_Y1", "true_Y2", "true_Y3"]]
        true_LT = true_sub.loc[true_sub["predtime"] == LT, ["id", "true_prob"]].rename(columns={"true_prob": "true_prob_LT"})
        true_prob_wide = true_sub.pivot_table(index="id", columns="predtime", values="true_prob", aggfunc="first")
        true_prob_full = true_prob_wide.merge(true_LT, on="id", how="left")
        true_prob_tmp = true_prob_full[pred_times].div(true_prob_full["true_prob_LT"], axis=0).fillna(1.0)
        true_prob_tmp_raw = true_prob_full[pred_times].div(true_prob_full["true_prob_LT"], axis=0)
	
        true_Y1_wide = true_sub.pivot_table(index="id", columns="predtime", values="true_Y1", aggfunc="first")[pred_times]
        true_Y2_wide = true_sub.pivot_table(index="id", columns="predtime", values="true_Y2", aggfunc="first")[pred_times]
        true_Y3_wide = true_sub.pivot_table(index="id", columns="predtime", values="true_Y3", aggfunc="first")[pred_times]
        true_Y_tensor = torch.stack([torch.tensor(true_Y1_wide.values),torch.tensor(true_Y2_wide.values),torch.tensor(true_Y3_wide.values)], dim=-1).to('cuda')

        tmp_long, tmp_base, tmp_mask, e_tmp, t_tmp, obs_time = get_tensors_JM(tmp_data.copy(), d_long = args.d_long, d_base = args.d_base)
        tmp_long = tmp_long.to('cuda')
        tmp_base = tmp_base.to('cuda')
        tmp_mask = tmp_mask.to('cuda')
        obs_time = obs_time.to('cuda')
        base_0 = tmp_base[:,0,:].unsqueeze(1)        
        long_0 = tmp_long
        mask_T = torch.ones((long_0.shape[0],1), dtype=torch.bool).to('cuda')
        
        dec_long = long_0
        dec_base = base_0
        
        long_pred = torch.zeros(long_0.shape[0],0,long_0.shape[2]).to('cuda')
        surv_pred = torch.zeros(long_0.shape[0],0,1).to('cuda')
        model.load_state_dict(best_model) 
        model = model.eval()


        for pt in pred_times:
            dec_base = base_0.expand([-1,dec_long.shape[1],-1])
            pred_time = torch.tensor(pt, device=dec_long.device, dtype=dec_long.dtype)

            if args.model == "JM":

                if args.save_attn:
                    
                    out = model.decoder(dec_long.to('cuda'), dec_base, get_mask(tmp_mask).to('cuda'), obs_time.to('cuda'))
                    out = model.decoder_pred(out[:,-1,:].unsqueeze(1).to('cuda'), out, 
                                             tmp_mask.unsqueeze(1).to('cuda'), pred_time, cache_attn=True)
       
                    long_out = model.long(out)
                    surv_out = torch.sigmoid(model.surv(out))
                    # ===== JM: grab cached cross-attn from decoder_pred last layer =====
                    attn = model.decoder_pred.decoder_layers[-1]._last_attn   # [B,H,1,N]
                    eff  = attn.mean(dim=1).squeeze(2)                        # [B,N]
                    
                    key_mask = tmp_mask.float()                               # [B,N]
                    den = key_mask.sum(0).clamp_min(1.0)                      # [N]
                    
                    mean_vec = (eff * key_mask).sum(0) / den                  
                    attn_surv_vecs.append(mean_vec.detach().cpu().numpy())
                    attn_long_vecs.append(mean_vec.detach().cpu().numpy())
                else:
                    out = model.decoder(dec_long.to('cuda'), dec_base, get_mask(tmp_mask).to('cuda'), obs_time.to('cuda'))
                    out = model.decoder_pred(out[:,-1,:].unsqueeze(1).to('cuda'), out, 
                                             tmp_mask.unsqueeze(1).to('cuda'), pred_time, cache_attn=True)
       
                    long_out = model.long(out)
                    surv_out = torch.sigmoid(model.surv(out))
            if args.model == "ToE":
                out = model.decoder(dec_long, dec_base,get_mask(tmp_mask), obs_time)
                if args.save_attn:
                    long_out, surv_out, aux = model.moh_layer(
                        out[:, -1, :].unsqueeze(1),   # q: [B,1,C]
                        out,                          # k: [B,N,C]
                        out,                          # v: [B,N,C]
                        tmp_mask.unsqueeze(1),        # mask: [B,1,N] 
                        pred_time,
                        return_attn=True
                    )

                    # eff_surv: [B,1,N]  or  eff_long: [B,1,N]
                    eff_surv = aux["eff_surv"].squeeze(1)   # -> [B,N]
                    eff_long = aux["eff_long"].squeeze(1)   # -> [B,N]
                    

                    key_mask = tmp_mask.float()             # [B,N]  
                    den = key_mask.sum(0).clamp_min(1.0)    # [N]
                    
                    surv_mean = (eff_surv * key_mask).sum(0) / den   # [N]
                    long_mean = (eff_long * key_mask).sum(0) / den   # [N]
                    
                    attn_surv_vecs.append(surv_mean.detach().cpu().numpy())
                    attn_long_vecs.append(long_mean.detach().cpu().numpy())
                else:
                    long_out, surv_out = model.moh_layer(
                        out[:, -1, :].unsqueeze(1),
                        out,
                        out,
                        tmp_mask.unsqueeze(1),
                        pred_time,
                        return_attn=False
                    )
            long_pred = torch.cat((long_pred, long_out), dim=1)
            surv_pred = torch.cat((surv_pred, surv_out), dim=1)

            dec_long = torch.cat((dec_long, long_out), dim=1)
            tmp_mask = torch.cat((tmp_mask, mask_T), dim=1)
            obs_time = torch.cat((obs_time, torch.tensor(pt).expand([obs_time.shape[0],1]).to('cuda')),dim=1)
            

        stepwise_mse = torch.mean((long_pred - true_Y_tensor)**2, dim=[0, 2])
        multistep_MSE_array[LT_index, :] = stepwise_mse.detach().cpu().numpy()



        if args.save_attn and len(attn_surv_vecs) > 0 and len(attn_long_vecs) > 0:
            surv_heat = pad_stack(attn_surv_vecs)
            long_heat = pad_stack(attn_long_vecs)
        
            save_dir = os.path.join(
                "../Results/attn",
                f"visit_{args.visit_type}",
                f"seed{args.seed}",
                f"c{args.censor}"
            )
            os.makedirs(save_dir, exist_ok=True)
        
            np.save(os.path.join(save_dir, f"LT{LT}_surv_crossattn_{args.model}.npy"), surv_heat)
            np.save(os.path.join(save_dir, f"LT{LT}_long_crossattn_{args.model}.npy"), long_heat)
        
            all_surv.append((LT, surv_heat))
            all_long.append((LT, long_heat))
        

        long_pred = long_pred.detach().cpu().numpy()
        surv_pred = surv_pred.squeeze().detach().cpu().numpy()
        surv_pred = surv_pred.cumprod(axis=1)

        auc, iauc = AUC(surv_pred, e_tmp.numpy(), t_tmp.numpy(), np.array(pred_times))
        AUC_array[LT_index, :] = auc
        iAUC_array[LT_index] = iauc
        
        true_auc, true_iauc = AUC(np.asarray(true_prob_tmp), e_tmp.numpy(), t_tmp.numpy(), np.array(pred_times))
        true_AUC_array[LT_index, :] = true_auc
        true_iAUC_array[LT_index] = true_iauc

        bs, ibs = Brier(surv_pred, e_tmp.numpy(), t_tmp.numpy(),
                            e_train.numpy(), t_train.numpy(), LT, np.array(pred_times))
        BS_array[LT_index, :] = bs
        iBS_array[LT_index] = ibs
        true_bs, true_ibs = Brier(np.asarray(true_prob_tmp), e_tmp.numpy(), t_tmp.numpy(),
                               e_train.numpy(), t_train.numpy(), LT, np.array(pred_times))
        true_BS_array[LT_index, :] = true_bs
        true_iBS_array[LT_index] = true_ibs

    #Longitudinal Prediction
    test_long, test_base, test_mask, e_test, t_test, obs_time = get_tensors_JM(test_data.copy(),d_long = args.d_long, d_base = args.d_base)    
    base_0 = test_base[:,0,:].unsqueeze(1)
    long_pred = torch.zeros(test_long.shape[0],0,test_long.shape[2]).to('cuda')
    
    model = model.eval()
    
    for j in range(1,test_long.shape[1]):
        dec_long = test_long[:,:j,:]
        dec_base = base_0.expand([-1,dec_long.shape[1],-1])
        if args.model == "JM":
            out = model.decoder(dec_long.to('cuda'), dec_base.to('cuda'), 
                                get_mask(test_mask[:,:j]).to('cuda'), obs_time[:,:j].to('cuda'))
            out = model.decoder_pred(out[:,-1,:].unsqueeze(1).to('cuda'), out, 
                                     test_mask[:,:j].unsqueeze(1).to('cuda'), obs_time[:,j].unsqueeze(1).to('cuda'))
          
            long_out = model.long(out)
        if args.model == "ToE":
            long_out,surv_out = model(dec_long.to('cuda'), dec_base.to('cuda'),
                                      get_mask(test_mask[:, :j]).to('cuda'), test_mask[:, :j].to('cuda'), 
                                      obs_time[:, j].unsqueeze(1).to('cuda'))
            long_out = long_out[:, -1, :].unsqueeze(1)
        long_pred = torch.cat((long_pred, long_out), dim=1)
        

    long_pred = long_pred.detach().cpu().numpy()
    long_obs = test_long[:,1:,:].cpu().numpy()
    long_mask = test_mask[:,1:].unsqueeze(2).repeat((1,1,long_pred.shape[-1])).cpu().numpy()
    
    long_obs = np.ma.array(long_obs, mask=1-long_mask)
    long_obs = long_obs.filled(fill_value=np.nan)
    long_mse[:] = MSE(long_pred, long_obs)

    save_path = f"../Results/{args.source}_summary_metric_{args.censor}.csv"

    df_metrics = pd.DataFrame({
        "model": [args.model],
        "seed": [args.seed],
        "opt": [args.opt],
        "visit_type": [args.visit_type],
        "censor_rate": [args.censor],
        "AUC_array": [AUC_array.tolist()],
        "iAUC_array": [iAUC_array.tolist()],
        "true_iauc_array": [true_iAUC_array.tolist()],
        "BS_array": [BS_array.tolist()],
        "iBS_array": [iBS_array.tolist()],
        "true_iBS_array": [true_iBS_array.tolist()],
        "MSE_list": [long_mse.tolist()], 
        "multistep_MSE_list": [multistep_MSE_array.tolist()] 
    })

    if not os.path.exists(save_path):
        df_metrics.to_csv(save_path, index=False, header=True)
    else:
        df_metrics.to_csv(save_path, index=False, mode='a', header=False)

    print("Evaluation complete. Metrics (lists) appended to:", save_path)



    print("Evaluation complete. Metrics (lists) appended to JM_summary_metrics.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="ToE Training Script")
    parser.add_argument("--I", type=int, default=1000, help="Number of simulated subjects")
    parser.add_argument("--source", type=str, default="ToE", help="Source of dataset")
    parser.add_argument("--model", type=str, default="ToE", help="Model")
    parser.add_argument("--d_long", type=int, default=3, help="Number of longitudinal outcomes")
    parser.add_argument("--d_base", type=int, default=2, help="Number of baseline features")
    parser.add_argument("--seed", type=int, default=123, help="Random seed")
    parser.add_argument("--d_model", type=int, default=32)
    parser.add_argument("--nhead", type=int, default=4)
    parser.add_argument("--num_decoder_layers", type=int, default=7)
    parser.add_argument("--n_epoch", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--pred_steps", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument('--opt', type=str, default='none', choices=['none', 'nonlinear'], help='Linear, nonlinear Simulation Setting')
    parser.add_argument("--censor", type=float, default=0.2)
    parser.add_argument('--visit_type', type=str, default='binomial', help='Fixed visit interval or continuous time binomial or continuous or all')
    parser.add_argument("--save_attn", action="store_true", help="If set, return and save attention heatmaps")
    parser.add_argument("--weight", type=float, default=0.1)
    args = parser.parse_args()
    main(args)

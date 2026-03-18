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

def save_mse_to_csv(model, seed, mse_list, filename=f"./Results/ll_mse_results.csv"):
    """Save MSE list as separate columns in CSV"""
    header = ['Model', 'Seed', 'MSE_y1', 'MSE_y2', 'MSE_y3']
    
    file_exists = os.path.isfile(filename)
    
    with open(filename, 'a', newline='') as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(header)
        writer.writerow([model, seed, *mse_list])  # Unpacks all 3 MSE values

def data_preprocessing(source, seed = 123):
    if source == 'JM':
        data = pd.read_pickle('./data/simulated_data.pkl')
    if source == "LSR":
        file_path = f"../data/DIVAT_sim_1000_visit_1000_long_3_seed_{seed}.pkl"
        data = pd.read_pickle(file_path)
        data["cum_hazard"] = data.groupby("id")["Zeta"].cumsum()
        data["true"] = np.exp(-data["cum_hazard"])
        ## split train/test
    I = data['id'].nunique()
    random_id = range(I) #np.random.permutation(range(I))
    train_id = random_id[0:int(0.7*I)]
    test_id = random_id[int(0.7*I):I]

    train_data = data[data["id"].isin(train_id)]
    test_data = data[data["id"].isin(test_id)]

    return train_id, train_data, test_id, test_data, data


def main(d_long = 3, d_base = 2, pred_steps = 3,
         d_model = 32, nhead = 4, n_expert = 4, 
         num_decoder_layers = 7,n_epoch = 2, batch_size = 32,seed = 123, Model = "Gate",source = "LSR"):
    
    logger = logging.getLogger(__name__)
    logger.info(f"Running with parameters: d_base={d_base}, pred_steps={pred_steps}, n_epoch={n_epoch}")
    train_id, train_data, test_id, test_data, data_all= data_preprocessing(source = source, seed=seed)
    torch.manual_seed(0)
    np.random.seed(0)
    minmax_scaler = MinMaxScaler(feature_range=(-1,1))
    train_data.loc[:,["Y1","Y2","Y3"]] = minmax_scaler.fit_transform(train_data.loc[:,["Y1","Y2","Y3"]])
    test_data.loc[:,["Y1","Y2","Y3"]] = minmax_scaler.transform(test_data.loc[:,["Y1","Y2","Y3"]])
    print("start")
    train_long, train_base, train_mask, e_train, t_train, train_obs_time = get_tensors_JM(train_data.copy(),d_base = d_base)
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
        train_id = np.random.permutation(train_id)
        for batch in range(0, len(train_id), batch_size):
            optimizer.zero_grad()
                
            indices = train_id[batch:batch+batch_size]
            batch_data = train_data[train_data["id"].isin(indices)]
                
            batch_long, batch_base, batch_mask, batch_e, batch_t, obs_time = get_tensors_JM(batch_data.copy(),d_base = d_base)
            input_mask = get_input(batch_mask) #Remove the last non-zero Column
            batch_long_inp = (input_mask.unsqueeze(-1)*batch_long)[:,:-1,:].to('cuda'); batch_long_out = batch_long[:,1:,:].to('cuda') 
            batch_base_input = (input_mask.unsqueeze(-1)*batch_base)[:,:-1,:].to('cuda'); 
            batch_mask_inp = get_mask(input_mask[:,:-1]).to('cuda')

            batch_mask_out = batch_mask[:,1:].unsqueeze(2).to('cuda') 
            obs_time = obs_time.to('cuda')
            yhat_long, yhat_surv = model(batch_long_inp, batch_base_input, batch_mask_inp,
                            obs_time[:,:-1].to('cuda'), obs_time[:,1:].to('cuda'))
            loss1 = long_loss(yhat_long, batch_long_out, batch_mask_out)
            loss2 = surv_loss(yhat_surv, batch_mask, batch_e)
            
            loss = loss1 + loss2
            
            loss.backward()
            scheduler.step()
            running_loss += loss
        loss_values.append(running_loss.tolist())
    plt.plot((loss_values-np.min(loss_values))/(np.max(loss_values)-np.min(loss_values)), 'b-')
    plt.savefig('../plots/loss.png')
    plt.close()
    print('Training complete. Loss values saved to loss.png')
    ##Evaluation
    LT = np.quantile(train_data['time'], [0.1] )[0]
    pred_times = np.quantile(train_data['time'].unique(), np.linspace(0.1,0.9,pred_steps+1))[1:]
    n_sim = 1
    # Initialize arrays for storing results
    
    AUC_array = np.zeros((n_sim, 1, len(pred_times)))
    iAUC_array = np.zeros((n_sim, 1))
    true_AUC_array = np.zeros((n_sim, 1, len(pred_times)))
    true_iAUC_array = np.zeros((n_sim, 1))

    BS_array = np.zeros((n_sim, 1, len(pred_times)))
    iBS_array = np.zeros((n_sim, 1))
    true_BS_array = np.zeros((n_sim, 1, len(pred_times)))
    true_iBS_array = np.zeros((n_sim, 1))

    long_mse = np.zeros((n_sim, 3))  # 3 longitudinal outcomes
             
    # Only keep subjects with survival time > landmark time
    tmp_data = test_data.loc[test_data["time"]>LT,:]
    tmp_id = np.unique(tmp_data["id"].values)
    tmp_all = data_all.loc[data_all["id"].isin(tmp_id),:]
    
    # Only keep longitudinal observations <= landmark time
    tmp_data = tmp_data.loc[tmp_data["obstime"]<=LT,:]
    #true_prob_tmp = tmp_all.loc[tmp_all["visit"].isin(pred_times), ["true"]].values.reshape(-1,len(pred_times))
    #true_prob_tmp = tmp_all.loc[tmp_all["predtime"].isin(pred_times), ["true"]].values.reshape(-1,len(pred_times))
    #true_prob_LT = tmp_all.loc[tmp_all["visit"]==LT, ["true"]].values
    #true_prob_LT = tmp_all.loc[tmp_all["predtime"]==LT, ["true"]].values
    #true_prob_tmp = true_prob_tmp / true_prob_LT # true conditional survival
            
    tmp_long, tmp_base, tmp_mask, e_tmp, t_tmp, obs_time = get_tensors_JM(tmp_data.copy(), d_base = d_base)
    tmp_long = tmp_long.to('cuda')
    tmp_base = tmp_base.to('cuda')
    tmp_mask = tmp_mask.to('cuda')
    e_tmp = e_tmp
    t_tmp = t_tmp
    obs_time = obs_time.to('cuda')
    base_0 = tmp_base[:,0,:].unsqueeze(1)        
    long_0 = tmp_long
    mask_T = torch.ones((long_0.shape[0],1), dtype=torch.bool).to('cuda')
    print("obs_time shape", obs_time.shape)
    print(pred_times)
    
    dec_long = long_0
    dec_base = base_0
    
    long_pred = torch.zeros(long_0.shape[0],0,long_0.shape[2]).to('cuda')
    surv_pred = torch.zeros(long_0.shape[0],0,1).to('cuda')
    
    model = model.eval()
        
    for pt in pred_times:
        dec_base = base_0.expand([-1,dec_long.shape[1],-1])
        if Model == "Gate":
            out = model.decoder(dec_long, dec_base, get_mask(tmp_mask), obs_time)
            long_out,surv_out = model.mmoe_layer(out[:,-1,:].unsqueeze(1), out, tmp_mask.unsqueeze(1), torch.tensor(pt))
        if Model == "JM":
            out = model.decoder(dec_long, dec_base, get_mask(tmp_mask), obs_time)
            out = model.decoder_pred(out[:,-1,:].unsqueeze(1), out, tmp_mask.unsqueeze(1), torch.tensor(pt))
            long_out = model.long(out).to('cuda')
            surv_out = torch.sigmoid(model.surv(out)).to('cuda')
        
        long_pred = torch.cat((long_pred, long_out), dim=1)
        surv_pred = torch.cat((surv_pred, surv_out), dim=1)
        dec_long = torch.cat((dec_long, long_out), dim=1)
        tmp_mask = torch.cat((tmp_mask, mask_T), dim=1)
        obs_time = torch.cat((obs_time, torch.tensor(pt).expand([obs_time.shape[0],1]).to('cuda')),dim=1)
    surv_pred = surv_pred.squeeze().detach().cpu().numpy()
    surv_pred = surv_pred.cumprod(axis=1)
    print("shape of surv_pred is", surv_pred.shape)
    print("shape of e_tmp is", e_tmp.shape)
    print("shape of t_tmp is", t_tmp.shape)
    auc, iauc = AUC(surv_pred, e_tmp.numpy(), t_tmp.numpy(), np.array(pred_times))
    AUC_array[0, 0, :] = auc
    iAUC_array[0, 0] = iauc
    #auc, iauc = AUC(true_prob_tmp, np.array(e_tmp), np.array(t_tmp), np.array(pred_times))
    #true_AUC_array[i_sim, LT_index, :] = auc
    #true_iAUC_array[i_sim, LT_index] = iauc
    
    bs, ibs = Brier(surv_pred, e_tmp.numpy(), t_tmp.numpy(),
                        e_train.numpy(), t_train.numpy(), LT, np.array(pred_times))
    BS_array[0, 0, :] = bs
    iBS_array[0, 0] = ibs
    #bs, ibs = Brier(true_prob_tmp, e_tmp.numpy(), t_tmp.numpy(),
    #                    e_train.numpy(), t_train.numpy(), LT, np.array(pred_windows))
    #true_BS_array[0, LT_index, :] = bs
    #true_iBS_array[0, LT_index] = ibs
    
    #Longitudinal Prediction
    test_long, test_base, test_mask, e_test, t_test, t_time = get_tensors_JM(test_data.copy(),d_base = d_base)    
    base_0 = test_base[:,0,:].unsqueeze(1)
    long_pred = torch.zeros(test_long.shape[0],0,test_long.shape[2]).to('cuda')
    
    model = model.eval()
    
    for j in range(1,test_long.shape[1]):
        dec_long = test_long[:,:j,:]
        dec_base = base_0.expand([-1,dec_long.shape[1],-1])
    
        long_out,surv_out = model(dec_long.to('cuda'), dec_base.to('cuda'), 
                            get_mask(test_mask[:,:j]).to('cuda'),
                            t_time[:,:j].to('cuda'),t_time[:,j].unsqueeze(1).to('cuda'))
        long_out = long_out[:,-1,:].unsqueeze(1)
        long_pred = torch.cat((long_pred, long_out), dim=1)
    original_shape = long_pred.shape
    long_pred = minmax_scaler.inverse_transform(long_pred.detach().cpu().numpy().reshape(-1,original_shape[-1]))
    long_obs = minmax_scaler.inverse_transform(test_long[:,1:,:].cpu().numpy().reshape(-1,original_shape[-1]))
    long_pred = long_pred.reshape(original_shape)
    long_obs = long_obs.reshape(original_shape)
    long_mask = test_mask[:,1:].unsqueeze(2).repeat((1,1,long_pred.shape[-1])).cpu().numpy()
    
    long_obs = np.ma.array(long_obs, mask=1-long_mask)
    long_obs = long_obs.filled(fill_value=np.nan)
    
    long_mse[0,:] = MSE(long_pred, long_obs)
    print(long_mse)
    save_path = f'../Results/longitudinal_prediction_{Model}_{seed}.pkl'
    #save_mse_to_csv(Model, seed, long_mse[0,:],f"./Results/MSE_all3_{Model}.csv")
    with open(save_path, "w") as f:
        f.write("AUC Score (Model):\n")
        f.write(np.array2string(AUC_array[0], precision=4, separator=", ") + "\n\n")
        f.write("Integrated AUC Score (Model):\n")
        f.write(np.array2string(iAUC_array[0], precision=4, separator=", ") + "\n\n")
        f.write("Brier ScorAUC_arraye (Model):\n")
        f.write(np.array2string(BS_array[0], precision=4, separator=", ") + "\n\n")
        f.write("Integrated Brier Score (Model):\n")
        f.write(np.array2string(iBS_array[0], precision=4, separator=", ") + "\n\n")
        
        f.write("Longitudinal MSE:\n")
        f.write(np.array2string(long_mse[0], precision=4, separator=", ") + "\n")


    print("evaluation done")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run model with configurable parameters.")
    parser.add_argument("--model", type=str, default="Gate", help="Model type to use")
    parser.add_argument("--source", type=str, default="LSR", help="Data source to use")
    parser.add_argument("--d_base", type=int, default=3, help="Base dimension parameter")
    parser.add_argument("--pred_steps", type=int, default=6, help="Prediction steps")
    parser.add_argument("--n_epoch", type=int, default=10, help="Number of epochs")
    parser.add_argument("--seed", type=int, default=11, help="Random seed for data generation")
    args = parser.parse_args()
    main(d_base = args.d_base, pred_steps = args.pred_steps, n_epoch = args.n_epoch,
          seed = args.seed,Model = args.model, source= args.source)
    
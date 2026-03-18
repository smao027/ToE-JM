## Import Package 
import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import pickle
import sys
import os
sys.path.append('..')
from Functions.util import (get_tensors_JM, get_mask, init_weights, get_std_opt)
from Functions.loss import (long_loss, surv_loss)
from Models.Gate import (Transformer2, Transformer1)
from sklearn.preprocessing import MinMaxScaler

torch.manual_seed(0)

def data_preprocessing(source, normalize=True):
    if source == 'JM':
        ##Load Data
        data = pd.read_pickle('../data/DIVAT_sim_1000_visit_1000_long_3_seed_123_0.02censor.pkl')
        data["cum_hazard"] = data.groupby("id")["Zeta"].cumsum()
        data["true"] = np.exp(-data["cum_hazard"])

        I = data['id'].nunique()

        ## split train/test
        random_id = range(I)
        train_id = random_id[0:int(0.7*I)]
        test_id = random_id[int(0.7*I):I]

        train_data = data[data["id"].isin(train_id)]
        test_data = data[data["id"].isin(test_id)]
        if normalize:
            minmax_scaler = MinMaxScaler(feature_range=(-1,1))
            train_data.loc[:,["Y1","Y2","Y3"]] = minmax_scaler.fit_transform(train_data.loc[:,["Y1","Y2","Y3"]])
            test_data.loc[:,["Y1","Y2","Y3"]] = minmax_scaler.transform(test_data.loc[:,["Y1","Y2","Y3"]])
    return train_id, train_data, test_id, test_data, data


def train_model(d_long=3, d_base=2, d_model=32, nhead=4, 
               num_decoder_layers=7, n_epoch=50, batch_size=32,
               model_save_path='../Saved_models'):
    
    # Create directory if it doesn't exist
    os.makedirs(model_save_path, exist_ok=True)
    
    train_id, train_data, test_id, test_data, data_all = data_preprocessing('JM', normalize=False)
    print("Starting training...")
    
    train_long, train_base, train_mask, e_train, t_train, train_obs_time = get_tensors_JM(train_data.copy(), d_base=d_base)

    model = Transformer2(d_long=d_long, d_base=d_base, d_model=d_model, nhead=nhead,
                        num_decoder_layers=num_decoder_layers)
    model.to('cuda')
    model.apply(init_weights)
    model = model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=0, betas=(0.9, 0.98), eps=1e-9)
    scheduler = get_std_opt(optimizer, d_model=d_model, warmup_steps=200, factor=0.2)

    loss_values = []

    for epoch in range(n_epoch):
        running_loss = 0
        train_id = np.random.permutation(train_id)
        for batch in range(0, len(train_id), batch_size):
            optimizer.zero_grad()
                
            indices = train_id[batch:batch+batch_size]
            batch_data = train_data[train_data["id"].isin(indices)]
                
            batch_long, batch_base, batch_mask, batch_e, batch_t, obs_time = get_tensors_JM(batch_data.copy(), d_base=d_base)
            batch_long_inp = batch_long[:,:-1,:].to('cuda')
            batch_long_out = batch_long[:,1:,:].to('cuda')
            batch_base = batch_base[:,:-1,:].to('cuda')
            batch_mask_inp = get_mask(batch_mask[:,:-1]).to('cuda')
            batch_mask_out = batch_mask[:,1:].unsqueeze(2).to('cuda') 
            obs_time = obs_time.to('cuda')
            
            yhat_long, yhat_surv = model(batch_long_inp, batch_base, batch_mask_inp,
                                        obs_time[:,:-1].to('cuda'), obs_time[:,1:].to('cuda'))
            loss1 = long_loss(yhat_long, batch_long_out, batch_mask_out)
            loss2 = surv_loss(yhat_surv, batch_mask, batch_e)
            loss = loss1 + loss2
            
            loss.backward()
            scheduler.step()
            running_loss += loss
        
        loss_values.append(running_loss.tolist())
        print(f"Epoch {epoch+1}/{n_epoch}, Loss: {running_loss.item():.4f}")
        print("long gate", model.mmoe_layer.last_gate_weights_long.detach().cpu())
        print("surv gate", model.mmoe_layer.last_gate_weights_surv.detach().cpu())
    
    # Plot and save loss
    plt.plot((np.array(loss_values)-np.min(loss_values))/(np.max(loss_values)-np.min(loss_values)), 'b-')
    plt.savefig('../plots/loss.png')
    plt.close()
    
    # Save the trained model
    model_save_file = os.path.join(model_save_path, 'transformer_model.pth')
    torch.save({
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'loss_values': loss_values,
        'd_long': d_long,
        'd_base': d_base,
        'd_model': d_model,
        'nhead': nhead,
        'num_decoder_layers': num_decoder_layers
    }, model_save_file)
    
    print(f'Training complete. Model saved to {model_save_file}')
    print(f'Loss plot saved to ../plots/loss.png')

if __name__ == "__main__":
    train_model(d_base=3, n_epoch=50)
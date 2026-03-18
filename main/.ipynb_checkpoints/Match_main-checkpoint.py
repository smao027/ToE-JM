import torch
import torch.optim as optim
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(device)
import sys
sys.path.append('..')
from Models.models import MATCH,ResNet
from Functions.util import (get_tensors_MATCH, augment, format_output)
from Functions.loss import CE_loss, long_loss
from Functions.metrics import (AUC, Brier)
from Simulations.data_simulation_JM import simulate_JM_base
#from Simulation.data_simulation_nonPH import simulate_JM_nonPH

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
pd.options.mode.chained_assignment = None

import pickle
import time
start = time.time()


n_sim = 2
I = 1000
obstime = [0,1,2,3,4,5,6,7,8,9,10]

landmark_times = [1,2,3,4,5]
pred_windows = [1,2,3]

AUC_array = np.zeros((n_sim, len(landmark_times), len(pred_windows)))
iAUC_array = np.zeros((n_sim, len(landmark_times)))
true_AUC_array = np.zeros((n_sim, len(landmark_times), len(pred_windows)))
true_iAUC_array = np.zeros((n_sim, len(landmark_times)))

BS_array = np.zeros((n_sim, len(landmark_times), len(pred_windows)))
iBS_array = np.zeros((n_sim, len(landmark_times)))
true_BS_array = np.zeros((n_sim, len(landmark_times), len(pred_windows)))
true_iBS_array = np.zeros((n_sim, len(landmark_times)))


for i_sim in range(n_sim):
    if i_sim % 10 == 0:
        print("i_sim:",i_sim)
    
    np.random.seed(i_sim)    
    data_all = simulate_JM_base(I=I, obstime=obstime, opt="none", seed=i_sim)
    data = data_all[data_all.obstime < data_all.time]
    
    ## split train/test
    random_id = range(I) #np.random.permutation(range(I))
    train_id = random_id[0:int(0.7*I)]
    test_id = random_id[int(0.7*I):I]

    train_data = data[data["id"].isin(train_id)]
    test_data = data[data["id"].isin(test_id)]
    
    ## Scale data using Min-Max Scaler
    minmax_scaler = MinMaxScaler(feature_range=(-1,1))
    train_data.loc[:,["Y1","Y2","Y3"]] = minmax_scaler.fit_transform(train_data.loc[:,["Y1","Y2","Y3"]])
    test_data.loc[:,["Y1","Y2","Y3"]] = minmax_scaler.transform(test_data.loc[:,["Y1","Y2","Y3"]])
    
    train_long, train_base, train_mask, e_train, t_train, train_obs_time = get_tensors_MATCH(train_data.copy()) # for BS


    ## Train model
    torch.manual_seed(0)

    out_len = 4
    model = MATCH(3,2, out_len)
    model = model.train()
    optimizer = optim.Adam(model.parameters())

    n_epoch = 25
    batch_size = 32
    
    test_long, test_base, test_mask, e_test, t_test, test_obs_time = get_tensors_MATCH(test_data.copy())
    test_long, test_base, test_mask, e_test, t_test, subjid_test = augment(
        test_long, test_base, test_mask, e_test, t_test)
    
    loss_values = []
    loss_test = []
    for epoch in range(n_epoch):
        running_loss = 0
        train_id = np.random.permutation(train_id)
        for batch in range(0, len(train_id), batch_size):
            optimizer.zero_grad()
            
            indices = train_id[batch:batch+batch_size]
            batch_data = train_data[train_data["id"].isin(indices)]
            
            batch_long, batch_base, batch_mask, batch_e, batch_t, obs_time = get_tensors_MATCH(batch_data.copy())
            batch_long_aug, batch_base, batch_mask, batch_e, batch_t, subjid = augment(
                batch_long, batch_base, batch_mask, batch_e, batch_t)
            
            if len(indices)>1: #drop if last batch size is 1
                yhat_surv, yhat_long = model(batch_long_aug, batch_base, batch_mask)
                s_filter, e_filter = format_output(obs_time, batch_mask, batch_t, batch_e, out_len)
                print("yhat_long shape:", yhat_long.shape)
                print("batch_long shape:", batch_long.shape)
                print("yhat_surv shape:", yhat_surv.shape)
                print("s_filter shape:", s_filter.shape)
                print("e_filter shape:", e_filter.shape)
                print("obs_time shape:", obs_time.shape)
                print("batch_mask shape:", batch_mask.shape)
                print("batch_t shape:", batch_t.shape)
                print("batch_e shape:", batch_e.shape)
                loss1 = CE_loss(yhat_surv, s_filter, e_filter); loss = long_loss(yhat_long, batch_long, batch_mask)
                loss = loss1 + loss2
                loss.backward()
                optimizer.step()
                running_loss += loss
        yhat_surv_test = torch.softmax(model(test_long, test_base, test_mask), dim=1)
        s_filter_t, e_filter_t = format_output(test_obs_time, test_mask, t_test, e_test, out_len)
        loss_t = CE_loss(yhat_surv_test, s_filter_t, e_filter_t)
        loss_test.append(loss_t.tolist())
        loss_values.append(running_loss.tolist())
    plt.plot((loss_values-np.min(loss_values))/(np.max(loss_values)-np.min(loss_values)), 'b-')
    plt.plot((loss_test-np.min(loss_test))/(np.max(loss_test)-np.min(loss_test)), 'g-')
    







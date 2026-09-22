import torch
import torch.nn as nn
import numpy as np



def long_loss(yhat, y, mask):
    mask = mask.repeat((1,1,y.shape[2]))
    loss_func = nn.MSELoss(reduction='none')
    #loss_func = nn.L1Loss(reduction='none')
    #loss_func = nn.SmoothL1Loss(reduction='none', beta=0.5)
    loss = loss_func(yhat, y)
    loss = loss * mask
    loss = loss.sum()/mask.sum()
    num_tokens= mask.sum()
    return loss, num_tokens


def surv_loss(surv_pred, mask, event):
    # mask = mask.numpy()
    # event = event.numpy()
    def to_numpy(x):
        if isinstance(x, torch.Tensor):
            return x.detach().cpu().numpy()
        elif isinstance(x, np.ndarray):
            return x
        else:
            return np.array(x)

    mask = to_numpy(mask)
    event = to_numpy(event)
    event = np.atleast_1d(event)   # 
    mask_out = mask[:,1:]
    mask_rev = mask_out[:,::-1]
    event_time_index = mask_out.shape[1] - np.argmax(mask_rev, axis=1) - 1
    
    e_filter = np.zeros([mask_out.shape[0],mask_out.shape[1]])
    for row_index, row in enumerate(e_filter):
        if event[row_index]:
            row[event_time_index[row_index]] = 1
    s_filter = mask_out - e_filter

    s_filter = torch.tensor(s_filter).to('cuda')
    e_filter = torch.tensor(e_filter).to('cuda')
    
    surv_pred = surv_pred.squeeze()
    eps = 1e-6
    surv_pred = surv_pred.clamp(eps, 1.0 - eps)
    nll_loss = torch.log(surv_pred)*s_filter + torch.log(1-surv_pred)*e_filter
    nll_loss = nll_loss.sum() / mask_out.sum()
    
    return -nll_loss

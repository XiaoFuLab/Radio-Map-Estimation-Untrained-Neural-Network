import matplotlib.pyplot as plt
import torch
import numpy as np
import scipy.io as sio




def load_data_new(DATA_PATH, device):
    data = sio.loadmat(DATA_PATH)

    T = torch.from_numpy(data['T']).type(torch.float32)
    
    S_true = torch.from_numpy(data['S_true']).type(torch.float32)
    C_true = torch.from_numpy(data['C_true']).type(torch.float32)
    T_true = torch.from_numpy(data['T_true']).type(torch.float32)
    
    # Permutation for compatibility with matlab generated arrays
    T = T.permute(2,0,1).to(device)
    T_true = T_true.permute(2,0,1).to(device)
    
    try:
        S_true = S_true.permute(2,0,1).to(device)
    except:
        S_true = S_true.unsqueeze(dim=0)
    
    C_true = C_true.permute(1,0).to(device)
    
    return T, C_true, S_true, T_true

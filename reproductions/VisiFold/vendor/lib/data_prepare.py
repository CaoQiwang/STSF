import torch
import numpy as np
import os
from .utils import print_log, StandardScaler
# ! X shape: (B, T, N, C)

class IndexDataset(torch.utils.data.Dataset):
    def __init__(self, data, in_steps, out_steps, scaler=None, device='cuda'):
        self.length = data.shape[0] - in_steps - out_steps + 1
        # self.data   = torch.as_tensor(data, dtype=torch.float32, device=device)
        self.data = data
        self.in_steps = in_steps
        self.out_steps = out_steps
        if scaler is not None:
            self.scaler = scaler
        else:
            self.scaler = self.get_scaler()

    def get_scaler(self): 
        return StandardScaler(self.data[..., 0].mean(), self.data[..., 0].std())

    def __len__(self):
        return self.length
    
    def __getitem__(self, idx):
        x = self.data[idx : idx + self.in_steps, :, :].copy()
        y = self.data[idx + self.in_steps : idx + self.in_steps + self.out_steps, :, 0]
        if self.scaler:
            x[..., 0] = self.scaler.transform(x[..., 0])
        return torch.FloatTensor(x), torch.FloatTensor(y)
    
    # def __getitem__(self, idx):
    #     x = self.data[idx : idx + self.in_steps].clone()
    #     y = self.data[idx + self.in_steps : idx + self.in_steps + self.out_steps, :, 0].clone()
    #     if self.scaler:
    #         x[..., 0] = self.scaler.transform(x[..., 0])
    #     return x, y

    def get_x_shape(self):
        return (len(self),) + self[0][0].shape
    
    def get_y_shape(self):
        return (len(self),) + self[0][1].shape
    

def get_dataloaders(
    data_dir, batch_size=64, log=None, in_steps=288,  out_steps=288
):
    data = np.load(os.path.join(data_dir, "data.npz"))["data"].astype(np.float32)

    train_data = data[:int(data.shape[0]*0.6)]
    val_data   = data[int(data.shape[0]*0.6):int(data.shape[0]*0.8)]
    test_data  = data[int(data.shape[0]*0.8):]

    train_dataset = IndexDataset(train_data, in_steps, out_steps)
    scaler = train_dataset.scaler
    val_dataset  = IndexDataset(val_data, in_steps, out_steps, scaler)
    test_dataset = IndexDataset(test_data, in_steps, out_steps, scaler)
     
    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=batch_size, shuffle=True, drop_last=True, num_workers=4)
    val_loader = torch.utils.data.DataLoader(val_dataset, batch_size=batch_size, shuffle=False, drop_last=False, num_workers=4)
    test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=batch_size, shuffle=False, drop_last=False, num_workers=4)
    
    print_log(f"Trainset:\tx-{train_dataset.get_x_shape()}\ty-{train_dataset.get_y_shape()}", log=log)
    print_log(f"Valset:  \tx-{val_dataset.get_x_shape()}  \ty-{val_dataset.get_y_shape()}", log=log)
    print_log(f"Testset:\tx-{test_dataset.get_x_shape()}\ty-{test_dataset.get_y_shape()}", log=log)

    return train_loader, val_loader, test_loader, scaler


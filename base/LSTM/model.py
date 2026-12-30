"""Station-wise LSTM with shared parameters and a direct multi-step readout."""
import torch
from torch import nn

class Recurrent(nn.Module):
    cell=nn.LSTM
    def __init__(self,h,hidden=64):
        super().__init__()
        self.rnn=self.cell(5,hidden,batch_first=True)
        self.head=nn.Linear(hidden,h)
    def forward(self,x):
        b,l,n,_=x.shape
        t=x[...,1]*(2*torch.pi)
        w=x[...,2]*(2*torch.pi/7)
        h=torch.stack([x[...,0],t.sin(),t.cos(),w.sin(),w.cos()],dim=-1)
        z=h.transpose(1,2).reshape(b*n,l,5)
        return self.head(self.rnn(z)[0][:,-1]).view(b,n,-1).transpose(1,2)

class LSTM(Recurrent):
    cell=nn.LSTM

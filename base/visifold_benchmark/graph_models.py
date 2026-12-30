"""Adapters to [B, history, station, feature] -> standardized [B, lead, station]."""
import numpy as np
import torch
from torch import nn
from shared import ROOT
from DCRNN.model.dcrnn import DCRNN
from DCRNN.script import data_loader as dc_data
from STGCN.model.stgcn import STGCN
from STGCN.script import data_loader as st_data
from STAEformer.model import STAEformer
from STDN.model import make_model

def edge_list(d):
    return ROOT / 'data' / d.ds / (d.ds + '.csv')

class MultiSTGCN(nn.Module):
    def __init__(self,d):
        super().__init__()
        adj=st_data._load_edge_graph(edge_list(d),d.n)
        self.core=STGCN(d.n,st_data.chebyshev_polynomials(adj,3),n_his=d.h,ks=3,kt=3,dropout=.1)
        head=self.core.output
        head.weight=nn.Parameter(torch.empty(head.weight.size(0),d.h))
        nn.init.xavier_uniform_(head.weight)
        head.node_bias=nn.Parameter(torch.zeros(1,1,d.n,d.h))

    def forward(self,x):
        x=x[...,:1]
        for block in self.core.blocks:
            x=block(x,self.core.cheb_polynomials)
        head=self.core.output
        z=head.sigmoid(head.norm(head.temporal(x)))
        return (z @ head.weight+head.node_bias)[:,0].transpose(1,2)

def diffusion_bank(supports):
    # Follow base/DCRNN/model/dcrnn.py exactly, including its x0 between supports.
    a,b=(s.to_dense() for s in supports)
    eye=torch.eye(a.shape[0],dtype=a.dtype,device=a.device)
    ba=b@a
    basis=torch.stack([eye,a,2*(a@a)-eye,ba,2*(b@ba)-a],dim=1)
    return basis.flatten(0,1).contiguous()

class PackedDiffusion(nn.Module):
    """Same graph convolution, with one dense product for the five fixed operators."""
    def __init__(self,layer):
        super().__init__()
        assert layer.max_diffusion_step==2
        w=layer.weight.detach()
        self.weight=nn.Parameter(w.reshape(-1,5,w.size(-1)).transpose(0,1).contiguous().view_as(w))
        self.bias=layer.bias

    def forward(self,inputs,state,bank):
        base=torch.cat((inputs,state),dim=-1)
        b,n,f=base.shape
        features=(bank @ base).reshape(b,n,5*f)
        return features @ self.weight + self.bias

class FastDCRNN(nn.Module):
    def __init__(self,d):
        super().__init__()
        adj=dc_data._load_edge_graph(edge_list(d),d.n)
        supports=dc_data.dual_random_walk_supports(adj)
        net=DCRNN(supports,input_dim=2,output_dim=1,rnn_units=64,num_rnn_layers=2,
                  max_diffusion_step=2,horizon=d.h,cl_decay_steps=2000,use_curriculum_learning=True)
        self.register_buffer('bank',diffusion_bank(supports))
        for cell in [*net.encoder.cells,*net.decoder.cells]:
            cell.gates=PackedDiffusion(cell.gates)
            cell.candidate=PackedDiffusion(cell.candidate)
        self.core=net

    def forward(self,x,labels=None,seen=0):
        net=self.core
        states=net.encoder(x[...,:2],self.bank)
        use_teacher=self.training and labels is not None
        if use_teacher:
            take=torch.rand(net.horizon,device=x.device)<net.sampling_threshold(seen)
        step=x.new_zeros((x.shape[0],x.shape[2],1))
        outputs=[]
        for t in range(net.horizon):
            out,states=net.decoder(step,states,self.bank)
            outputs.append(out)
            step=torch.where(take[t],labels[:,t,:,None],out) if use_teacher else out
        return torch.stack(outputs,1).squeeze(-1)

class MultiSTAEformer(nn.Module):
    def __init__(self,d):
        super().__init__()
        self.core=STAEformer(d.n,in_steps=d.h,out_steps=d.h,steps_per_day=288,
            input_dim=3,output_dim=1,input_embedding_dim=24,tod_embedding_dim=24,
            dow_embedding_dim=24,spatial_embedding_dim=0,adaptive_embedding_dim=80,
            feed_forward_dim=256,num_heads=4,num_layers=3,dropout=.1,use_mixed_proj=True)

    def forward(self,x):
        return self.core(x).squeeze(-1)

def laplacian_pe(d):
    edges=np.loadtxt(edge_list(d),delimiter=',',skiprows=1)[:,:2].astype(np.int64)
    a=np.zeros((d.n,d.n),dtype=np.float32)
    a[edges[:,0],edges[:,1]]=1.
    degree=a.sum(1)
    inv=np.zeros_like(degree)
    inv[degree>0]=degree[degree>0]**-.5
    lap=np.eye(d.n)-(a*inv[None,:]).T*inv[None,:]
    vals,vecs=np.linalg.eig(lap)
    start=int((degree==0).sum())+1
    enc=vecs[:,vals.argsort()[start:start+32]].real.copy().astype(np.float32)
    assert enc.shape==(d.n,32) and np.isfinite(enc).all()
    return torch.from_numpy(enc)

class MultiSTDN(nn.Module):
    def __init__(self,d):
        super().__init__()
        args={'Data':dict(num_of_vertices=d.n,time_slice_size=5,dataset_name=d.ds),
              'Training':dict(gpu=1,L=2,K=16,d=8,node_miss_rate=.1,T_miss_len=d.h,
                              reference=3,num_his=d.h,num_pred=d.h,order=3,in_channels=1,out_channels=1)}
        self.core=make_model(args)
        self.register_buffer('lap',laplacian_pe(d))
        self.register_buffer('offset',torch.arange(1-d.h,d.h+1))

    def calendar(self,x):
        # The last observed timestamp determines the entire calendar, including midnight/week rollovers.
        last=x[:,-1,0,2].long()*288+(x[:,-1,0,1]*288).round().long()
        slot=last[:,None]+self.offset[None]
        return torch.stack(((slot//288)%7,slot%288),-1)

    def forward(self,x):
        te=self.calendar(x)
        return self.core(x[...,:1],te,self.lap,'train' if self.training else 'test').squeeze(-1)

def graph_model(d,m):
    if m=='STGCN':
        return MultiSTGCN(d),dict(lr=.001,wd=0.,batch=64,amp=True,ks=3,kt=3,dropout=.1,head='direct',input='flow')
    if m=='DCRNN':
        return FastDCRNN(d),dict(lr=.001,wd=0.,batch=64 if d.h==24 else 32,amp=True,hidden=64,layers=2,
                                 diffusion=2,decay=2000,input='flow, TOD',head='autoregressive')
    if m=='STAEformer':
        return MultiSTAEformer(d),dict(lr=.001,wd=.0005 if d.ds=='PEMS04' else .0015,batch=16,
            amp=True,layers=3,heads=4,model_dim=152,ffn=256,adaptive_dim=80,dropout=.1,input='flow, TOD, DOW')
    if m=='STDN':
        return MultiSTDN(d),dict(lr=.001,wd=0.,batch=16,amp=True,L=2,K=16,d=8,order=3,reference=3,
            input='flow, calendar from last timestamp, graph Laplacian PE')
    raise ValueError(m)

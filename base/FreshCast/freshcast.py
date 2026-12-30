"""FreshCast for Lq=H=96 and 5-minute data. Paper-based implementation of
He et al., arXiv:2610.07834v3, Sections 3.3--3.6 and Appendix A.
A timestamp t denotes the FIRST unobserved slot.
"""
from copy import deepcopy
import math
import torch
from torch import nn
import torch.nn.functional as F

H, DAY, WEEK, N, J = 96, 288, 2016, 200, 8

class Channel:
    """One standardized channel. PeMS is shorter than the 112-day recent pool."""
    def __init__(self,series,cut):
        assert series.ndim==1 and WEEK+H<cut<=len(series)<=112*DAY
        self.cut=cut
        train=series[:cut].double()
        self.mu=float(train.mean())
        self.std=max(1e-6,float(train.std(correction=0)))
        self.z=z=(series.float()-self.mu)/self.std
        stats=[]
        for lag in (DAY,WEEK):
            a,b=z[lag:cut],z[:cut-lag]
            stats.append(F.cosine_similarity(a-a.mean(),b-b.mean(),dim=0))
        self.stats=torch.stack([*stats,z[:cut].diff().square().mean()])
        self.windows=z.unfold(0,H,1)
        self.mean=self.windows.mean(-1)
        centered=self.windows-self.mean[:,None]
        self.scale=centered.square().mean(-1).sqrt().clamp_min(.01)
        self.shape=F.normalize(centered,dim=-1)
        self.periods=torch.tensor([DAY,WEEK]).repeat_interleave(J)
        self.ranks=torch.arange(J).repeat(2)

    @torch.no_grad()
    def candidates(self,t,static=False,inspect=False):
        # Compute window similarities densely, exclude non-mature rows BEFORE top-k.
        assert t.ndim==1 and t.dtype==torch.long and t.min()>=2*H+N and t.max()<=len(self.z)
        end=t.clamp_max(self.cut) if static else t
        last=end-H
        stop=int(last.max())
        sim=self.shape[t-H]@self.shape[:stop-H+1].T
        sim.masked_fill_(torch.arange(H,stop+1)[None]>last[:,None],-torch.inf)
        top,idx=sim.topk(N,dim=1)
        assert torch.isfinite(top).all()
        lag=t-last
        steps=(lag[:,None]+self.periods-1)//self.periods
        seasonal=t[:,None]-(steps+self.ranks)*self.periods
        ids=torch.cat([seasonal,idx+H],1)
        mask=ids>=H
        assert (ids+H<=end[:,None]).all()
        if inspect:
            return ids,mask
        ii=ids.clamp_min(H)
        past=ii-H
        q=t[:,None]-H
        age=t[:,None]-ii
        # Two indicator variables encode the three sources: day, week, shape.
        family=torch.arange(ids.size(1))
        daily=(family<J).expand_as(ids)
        weekly=((family>=J)&(family<2*J)).expand_as(ids)
        cs=torch.cat([sim.gather(1,past[:,:2*J]),top],1)
        level=(self.mean[past]-self.mean[q]).abs()/self.scale[q]
        ratio=(self.scale[past]/self.scale[q]).log()
        def phase(p):
            frac=age.remainder(p).float()/p
            return 2*torch.minimum(frac,1-frac)
        z=torch.stack([daily.float(),weekly.float(),cs,torch.log1p(age.float()/DAY),
                       phase(DAY),phase(WEEK),level,ratio,
                       *(e.expand_as(cs) for e in self.stats)],dim=-1)
        value=self.windows[ii]
        pp=past[:,2*J:]
        value[:,2*J:]=self.mean[q,None]+self.scale[q,None]*(
            (value[:,2*J:]-self.mean[pp,None])/self.scale[pp,None])
        return z,mask,value.clamp_(-1000,1000)


class Kernel(nn.Module):
    def __init__(self):
        super().__init__()
        self.skip=nn.Linear(11,1)
        self.net=nn.Sequential(nn.Linear(11,64),nn.ReLU(),nn.Linear(64,64),nn.ReLU(),nn.Linear(64,1))
        self.log_beta=nn.Parameter(torch.zeros(()))
        assert sum(p.numel() for p in self.parameters())==5006

    def forward(self,z,mask,value):
        score=(self.skip(z)+self.net(z)).squeeze(-1)*self.log_beta.exp()
        weights=score.masked_fill(~mask,-torch.inf).softmax(dim=1)
        return torch.bmm(weights.unsqueeze(1),value).squeeze(1)


def calibration_origins(origins):
    return origins[torch.linspace(0,len(origins)-1,100).round().long()]


@torch.no_grad()
def rule_mse(ch,origins):
    """Estimate the loss scale on 100 validation queries, using only matured analogs."""
    t=calibration_origins(origins)
    _,mask,v=ch.candidates(t)
    y=ch.windows[t]
    season=[]
    for start in (0,J):
        for m in (1,2,4,8):
            keep=mask[:,start:start+m]
            x=v[:,start:start+m].masked_fill(~keep[...,None],torch.nan)
            season.append(torch.nanquantile(x,.5,dim=1))
    shape=[v[:,2*J:2*J+k].mean(1) for k in (1,5,20,50,100,N)]
    a=torch.stack(season)[:,None]-y
    b=torch.stack(shape)[None]-y
    assert torch.isfinite(a).all()
    return torch.stack([((1-r)*a+r*b).square().mean((-1,-2)).amin()
                        for r in [i/10 for i in range(11)]]).min().clamp_min(1e-6)


def sample(ch,origins,g):
    start=WEEK+H
    n=ch.cut-H+1-start
    t=start+torch.randperm(n,generator=g)[:150]
    assert len(t)==150 and (t+H<=ch.cut).all()
    scale=rule_mse(ch,origins)
    return (*ch.candidates(t),ch.windows[t],scale.expand(len(t)))


def train_kernel(samples,log,check,epochs=30):
    """One shared kernel, with moving-average parameters. No forecaster is consulted."""
    batches=[torch.cat(col) for col in zip(*samples)]
    samples.clear()
    model=Kernel()
    ema=deepcopy(model).requires_grad_(False).eval()
    opt=torch.optim.AdamW(model.parameters(),lr=2e-3,weight_decay=.01)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs)
    losses=[]
    count=len(batches[0])
    for epoch in range(epochs):
        check()
        total=0.
        for i in torch.randperm(count).split(256):
            z,m,v,y,eps=[x.index_select(0,i) for x in batches]
            pred=model(z,m,v)
            loss=((pred-y).square().mean(1)/eps).clamp_max(20).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            with torch.no_grad():
                for target,source in zip(ema.parameters(),model.parameters()):
                    target.lerp_(source,.005)
            total+=loss.item()*len(i)
        sched.step()
        assert math.isfinite(total)
        losses.append(total/count)
        log("epoch",epoch+1,"normalized loss",round(losses[-1],6))
    return ema,losses


@torch.inference_mode()
def predict(ch,t,static,model):
    pred=torch.cat([model(*ch.candidates(q,static=static)) for q in t.split(256)])
    return pred*ch.std+ch.mu


def closed_form(base,memory,y,channel_std):
    """Eq. 6 in training-standardized units, one coefficient for the whole panel."""
    idx=calibration_origins(torch.arange(len(y)))
    scale=channel_std.double().clamp_min(1e-6)
    e=(y[idx].double()-base[idx])/scale
    d=(memory[idx].double()-base[idx])/scale
    return float(((e*d).sum()/d.square().sum().clamp_min(1e-12)).clamp(0,1))

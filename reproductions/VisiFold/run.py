"""VisiFold, unmodified upstream model with a small STSF training harness."""
from server_guard import server_only, training_device
if __name__ == "__main__":
    server_only()
import argparse, csv, json, os, random, time
from pathlib import Path
import numpy as np
import torch
from vendor.model.VisiFold import VisiFold
from vendor.lib.data_prepare import IndexDataset

HOME = Path(__file__).resolve().parent
ROOT = HOME.parents[1] / 'data'
WEEK = 2016
VERSION = 'cc035f7e803ca793b132bec3a834e8e2b39a9f99'

def load_data(ds, root=ROOT):
    path=Path(root)/ds/(ds+'.npz')
    with np.load(path,allow_pickle=False) as f:
        x=f['data']
    assert x.shape=={'PEMS04':(16992,307,3),'PEMS08':(17856,170,3)}[ds]
    assert np.isfinite(x).all()
    a,b=int(.6*len(x)),int(.8*len(x))
    # Define groups on the unmodified sensors, exclusively inside the training part.
    strict=(x[WEEK:a]==x[:a-WEEK]).all(axis=(0,2))
    group,count=np.unique(x[:a].transpose(1,0,2),axis=0,return_inverse=True,return_counts=True)[1:]
    group=group.reshape(-1)
    # Upstream data.npz starts DOW at 0 in BOTH districts.
    t=np.arange(len(x))[:,None]
    data=np.empty_like(x,dtype=np.float32)
    data[...,0]=x[...,0]
    data[...,1]=(t%288)/288
    data[...,2]=(t//288)%7
    return data, (0,a,b,len(x)), strict,group,count

def config(ds,h):
    c=json.loads((HOME/'params.json').read_text())[f'{ds}-{h}']
    # The authors' CLI overrides stale YAML lengths before constructing the model.
    for obj in (c,c['model_args']):
        obj.update(in_steps=h,out_steps=h)
    return c

class Batches:
    """Vectorize upstream IndexDataset, keeping the exact split-specific start set."""
    def __init__(self,data,h,scaler,device):
        self.length=len(data)-2*h+1
        self.h=h
        self.y=torch.from_numpy(data[:,:,0].copy()).to(device)
        x=data.copy()
        x[:,:,0]=scaler.transform(x[:,:,0])
        self.x=torch.from_numpy(x).to(device)
        self.offset=torch.arange(h,device=device)
    def get(self,start):
        ix=start[:,None]+self.offset[None,:]
        return self.x[ix],self.y[ix+self.h]
    def __len__(self): return self.length

def atomic_save(obj,path):
    temp=path.with_suffix('.tmp')
    torch.save(obj,temp)
    os.replace(temp,path)

def train(ds,h,out,device,seed,root,resume=True,variant='full'):
    training_device(device)
    c=config(ds,h)
    data,cuts,flag,group,count=load_data(ds,root)
    _,a,b,n=cuts
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    loader=IndexDataset(data[:a],h,h)
    sc=loader.scaler
    net=VisiFold(**c['model_args']).to(device)
    optimizer=torch.optim.Adam(net.parameters(),lr=c['lr'],eps=c.get('eps',1e-8),
                  weight_decay=c.get('weight_decay',0),foreach=False)
    scheduler=torch.optim.lr_scheduler.MultiStepLR(optimizer,milestones=c['milestones'],gamma=c.get('lr_decay_rate',.1))
    src=Batches(data[:a],h,sc,device)
    valid=Batches(data[a:b],h,sc,device)
    # Split-by-time BEFORE windowing. No gradient updates or model selection on test.
    for index in [0,86,len(src)-1]:
        x,y=src.get(torch.tensor([index],device=device))
        xx,yy=loader[index]
        assert torch.equal(x[0].cpu(),xx) and torch.equal(y[0].cpu(),yy)
    bs=c['batch_size']
    out=Path(out)/f'{ds}_{h}_{seed}_{variant}'
    out.mkdir(parents=True,exist_ok=True)
    info=dict(dataset=ds,steps=h,seed=seed,variant=variant,version=VERSION,device=device,
              torch=str(torch.__version__),numpy=np.__version__,config=c,cuts=list(cuts),
              train_windows=len(src),valid_windows=len(valid),test_windows=n-b-2*h+1,
              n_params=sum(p.numel() for p in net.parameters()),train_mean=sc.mean,train_sd=sc.std,
              strict=np.flatnonzero(flag).tolist(),trajectories=int(len(count)))
    print(json.dumps(info),flush=True)
    assert variant in ('full','unique','no_strict')
    weight={'full':np.ones(len(flag)), 'unique':1/count[group], 'no_strict':(~flag).astype(float)}[variant]
    weight=torch.tensor(weight,dtype=torch.float32,device=device)
    criterion=torch.nn.HuberLoss()
    gen=torch.Generator().manual_seed(seed+1024)
    best=float('inf'); best_ep=0; begin=1; history=[]
    if (out/'last.pt').exists() and resume:
        last=torch.load(out/'last.pt',map_location='cpu',weights_only=True)
        assert last['info']['config']==c and last['info']['variant']==variant
        net.load_state_dict(last['model'])
        optimizer.load_state_dict(last['optimizer'])
        scheduler.load_state_dict(last['scheduler'])
        best=last['best']; best_ep=last['best_epoch']; history=last['history']; begin=last['epoch']+1
        gen.set_state(last['shuffle_rng'])
        torch.set_rng_state(last['cpu_rng'])
        if device=='cuda': torch.cuda.set_rng_state(last['gpu_rng'])
        if last['finished']:
            print('Complete',out,flush=True)
            return
        del last
    (out/'config.json').write_text(json.dumps(info,indent=2)+'\n')
    v_idx=torch.arange(len(valid),device=device).split(bs)
    for ep in range(begin,c['max_epochs']+1):
        start=time.monotonic()
        net.train(); trainloss=[]
        order=torch.randperm(len(src),generator=gen)[:len(src)//bs*bs].to(device).split(bs)
        for idx in order:
            x,y=src.get(idx)
            pred=sc.inverse_transform(net(x))
            yt=net.random_token_dropout_y(y)
            if variant=='full':
                loss=criterion(pred,yt)
            else:
                w=weight.index_select(0,net.dropout_indices)
                l=torch.nn.functional.huber_loss(pred,yt,reduction='none').mean((0,1))
                loss=(l*w).sum()/w.sum()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if c.get('clip_grad'): torch.nn.utils.clip_grad_norm_(net.parameters(),c['clip_grad'])
            optimizer.step()
            trainloss.append(loss.detach())
        train_loss=float(torch.stack(trainloss).cpu().double().mean())
        net.eval()
        with torch.no_grad():
            losses=[]
            for idx in v_idx:
                x,y=valid.get(idx)
                pred=sc.inverse_transform(net(x))
                losses.append(criterion(pred,y))
            val_loss=float(torch.stack(losses).cpu().double().mean())
        if not np.isfinite(val_loss+train_loss): raise RuntimeError('Nonfinite loss')
        lr=optimizer.param_groups[0]['lr']
        scheduler.step()
        if val_loss<best:
            best=val_loss; best_ep=ep
            atomic_save(dict(info=info,epoch=ep,val=val_loss,model=net.state_dict()),out/'best.pt')
        finished=ep-best_ep>=c['early_stop'] or ep==c['max_epochs']
        line=dict(epoch=ep,lr=lr,train_huber=train_loss,val_huber=val_loss,best_epoch=best_ep,
                  seconds=round(time.monotonic()-start,3))
        history.append(line)
        print(time.strftime('%H:%M:%S'),ds,h,variant,'ep',ep,'train %.5f val %.5f best %d %.1fs'%(train_loss,val_loss,best_ep,line['seconds']),flush=True)
        with (out/'epochs.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(line));w.writeheader();w.writerows(history)
        gpu_rng=torch.cuda.get_rng_state()
        atomic_save(dict(info=info,epoch=ep,best=best,best_epoch=best_ep,model=net.state_dict(),
                         optimizer=optimizer.state_dict(),scheduler=scheduler.state_dict(),shuffle_rng=gen.get_state(),
                         cpu_rng=torch.get_rng_state(),gpu_rng=gpu_rng,history=history,finished=finished),out/'last.pt')
        if finished:break
    print('Selected',out,best_ep,best,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--data',type=Path,default=ROOT)
    p.add_argument('--out',type=Path,default=HOME/'runs')
    p.add_argument('--device',choices=['cuda'],default='cuda')
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--datasets',nargs='+',default=['PEMS08','PEMS04'])
    p.add_argument('--horizons',nargs='+',type=int,default=[24])
    p.add_argument('--variant',choices=['full','unique','no_strict'],default='full')
    args=p.parse_args()
    torch.set_num_threads(2)
    for h in args.horizons:
        for d in args.datasets:
            train(d,h,args.out,args.device,args.seed,args.data,variant=args.variant)

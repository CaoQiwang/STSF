"""Re-score a frozen VisiFold on matched targets. Source interventions never change queries."""
from server_guard import server_only, training_device
if __name__ == "__main__":
    server_only()
import argparse, csv, json, math, time
from pathlib import Path
import numpy as np
import torch
from vendor.lib.metrics import RMSE_MAE_MAPE
from vendor.lib.utils import StandardScaler
from vendor.model.VisiFold import VisiFold
from run import HOME, ROOT, WEEK, Batches, load_data

def save_csv(path,rows):
    with path.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def interventions(flag,multiplicity,seed=2026,reps=5):
    n=len(flag)
    remove=np.broadcast_to(flag,(n,n)).copy()
    np.fill_diagonal(remove,False)
    yield 'drop_strict',('mask',~remove)
    yield 'downweight',('bias',-np.log(multiplicity.astype(np.float32)))
    # The comparison query must NEVER disappear as a source for itself.
    rng=np.random.default_rng(seed)
    u=np.flatnonzero(~flag)
    for rep in range(reps):
        take=rng.permutation(u)
        chosen=take[:flag.sum()]
        spare=take[flag.sum()]
        drop=np.zeros((n,n),dtype=bool)
        drop[:,chosen]=True
        drop[chosen,chosen]=False
        drop[chosen,spare]=True
        assert np.all(drop.sum(1)==flag.sum()) and not drop.diagonal().any()
        assert not drop[:,flag].any()
        yield f'random_{rep+1}',('mask',~drop)

def hook_for(layer,action,device):
    kind,array=action
    if kind=='mask':
        key='mask'
        tensor=torch.tensor(array.copy(),dtype=torch.bool,device=device)[None,None,:,:]
    elif kind=='bias':
        # Upstream multiplies (QK^T+edge_emb) by scale before softmax.
        key='edge_emb'
        tensor=torch.tensor(array.copy(),device=device,dtype=torch.float32)[None,:]/layer.attn.scale
    else: raise ValueError(kind)
    def apply(mod,args,kw):
        return args,dict(kw,**{key:tensor})
    return layer.attn.register_forward_pre_hook(apply,with_kwargs=True)

@torch.no_grad()
def predict(net,bs,scaler,device,indices,action=None):
    hooks=[]
    if action:
        for layer in net.attn_layers_s:
            hooks.append(hook_for(layer,action,device))
    buf=np.empty((len(bs),bs.h,bs.y.shape[1]),dtype=np.float32)
    start=0
    try:
        for i in indices:
            x,_=bs.get(i)
            y=scaler.inverse_transform(net(x))
            buf[start:start+len(i)]=y.cpu().numpy()
            start+=len(i)
    finally:
        for z in hooks: z.remove()
    assert start==len(buf) and np.isfinite(buf).all()
    return buf

def ratio(a,b):
    return float(a)/float(b) if b>0 else float('nan')

def stats(y,p,groups,keep_zero=False):
    # Sum in float64. Original API scores are independently re-evaluated as a check.
    valid=(y!=0) if not keep_zero else np.ones_like(y,dtype=bool)
    e=np.abs(p-y)
    rel=np.divide(e,y,out=np.zeros_like(e),where=y!=0)
    base=[v.sum(axis=(0,1),dtype=np.float64) for v in (valid,e*valid,(e*e)*valid,rel)]
    answer={}
    for key,w in groups.items():
        den,ab,sq,rat=[a@w for a in base]
        answer[key]=dict(n_nodes=int((w>0).sum()),valid_weight=float(den),MAE=ratio(ab,den),
                         RMSE=math.sqrt(ratio(sq,den)),MAPE=ratio(100*rat,den) if not keep_zero else '')
    return answer

def scores(y,p,flag,counts,method,info):
    ref={'all':np.ones(len(flag)),'strict':flag,'others':~flag,'trajectory':1./counts}
    masked=stats(y,p,ref)
    incl=stats(y,p,ref,True)
    rows=[]
    for k,v in masked.items():
        rows.append(dict(**info,method=method,group=k,**v,MAE_with_zero=incl[k]['MAE'],RMSE_with_zero=incl[k]['RMSE']))
    a=masked['all']
    assert abs(a['MAE']-sum(masked[q]['MAE']*masked[q]['valid_weight'] for q in ['strict','others'])/a['valid_weight'])<1e-7
    return rows

def block_and_step(y,p,ref,flag,method,info,first):
    valid=y!=0
    starts=np.arange(len(y))[:,None]+np.arange(y.shape[1])
    blocks=starts//288
    num_blocks=int(blocks.max())+1
    e=np.abs(p-y); base=np.abs(ref-y)
    score=e*valid
    diff=(e-base)*valid
    drift=np.abs(p-ref)*valid
    out=[]; steps=[]
    for k,ix in [('all',np.ones(len(flag),bool)),('strict',flag),('others',~flag)]:
        vals=[np.sum(z,axis=2,where=ix[None,None,:],dtype=np.float64) for z in (valid,score,diff,drift)]
        byday=[np.bincount(blocks.ravel(),v.ravel(),minlength=num_blocks) for v in vals]
        for j,(den,ae,de,da) in enumerate(zip(*byday)):
            out.append(dict(**info,method=method,group=k,block=j,start_inclusive=first+288*j,
                  end_exclusive=first+min(288*(j+1),int(starts.max())+1),full=int(288*(j+1)<=starts.max()+1),
                  n=int(den),MAE=ratio(ae,den),dMAE=ratio(de,den),mean_abs_shift=ratio(da,den)))
        for j,(den,ae,de,da) in enumerate(zip(*(v.sum(0) for v in vals))):
            steps.append(dict(**info,method=method,group=k,h=j+1,n=int(den),MAE=ratio(ae,den),
                              dMAE=ratio(de,den),mean_abs_shift=ratio(da,den)))
    return out,steps

def contextual(y,ref,week,orig,start,h,flag,info):
    ts=np.arange(start-h,start+len(y)+h-1)
    exact=(orig[ts]==orig[ts-WEEK]).all(2)
    ok=np.lib.stride_tricks.sliding_window_view(exact,h,axis=0).all(-1)
    hist=ok[:len(y)]
    future=ok[h:h+len(y)]
    assert np.all((y==week).all(1)[future])
    rows=[]
    for key,sel in [('all',np.ones_like(hist)),('others',np.broadcast_to(~flag,hist.shape)),
                    ('strict',np.broadcast_to(flag,hist.shape))]:
        for part,q in [('past_match',hist),('past_other',~hist),('future_match',future),('future_other',~future)]:
            mask=sel&q
            take=mask[:,None,:]&(y!=0)
            n=take.sum()
            rows.append(dict(**info,group=key,condition=part,windows=int(mask.sum()),total_windows=int(sel.sum()),
                valid_labels=int(n),MAE=ratio(np.abs(ref-y).sum(dtype=np.float64,where=take),n),
                week_MAE=ratio(np.abs(week-y).sum(dtype=np.float64,where=take),n)))
    return rows

def evaluate(path,root,device,split='test',arm=True,dest=None,require_done=True):
    training_device(device)
    run=Path(path)
    obj=torch.load(run/'best.pt',map_location='cpu',weights_only=True)
    meta=obj['info']
    if require_done:
        check=torch.load(run/'last.pt',map_location='cpu',weights_only=True)
        assert check['finished'] and check['best_epoch']==obj['epoch']
        del check
    ds=meta['dataset'];h=meta['steps']
    x,cuts,flag,group,counts=load_data(ds,root)
    _,a,b,n=cuts
    assert meta['strict']==np.flatnonzero(flag).tolist()
    lo,hi={'valid':(a,b),'test':(b,n)}[split]
    f=lo+h
    mult=counts[group]
    sc=StandardScaler(meta['train_mean'],meta['train_sd'])
    bs=Batches(x[lo:hi],h,sc,device)
    idx=torch.arange(len(bs),device=device).split(16)
    net=VisiFold(**meta['config']['model_args'])
    net.load_state_dict(obj['model'],strict=True)
    net=net.to(device).eval()
    y=np.lib.stride_tricks.sliding_window_view(x[f:hi,:,0],h,axis=0).transpose(0,2,1).copy()
    week=np.lib.stride_tricks.sliding_window_view(x[f-WEEK:hi-WEEK,:,0],h,axis=0).transpose(0,2,1).copy()
    assert len(y)==len(bs)
    for j in (0,len(y)//2,len(y)-1):
        assert np.array_equal(bs.get(torch.tensor([j],device=device))[1][0].cpu().numpy(),y[j])
    info=dict(dataset=ds,split=split,train=meta['variant'],seed=meta['seed'],steps=h,best_epoch=obj['epoch'])
    folder=(run if dest is None else Path(dest)/run.name)/split
    folder.mkdir(parents=True,exist_ok=True)
    ref=predict(net,bs,sc,device,idx)
    test_api=RMSE_MAE_MAPE(torch.from_numpy(y),torch.from_numpy(ref))
    summary=[]; steps=[]; days=[]
    def report(method,pred):
        s=scores(y,pred,flag,mult,method,info)
        if method=='model':
            v=s[0]
            assert np.allclose(test_api,[v['RMSE'],v['MAE'],v['MAPE']],rtol=1.e-5)
        day,step=block_and_step(y,pred,ref,flag,method,info,f)
        for row in s:
            g=row['group']
            filt=[one for one in day if one['group']==g]
            row['mean_abs_shift']=sum(r['mean_abs_shift']*r['n'] for r in filt)/sum(r['n'] for r in filt) if filt else ''
        summary.extend(s);steps.extend(step);days.extend(day)
        print(time.strftime('%H:%M:%S'),ds,meta['variant'],split,method,
              'MAE', ' '.join('%.5f'%q['MAE'] for q in s),flush=True)
    report('model',ref)
    report('lag_week',week)
    # Only use the last TRAINING cycle, by calendar phase. Never look up test labels.
    table=x[a-WEEK:a,:,0]
    mixed=ref.copy()
    phase=(f+np.arange(len(y))[:,None]+np.arange(h)-a)%WEEK
    mixed[:,:,flag]=table[:,flag][phase]
    assert np.array_equal(mixed[:,:,~flag],ref[:,:,~flag])
    report('strict_lookup',mixed)
    del mixed
    with np.load(Path(root)/ds/(ds+'.npz'),allow_pickle=False) as source:
        contexts=contextual(y,ref,week,source['data'],f,h,flag,info)
    save_csv(folder/'contexts.csv',contexts)
    n_good=(y!=0).sum((0,1))
    ae=(np.abs(ref-y)*(y!=0)).sum((0,1),dtype=np.float64)
    wk=(np.abs(week-y)*(y!=0)).sum((0,1),dtype=np.float64)
    save_csv(folder/'stations.csv',[dict(**info,node=j,strict=int(flag[j]),cluster=int(group[j]),multiplicity=int(mult[j]),
                    n=int(n_good[j]),MAE=ratio(ae[j],n_good[j]),week_MAE=ratio(wk[j],n_good[j])) for j in range(len(flag))])
    save_csv(folder/'api.csv',[dict(**info,RMSE=test_api[0],MAE=test_api[1],MAPE=test_api[2],windows=len(y))])
    del week
    if arm:
        for name,action in interventions(flag,mult):
            p=predict(net,bs,sc,device,idx,action)
            report(name,p)
            del p
    save_csv(folder/'metrics.csv',summary)
    save_csv(folder/'horizons.csv',steps)
    save_csv(folder/'blocks.csv',days)
    return summary

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('paths',type=Path,nargs='+')
    parser.add_argument('--data',type=Path,default=ROOT)
    parser.add_argument('--device',choices=['cuda'],default='cuda')
    parser.add_argument('--split',choices=['valid','test'],default='test')
    parser.add_argument('--dest',type=Path)
    parser.add_argument('--skip-interventions',action='store_true')
    args=parser.parse_args()
    torch.set_num_threads(3)
    for p in args.paths:
        evaluate(p,args.data,args.device,args.split,not args.skip_interventions,args.dest)

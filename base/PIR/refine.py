"""Jointly fine-tune the selected STSF backbone and PIR with the reference auxiliary loss."""
import math
import os
import sys
import time
from protocol import b, read, H, BACK, HERE, OUT, configure, clean, audit, torch, np, st
from model import Archive, PIR, settings, verify_retrieval
from torch.nn import functional as F


@torch.no_grad()
def evaluate(net, d, loader, cache, output=False):
    net.eval()
    vals=[]
    predictions=[]
    for i in torch.arange(len(loader),device='cuda').split(16):
        x,y=loader.get(i)
        p,_=net.predict(x,cache.get(i))
        p=p.float()*d.sd+d.mu
        assert p.shape==y.shape
        vals.append(F.huber_loss(p,y))
        if output:
            predictions.append(p)
    v=torch.stack(vals).double().mean().item()
    assert math.isfinite(v)
    return v,torch.cat(predictions).cpu().numpy() if output else None


def paired(folder,d,y0,y1):
    # Preserve sufficient statistics for paired uncertainty and per-station checks.
    target=d.labels(2)
    assert target.shape==y0.shape==y1.shape
    mask=target!=0
    e0=np.where(mask,np.abs(y0-target),0.)
    e1=np.where(mask,np.abs(y1-target),0.)
    n=len(target)
    rows=[]
    for group,cols in [('all',np.ones(d.n,bool)),('others',~d.r),('strict',d.r)]:
        counts=mask[:,:,cols].sum(axis=2)
        left=e0[:,:,cols].sum(axis=2,dtype='float64')
        right=e1[:,:,cols].sum(axis=2,dtype='float64')
        # Block by *target* time, keeping all overlapping forecasts for a target together.
        times=np.arange(n)[:,None]+H+np.arange(H)[None,:]
        for block in range(int(times.max()//288)+1):
            sel=times//288==block
            rows.append(dict(group=group,block=block,count=int(counts[sel].sum()),
                             base_ae=float(left[sel].sum()),pir_ae=float(right[sel].sum())))
    b.csv_out(folder/'blocks.csv',rows)
    base=e0.sum(axis=(0,1),dtype='float64')
    pir=e1.sum(axis=(0,1),dtype='float64')
    cnt=mask.sum(axis=(0,1))
    b.csv_out(folder/'sensors.csv',[dict(sensor=i,strict=int(d.r[i]),count=int(cnt[i]),
        base_ae=float(base[i]),pir_ae=float(pir[i])) for i in range(d.n)])


def run(ds,name):
    folder=configure(ds,name,'pir')
    folder.mkdir(exist_ok=True,parents=True)
    source=BACK/'runs'/f'{ds}_96_{name}_42'
    assert read(source/'audit.json')['status']=='pass'
    if (folder/'audit.json').exists():
        clean(source,['best.pt'])
        clean(folder,['best.pt','last.pt'])
        return
    t0=time.monotonic()
    d=b.Protocol(ds,H)
    base=read(source/'result.json')
    selected=read(source/'selected.json')
    ck=torch.load(source/'best.pt',map_location='cpu',weights_only=True)
    assert ck['epoch']==selected['best_epoch']==base['best_epoch'] and ck['val']==selected['val_huber']
    assert ck['meta']==read(source/'config.json')
    tr,va=(d.batches(i,'cuda') for i in (0,1))
    net=PIR(d,name,ck['model'])
    assert sum(p.numel() for p in net.model.parameters())==base['parameters']
    params=[p for p in net.parameters() if p.requires_grad]
    npar=sum(p.numel() for p in params)
    variant=name+'+PIR'
    batch=ck['meta']['config']['batch']
    recipe=dict(**settings(ds),batch=batch,epochs=10,patience=3,lr=1e-4,lr_schedule='type1',
                objective='train-z MSE + L1 of estimated vs detached channel MSE',
                joint=True,clip=5,train_min_distance=192)
    meta=dict(**d.info(variant),params=npar,source=str(source.relative_to(b.ROOT)),
        source_epoch=ck['epoch'],config=recipe,selection='validation raw Huber, delta=1, first minimum',
        validation_batch=16,device=os.environ['CUDA_VISIBLE_DEVICES'],hostname=os.uname().nodename,
        revision=read(HERE/'upstream/SOURCE.json')['commit'])
    b.write(folder/'config.json',meta)
    bank=Archive(tr,recipe['use_norm'])
    retrieval={}
    for data,split in [(tr,'train'),(va,'valid')]:
        retrieval[split+'_ref_max_error']=verify_retrieval(net,bank,data,split=='train')
    tc,retrieval['train']=bank.cache(tr,'train')
    vc,retrieval['valid']=bank.cache(va,'valid')
    b.write(folder/'archive.json',retrieval)
    opt=torch.optim.Adam(params,lr=recipe['lr'],fused=True)
    order=torch.Generator().manual_seed(b.SEED+1024)
    best,be,curve=math.inf,0,[]
    if (folder/'last.pt').is_file():
        r=torch.load(folder/'last.pt',map_location='cpu',weights_only=True)
        assert r['meta']==meta
        net.load_state_dict(r['model'])
        opt.load_state_dict(r['opt'])
        order.set_state(r['order'])
        torch.set_rng_state(r['cpu'])
        torch.cuda.set_rng_state(r['cuda'])
        curve,best,be=r['curve'],r['best'],r['be']
        del r
    b.log('JOINT PIR',ds,name,'params',npar,'source epoch',ck['epoch'],'resume',len(curve))
    for ep in range(len(curve)+1,recipe['epochs']+1):
        if be and len(curve)-be>=recipe['patience']:
            break
        b.check()
        tick=time.monotonic()
        net.train()
        lr=recipe['lr']*0.5**max(ep-2,0)
        for pg in opt.param_groups:
            pg['lr']=lr
        ids=torch.randperm(len(tr),generator=order)[:len(tr)//batch*batch].cuda()
        losses=[]
        for i in ids.split(batch):
            opt.zero_grad(set_to_none=True)
            x,y=tr.get(i)
            y=(y-d.mu)/d.sd
            pred,(intermediate,q)=net.predict(x,tc.get(i))
            target=(intermediate.detach()-y).square().mean(1).unsqueeze(-1)
            assert target.shape==q.shape and pred.shape==y.shape
            mse=F.mse_loss(pred,y)
            aux=F.l1_loss(q,target)
            loss=mse+aux
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params,recipe['clip'])
            opt.step()
            losses.append(torch.stack((mse.detach(),aux.detach())))
        av=torch.stack(losses).double().mean(0).tolist()
        assert all(map(math.isfinite,av))
        value,_=evaluate(net,d,va,vc)
        if value<best:
            best,be=value,ep
            b.atomic_save(dict(model=net.state_dict(),epoch=ep,val=best),folder/'best.pt')
        sec=round(time.monotonic()-tick,3)
        curve.append(dict(epoch=ep,mse=av[0],quality=av[1],lr=lr,val_huber=value,
                          best_epoch=be,seconds=sec))
        b.atomic_save(dict(model=net.state_dict(),opt=opt.state_dict(),cpu=torch.get_rng_state(),
            cuda=torch.cuda.get_rng_state(),order=order.get_state(),meta=meta,curve=curve,best=best,
            be=be),folder/'last.pt')
        b.csv_out(folder/'epochs.csv',curve)
        b.log('PIR',ds,name,ep,'val',round(value,5),'best',be,'seconds',sec)
    b.check()
    b.csv_out(folder/'epochs.csv',curve)
    obj=torch.load(folder/'best.pt',map_location='cpu',weights_only=True)
    assert obj['val']==best and obj['epoch']==be==min(curve,key=lambda x:x['val_huber'])['epoch']
    net.load_state_dict(obj['model'])
    diff=sum((v.cpu()-ck['model'][k]).abs().sum().item() for k,v in net.model.backbone.named_parameters())
    assert diff>0
    value,_=evaluate(net,d,va,vc)
    assert abs(value-best)<.005
    b.write(folder/'selected.json',dict(best_epoch=be,epochs=len(curve),val_huber=best,
            reloaded_val=value,backbone_abs_change=diff))
    del tc,vc
    b.check()
    test=d.batches(2,'cuda')
    test_cache,retrieval['test']=bank.cache(test,'test')
    b.write(folder/'archive.json',retrieval)
    _,p=evaluate(net,d,test,test_cache,True)
    result=d.score(variant,p,be,best,time.monotonic()-t0,npar)
    net.model.backbone.load_state_dict(ck['model'])
    torch.backends.cuda.matmul.allow_tf32=(name=='STAEformer')
    _,pred0=st.evaluate(net.model.backbone,name,d,test,True)
    paired(folder,d,pred0,p)
    checks=audit.audit(result)
    for r,s in zip(b.read(source/'metrics.csv'),b.read(folder/'metrics.csv'),strict=True):
        assert (r['group'],r['valid_weight'],r['n_nodes'])==(s['group'],s['valid_weight'],s['n_nodes'])
    for col,field in [('all','MAE'),('strict','R'),('others','U')]:
        rows=[r for r in b.read(folder/'blocks.csv') if r['group']==col]
        cnt=sum(int(r['count']) for r in rows)
        for method,record in [('base_ae',base),('pir_ae',result)]:
            err=sum(float(r[method]) for r in rows)/cnt
            assert abs(err-record[field])<.001,(field,method,err,record[field])
    checks.update(matched_groups=True,joint=True,static_train_archive=True,paired_replay=True)
    b.write(folder/'audit.json',checks)
    clean(source,['best.pt'])
    clean(folder,['best.pt','last.pt'])
    b.log('PIR COMPLETE',ds,name,checks)


if __name__=='__main__':
    run(*sys.argv[1:])

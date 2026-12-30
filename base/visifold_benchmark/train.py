"""Run one neural job. Validation selects a checkpoint before the first test batch is read."""
from shared import *
import argparse,random,math
from torch import nn

def setup(d,m):
    h=d.h
    if m=='VisiFold':
        if h!=96:
            raise ValueError('Only 96-step VisiFold is scheduled. Keep the existing 24/48 experiments.')
        from run import config
        from vendor.model.VisiFold import VisiFold
        # No upstream 96-step preset. Keep the district's resolved 48-step recipe.
        recipe=config(d.ds,48)
        args=dict(recipe['model_args'],in_steps=h,out_steps=h)
        assert args['num_nodes']==d.n and recipe['batch_size']==16
        return VisiFold(**args),dict(
            source_preset=f'{d.ds}-48',model_args=args,variant='full',
            lr=recipe['lr'],wd=recipe.get('weight_decay',0.),eps=recipe.get('eps',1e-8),
            batch=recipe['batch_size'],amp=False,epochs=recipe['max_epochs'],
            patience=recipe['early_stop'],milestones=recipe['milestones'],
            gamma=recipe.get('lr_decay_rate',.1),clip=recipe.get('clip_grad'))
    if m in ('LSTM','GRU'):
        from LSTM.model import LSTM
        from GRU.model import GRU
        cls=LSTM if m=='LSTM' else GRU
        return cls(h),dict(hidden=64,layers=1,input='flow, cyclic TOD and DOW',lr=.002,batch=64,wd=0.,amp=False)
    from graph_models import graph_model
    return graph_model(d,m)

def forward(model,m,x,y=None,seen=0):
    if m=='DCRNN':
        return model(x,y,seen)
    return model(x)

def training_targets(net,m,y):
    # VisiFold randomly keeps a subset of stations during training only.
    return net.random_token_dropout_y(y) if m=='VisiFold' else y

@torch.inference_mode()
def evaluate(net,m,d,data,output=False):
    net.eval();losses=[];preds=[]
    for idx in torch.arange(len(data),device='cuda').split(16):
        x,y=data.get(idx)
        # Inference stays in float32, including validation for checkpoint selection.
        p=forward(net,m,x)
        p=p.float()*d.sd+d.mu
        assert p.shape==y.shape
        losses.append(nn.functional.huber_loss(p,y))
        if output:preds.append(p)
    value=torch.stack(losses).double().mean().item()
    if not math.isfinite(value):raise FloatingPointError('invalid validation output')
    return value,(torch.cat(preds).cpu().numpy() if output else None)

def run(ds,h,m,smoke=False):
    training_device('cuda')
    assert os.environ['CUDA_VISIBLE_DEVICES']=='1'
    assert os.environ['TZ']=='Asia/Shanghai'
    folder=runpath(ds,h,m)
    if (folder/'result.json').exists() and not smoke:
        log('SKIP completed',ds,h,m);return
    check()
    tic=time.monotonic();torch.manual_seed(SEED);random.seed(SEED);np.random.seed(SEED)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=(m!='VisiFold')
    d=Protocol(ds,h)
    train=d.batches(0,'cuda');val=d.batches(1,'cuda')
    net,cfg=setup(d,m);net=net.cuda()
    npar=sum(p.numel() for p in net.parameters() if p.requires_grad)
    bs=cfg['batch'];amp=cfg['amp']
    if m=='VisiFold':
        opt=torch.optim.Adam(net.parameters(),lr=cfg['lr'],weight_decay=cfg['wd'],
                             eps=cfg['eps'],foreach=False)
    else:
        cfg.update(epochs=60,patience=10,milestones=[25,42],gamma=.3,clip=5.)
        opt=torch.optim.Adam(net.parameters(),lr=cfg['lr'],weight_decay=cfg['wd'],fused=True)
    sched=torch.optim.lr_scheduler.MultiStepLR(opt,cfg['milestones'],gamma=cfg['gamma'])
    if smoke:
        net.train()
        # Small, disposable training batch plus holdout, never save parameters or inspect the test split.
        i=torch.arange(bs,device='cuda')
        x,y=train.get(i)
        with torch.autocast('cuda',dtype=torch.bfloat16,enabled=amp):
            z=forward(net,m,x,(y-d.mu)/d.sd,0)
        y=training_targets(net,m,y)
        assert z.shape==y.shape and torch.isfinite(z).all()
        loss=nn.functional.huber_loss(z.float()*d.sd+d.mu,y)
        opt.zero_grad(set_to_none=True);loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),5.,error_if_nonfinite=True)
        opt.step();net.eval()
        with torch.no_grad():
            for size in [16,1]:
                x,y=val.get(i[:size])
                z=forward(net,m,x)
                assert z.shape==y.shape and torch.isfinite(z).all()
        log('SMOKE PASS',m,ds,h,npar,'peak_GiB',round(torch.cuda.max_memory_allocated()/2**30,2))
        return
    folder.mkdir(parents=True,exist_ok=True)
    if m in MODELS[3:]:cfg["validation_test_dtype"]="float32"
    meta=dict(**d.info(m),config=cfg,params=npar,gpu=torch.cuda.get_device_name(),device='cuda:1',validation_batch=16,
              loss='raw Huber, delta=1, includes zero',selection='mean validation batch Huber, patience 10')
    gen=torch.Generator().manual_seed(SEED+1024)
    curve=[];best=float('inf');be=0;seen=0;elapsed=0.
    if (folder/'last.pt').exists():
        ck=torch.load(folder/'last.pt',map_location='cpu',weights_only=True)
        assert ck['meta']==meta
        net.load_state_dict(ck['model']);opt.load_state_dict(ck['opt']);sched.load_state_dict(ck['sched'])
        gen.set_state(ck['order']);torch.set_rng_state(ck['cpu']);torch.cuda.set_rng_state(ck['cuda'])
        curve=ck['curve'];best=ck['best'];be=ck['be'];seen=ck['seen'];elapsed=ck['elapsed']
        del ck
    write(folder/'config.json',meta)
    from report import generate
    generate()
    log('START',ds,h,m,d.windows,cfg,npar,'resume',len(curve))
    for ep in range(len(curve)+1,cfg['epochs']+1):
        if be and len(curve)-be>=cfg['patience']:break
        check()
        start=time.monotonic();net.train()
        order=torch.randperm(len(train),generator=gen)[:len(train)//bs*bs].cuda()
        losses=[]
        for idx in order.split(bs):
            x,y=train.get(idx)
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16,enabled=amp):
                z=forward(net,m,x,(y-d.mu)/d.sd if m=='DCRNN' else None,seen)
            p=z.float()*d.sd+d.mu
            y=training_targets(net,m,y)
            assert p.shape==y.shape
            loss=nn.functional.huber_loss(p,y)
            loss.backward()
            if cfg['clip']:
                torch.nn.utils.clip_grad_norm_(net.parameters(),cfg['clip'])
            opt.step();seen+=1;losses.append(loss.detach())
        trainloss=torch.stack(losses).double().mean().item()
        value,_=evaluate(net,m,d,val)
        if not math.isfinite(trainloss):raise FloatingPointError('invalid train loss')
        lr=opt.param_groups[0]['lr'];sched.step()
        if value<best:
            best=value;be=ep
            atomic_save(dict(meta=meta,model=net.state_dict(),epoch=ep,val=value),folder/'best.pt')
        sec=time.monotonic()-start
        curve.append(dict(epoch=ep,train_huber=trainloss,val_huber=value,best_epoch=be,lr=lr,seconds=sec))
        state=dict(meta=meta,model=net.state_dict(),opt=opt.state_dict(),sched=sched.state_dict(),
            order=gen.get_state(),cpu=torch.get_rng_state(),cuda=torch.cuda.get_rng_state(),seen=seen,
            curve=curve,best=best,be=be,elapsed=elapsed+time.monotonic()-tic)
        atomic_save(state,folder/'last.pt')
        csv_out(folder/'epochs.csv',curve)
        log(ds,h,m,ep,'val',round(value,5),'best',be,'seconds',round(sec,2))
        if ep-be>=cfg['patience']:break
    check()
    obj=torch.load(folder/'best.pt',map_location='cpu',weights_only=True)
    assert obj['epoch']==be==min(curve,key=lambda a:a['val_huber'])['epoch']
    net.load_state_dict(obj['model'])
    v,_=evaluate(net,m,d,val)
    if abs(v-best)>.005:raise RuntimeError(('Validation reload mismatch',best,v))
    write(folder/'selected.json',dict(best_epoch=be,val_huber=best,reloaded_val=v,epochs=len(curve)))
    check()
    _,p=evaluate(net,m,d,d.batches(2,'cuda'),True)
    d.score(m,p,be,best,elapsed+time.monotonic()-tic,npar)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('ds',choices=DATASETS);parser.add_argument('h',type=int,choices=HORIZONS)
    parser.add_argument('model',choices=MODELS[1:]+('VisiFold',))
    parser.add_argument('--smoke',action='store_true')
    a=parser.parse_args()
    prepare()
    if not a.smoke and (OUT/"control/preflight.request").is_file():
        from preflight import preflight
        preflight()
    run(a.ds,a.h,a.model,a.smoke)

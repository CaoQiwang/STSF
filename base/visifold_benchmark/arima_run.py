from shared import *
from ARIMA.model import fit,predict,css
import scipy
from scipy.optimize import check_grad
from scipy.signal import lfilter

def prediction(proto,split,params):
    data=proto.batches(split,'cpu')
    pred=[];loss=[]
    for idx in torch.arange(len(data)).split(16):
        x,y=data.get(idx)
        p=predict(x[...,0].numpy(),params,proto.h)
        p=p*proto.sd+proto.mu
        pred.append(p)
        loss.append(torch.nn.functional.huber_loss(torch.from_numpy(p),y))
    return np.concatenate(pred),torch.stack(loss).double().mean().item()

def one(ds,h):
    check();t=time.monotonic()
    path=runpath(ds,h,'ARIMA');path.mkdir(exist_ok=True,parents=True)
    if (path/'result.json').exists():return
    d=Protocol(ds,h);d.batches(0,'cpu')
    write(path/'config.json',dict(**d.info('ARIMA'),order=[1,1,1],drift=False,solver='conditional least squares',scipy=scipy.__version__))
    z=(d.x[:d.cuts[1],:,0]-d.mu)/d.sd
    assert check_grad(lambda q:css(q,np.diff(z[:100,0].astype(float)))[0],lambda q:css(q,np.diff(z[:100,0].astype(float)))[1],np.array([.22,-.55]))<1e-5
    cache=OUT/'runs'/f'{ds}_arima111_train.npy'
    if not cache.exists():
        theta=fit(z)
        tmp=cache.with_suffix('.tmp')
        with tmp.open('wb') as fp:np.save(fp,theta)
        os.replace(tmp,cache)
    params=np.load(cache,allow_pickle=False)
    assert params.shape==(d.n,2) and np.isfinite(params).all()
    np.save(path/'parameters.npy',params)
    # Independent recurrence check from a training window.
    example=z[:h];phi,b=params.T
    e=np.diff(example.astype(float),axis=0)
    res=np.array([lfilter([1,-p],[1,q],x)[-1] for x,p,q in zip(e.T,phi,b)])
    last=example[-1].astype(float);inc=e[-1];seq=[]
    for _ in range(h):
        inc=phi*inc+b*res;res=np.zeros_like(res);last=last+inc;seq.append(last)
    assert np.allclose(predict(example[None],params,h)[0],seq,rtol=1e-5,atol=1e-5)
    _,val=prediction(d,1,params)
    write(path/'selected.json',dict(order=[1,1,1],validation_huber=val))
    check()
    p,_=prediction(d,2,np.load(path/'parameters.npy'))
    d.score('ARIMA',p,0,val,time.monotonic()-t,len(params)*2)

if __name__=='__main__':
    prepare();torch.set_num_threads(2)
    import fcntl
    with (OUT/'control'/'serial.lock').open('w') as lk:
        fcntl.flock(lk,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for h in HORIZONS:
            for ds in DATASETS:
                log('FIT',ds,h,'ARIMA')
                one(ds,h)
        (OUT/'control/ARIMA.done').write_text(datetime.datetime.now().isoformat())

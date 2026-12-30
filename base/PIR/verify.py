"""Reference and gradient checks on train/validation windows only. No saved parameters."""
from protocol import b, OUT, H, configure, torch
from model import Archive, PIR, settings, verify_retrieval
import sys


def run(ds,model):
    configure(ds,model,'pir')
    d=b.Protocol(ds,H)
    train=d.batches(0,'cuda')
    valid=d.batches(1,'cuda')
    net=PIR(d,model)
    bank=Archive(train,settings(ds)['use_norm'])
    result=dict(dataset=ds,model=model)
    for split,loader in [('train',train),('valid',valid)]:
        result[split+'_max_error']=verify_retrieval(net,bank,loader,split=='train')
    net.train()
    idx=torch.tensor([1,780,len(train)-1],device='cuda')
    x,y=train.get(idx)
    z,s,ids=bank.search(x[...,0],idx)
    assert (bank.starts[ids]-idx[None,:,None]).abs().min()>=2*H
    out,(base,q)=net.predict(x,(z,s))
    assert out.shape==base.shape==y.shape and q.shape==(len(idx),d.n,1)
    loss=out.square().mean()+q.mean()
    loss.backward()
    for part in (net.model,net.refiner,net.quality_estimator):
        norm=torch.nn.utils.clip_grad_norm_(part.parameters(),5.,error_if_nonfinite=True)
        assert norm.item()>0
    result.update(status='pass',gradients=['backbone','local','quality'])
    b.write(OUT/'control'/f'{ds}_{model}.verify.json',result)
    b.log("CHECK",result)


if __name__=='__main__':
    run(*sys.argv[1:])

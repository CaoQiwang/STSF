"""Small end-to-end assertions. No training or test model selection."""
from server_guard import server_only
if __name__ == "__main__":
    server_only()
import argparse, json, math, numpy as np, torch
from pathlib import Path
from run import load_data,config,VisiFold,ROOT,Batches,IndexDataset
from evaluate import interventions,hook_for,scores,block_and_step,contextual
from vendor.lib.metrics import RMSE_MAE_MAPE

def test(ds,h,root,official=None):
    x,(zero,a,b,n),flag,group,sizes=load_data(ds,root)
    if official:
        with np.load(Path(official)/ds/'data.npz',allow_pickle=False) as f:
            np.testing.assert_array_equal(f['data'].astype(np.float32),x)
    assert (flag.sum(),len(sizes))=={'PEMS04':(22,289),'PEMS08':(29,147)}[ds]
    assert np.all((x[2016:a,:,0]==x[:a-2016,:,0]).all(0)==flag)
    sc=IndexDataset(x[:a],h,h).scaler
    for segment in [x[:a],x[a:b],x[b:]]:
        ref=IndexDataset(segment,h,h,sc)
        new=Batches(segment,h,sc,'cpu')
        for j in (0,len(ref)//2,len(ref)-1):
            xx,yy=ref[j]
            xx1,yy1=new.get(torch.tensor([j]))
            assert torch.equal(xx,xx1[0]) and torch.equal(yy,yy1[0])
    torch.manual_seed(42)
    c=config(ds,h)
    net=VisiFold(**c['model_args'])
    batch=Batches(x[a:b],h,sc,'cpu')
    indices=torch.arange(4)
    xx,yy=batch.get(indices)
    pred=net(xx)
    mask=net.dropout_indices
    assert torch.equal(net.random_token_dropout_y(yy),yy[:,:,mask])
    assert pred.shape==yy[:,:,mask].shape
    net.eval()
    with torch.no_grad():
        manual=net(xx)
        vals=scores(yy.numpy(),manual.numpy(),flag,sizes[group],'model',{})[0]
        np.testing.assert_allclose(RMSE_MAE_MAPE(yy,manual),[vals['RMSE'],vals['MAE'],vals['MAPE']],rtol=1e-5)
        actions=dict(interventions(flag,sizes[group]))
        layer=net.attn_layers_s[0]
        hook=hook_for(layer,actions['drop_strict'],'cpu')
        masked=net(xx)
        hook.remove()
        # For other queries, attention-masking R is equivalent to physically removing R.
        kw=c['model_args'].copy()
        kw['num_nodes']=int((~flag).sum())
        reduced=VisiFold(**kw).eval()
        state=net.state_dict()
        state['node_emb']=state['node_emb'][~flag]
        reduced.load_state_dict(state)
        compact=reduced(xx[:,:,~flag,:])
        torch.testing.assert_close(compact,masked[:,:,~flag],atol=1e-5,rtol=1e-5)
        empty_hook=hook_for(layer,('bias',np.zeros(len(flag),dtype='float32')),'cpu')
        torch.testing.assert_close(net(xx),manual)
        empty_hook.remove()
        for key,(mode,keep) in actions.items():
            if mode=='mask':
                assert (keep[~flag].sum(1)==(~flag).sum()).all() and keep.diagonal().all()
        days,steps=block_and_step(yy.numpy(),manual.numpy(),manual.numpy(),flag,'model',{},a+h)
        assert abs(days[0]['MAE']-vals['MAE'])<1e-6 and len(steps)==3*h
        with np.load(root/ds/(ds+'.npz')) as raw:
            orig=raw['data']
        f=a+h
        lag=torch.from_numpy(x[f-2016:f-2016+len(indices)+h-1,:,0]).unfold(0,h,1).transpose(1,2)
        context=contextual(yy.numpy(),manual.numpy(),lag.numpy(),orig,f,h,flag,{})
        assert len(context)==12
    print(ds,h,'OK',sum(p.numel() for p in net.parameters()),'params; strict',int(flag.sum()),
          'trajectories',len(sizes),'official file compared:',bool(official))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--data',type=Path,default=ROOT)
    p.add_argument('--official',type=Path)
    a=p.parse_args()
    torch.set_num_threads(2)
    for ds in ['PEMS08','PEMS04']:
        for h in (24,36,48):
            test(ds,h,a.data,a.official)

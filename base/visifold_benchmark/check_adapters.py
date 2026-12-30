"""Short server-side unit checks. Synthetic examples, real topology. No fitting or test data."""
from types import SimpleNamespace
import torch
from shared import DATASETS,HORIZONS,MODELS,log
import STDN.model as stdn
from graph_models import graph_model,dc_data,edge_list,DCRNN
from STAEformer.model import AttentionLayer

def synthetic(d,b=1):
    slot=(torch.arange(d.h)-d.h//2)%2016
    x=torch.randn(b,d.h,d.n,3)
    x[...,1]=(slot%288).float()[:,None]/288
    x[...,2]=(slot//288).float()[:,None]
    return x

def check_attention():
    layer=AttentionLayer(152,4)
    x=torch.randn(2,3,17,152)
    q,k,v=[torch.cat(proj(x).split(38,dim=-1),dim=0) for proj in (layer.FC_Q,layer.FC_K,layer.FC_V)]
    classic=(q@k.transpose(-1,-2)/38**.5).softmax(-1)@v
    classic=layer.out_proj(torch.cat(classic.split(len(x),dim=0),dim=-1))
    torch.testing.assert_close(layer(x,x,x),classic,atol=1e-5,rtol=1e-5)
    log('PASS STAEformer attention')

def check_dcrnn(d):
    adj=dc_data._load_edge_graph(edge_list(d),d.n)
    support=dc_data.dual_random_walk_supports(adj)
    torch.manual_seed(42)
    ref=DCRNN(support,horizon=d.h).eval()
    torch.manual_seed(42)
    adapted,_=graph_model(d,'DCRNN')
    x=synthetic(d,2)
    p=adapted.eval()(x)
    q=ref(x[...,:2])[...,0]
    torch.testing.assert_close(p,q,atol=3e-5,rtol=3e-5)
    log('PASS DCRNN original vs packed',d.ds,(p-q).abs().max().item())

@torch.no_grad()
def check_adapters():
    torch.set_num_threads(2)
    torch.manual_seed(42)
    stdn.device=torch.device('cpu')
    check_attention()
    for ds,n in zip(DATASETS,(307,170)):
        check_dcrnn(SimpleNamespace(ds=ds,n=n,h=24))
        for h in HORIZONS:
            d=SimpleNamespace(ds=ds,n=n,h=h)
            x=synthetic(d)
            for name in MODELS[3:]:
                model,cfg=graph_model(d,name)
                model.eval()
                if name=='STDN':
                    slots=(torch.arange(2*h)-h//2)%2016
                    expected=torch.stack((slots//288,slots%288),dim=-1)[None]
                    torch.testing.assert_close(model.calendar(x),expected)
                out=model(x)
                assert out.shape==(1,h,n) and torch.isfinite(out).all(),(name,ds,h)
                log('PASS',name,ds,h,list(out.shape),sum(p.numel() for p in model.parameters()))
                del model
    log('ALL ADAPTER CHECKS PASSED')

if __name__=='__main__':check_adapters()

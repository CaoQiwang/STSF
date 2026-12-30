"""PIR with STSF features, a static training archive and cached per-sensor top-k."""
from types import SimpleNamespace
from protocol import b, torch, H, st, it
from upstream.pir import Model
from torch import nn
from torch.nn import functional as F
import time


def settings(ds):
    return dict(seq_len=H, pred_len=H, retrieval_stride=2, retrieval_num=50,
                refine_layers=1, refine_d_model=128, refine_d_ff=128, n_heads=8,
                dropout=0.1, factor=1, activation='gelu', output_attention=False,
                including_time_features=False, use_norm=(ds=='PEMS08'))


def window_stats(flow):
    return flow.mean(1,keepdim=True), (flow.var(1,unbiased=False,keepdim=True)+1e-5).sqrt()


class Forecast(nn.Module):
    """Keep the input and output units of the exact phase-one checkpoint."""
    def __init__(self, backbone, norm):
        super().__init__()
        self.backbone = backbone
        self.norm = norm

    def forward(self, encoded, features, decoder, marks):
        # Only the backbone is under autocast. No future observation enters the decoder.
        with torch.autocast('cuda',dtype=torch.bfloat16,enabled=self.training):
            prediction = self.backbone(features).float()
        if self.norm:
            mu,sd=window_stats(features[...,0])
            prediction=(prediction-mu)/sd
        return prediction


class PIR(Model):
    def __init__(self, d, name, state=None):
        core = it.build(d.ds,H,name) if name=='iTransformer' else st.setup(d,name)[0].cuda()
        if state is not None:
            core.load_state_dict(state,strict=True)
        cfg = settings(d.ds)
        adapter = Forecast(core,cfg['use_norm'])
        super().__init__(SimpleNamespace(**cfg,enc_in=d.n,backbone=adapter))
        self.time_projection_point.requires_grad_(False)
        self.time_projection_temporal.requires_grad_(False)
        self.cuda()

    def retrieval(self, query, batch):
        # The official 'series' retrieval never depends on learned parameters.
        return batch[0], batch[1], 0

    def predict(self, x, batch):
        return self(x[...,0],x,x[:,:0, :,0],None,index=batch,mode='refine')


class Archive:
    """Static train windows at stride two. Split-local queries always advance by one."""
    @torch.no_grad()
    def __init__(self, train, use_norm):
        self.norm = use_norm
        self.k = 50
        self.starts = torch.arange(0,len(train),2,device='cuda')
        assert len(self.starts)==len(train)//2
        # All windows end inside train. Keys and values use the same train scaler.
        assert int(self.starts[-1])+2*H <= len(train.x)
        times=self.starts[:,None]+train.offset[None,:]
        self.keys=train.x[times,:,0]
        self.values=train.x[times+H,:,0]
        if self.norm:
            mu,sd=window_stats(self.keys)
            self.keys=(self.keys-mu)/sd
            self.values=(self.values-mu)/sd
        self.unit=F.normalize(self.keys.permute(2,0,1),dim=-1)
        self.rows=self.values.permute(2,0,1).contiguous()
        self.channels=torch.arange(self.rows.shape[0],device='cuda')[:,None,None]
        self.source=train

    @torch.no_grad()
    def search(self, flow, starts=None):
        if self.norm:
            mu,sd=window_stats(flow)
            flow=(flow-mu)/sd
        query=F.normalize(flow.permute(2,0,1),dim=-1)
        score=torch.matmul(query,self.unit.transpose(1,2))
        if starts is not None:
            gap=(self.starts[None,:]-starts[:,None]).abs()
            score.masked_fill_((gap<2*H)[None],-100.)
        sims,ids=score.topk(self.k,dim=-1)
        value=self.rows[self.channels,ids]
        y=(value*sims.softmax(-1)[...,None]).sum(2)
        return y.permute(1,2,0),sims.permute(1,0,2),ids

    @torch.no_grad()
    def cache(self, data, split):
        assert split in ('train','valid','test')
        assert (data is self.source)==(split=='train')
        assert not torch.backends.cuda.matmul.allow_tf32
        t=time.monotonic()
        n=len(data)
        shape=(n,H,self.unit.size(0))
        pred=torch.empty(shape,device='cuda')
        sims=torch.empty((n,shape[2],self.k),device='cuda')
        mind=torch.tensor(2**30,device='cuda')
        for idx in torch.arange(n,device='cuda').split(32):
            x=data.x[idx[:,None]+data.offset[None,:],:,0]
            y,s,ids=self.search(x,idx if split=='train' else None)
            if split=='train':
                mind=torch.minimum(mind,(self.starts[ids]-idx[None,:,None]).abs().min())
            pred[idx],sims[idx]=y,s
        assert torch.isfinite(pred).all() and sims.min()>-1.001 and sims.max()<1.001
        if split=='train':
            assert mind.item()>=2*H
        record=dict(queries=n,candidates=len(self.starts),last_end=int(self.starts[-1])+2*H,
                    train_length=len(self.source.x),train_only=True,k=self.k,stride=2,
                    min_start_distance=int(mind) if split=='train' else None,
                    seconds=round(time.monotonic()-t,3))
        b.log('STATIC RETRIEVAL',split,record)
        return Cache(pred,sims),record


class Cache:
    def __init__(self,pred,sims):
        self.pred,self.sims=pred,sims

    def get(self,idx):
        return self.pred[idx],self.sims[idx]


@torch.no_grad()
def verify_retrieval(net, bank, data, is_train):
    """Compare cached path with the authors' on-the-fly forward on real windows."""
    net.eval()
    diffs=[]
    for start in (0,len(data)//2,len(data)-1):
        idx=torch.tensor([start],device='cuda')
        x,_=data.get(idx)
        pred,sims,_=bank.search(x[...,0],idx if is_train else None)
        valid=(bank.starts-start).abs()>=2*H if is_train else torch.ones_like(bank.starts,dtype=torch.bool)
        # Preserve the candidate axis and the official ordering for tied cosine scores.
        # Removing masked columns changes how topk breaks ties on periodic sensors.
        net.keys=bank.keys
        net.value_permute=bank.values.permute(2,0,1)
        def masked_similarity(q,k):
            return Model.cosine_similarity(net,q,k).masked_fill(~valid[None,None,:],-100.)
        net.cosine_similarity=masked_similarity
        net.retrieval=Model.retrieval.__get__(net)
        try:
            ref,aux=net.predict(x,None)
        finally:
            del net.retrieval,net.keys,net.value_permute,net.cosine_similarity
        actual,other=net.predict(x,(pred,sims))
        assert torch.isfinite(ref).all()
        err=float((ref-actual).abs().max())
        assert err<1e-4,(start,err)
        assert torch.allclose(aux[1],other[1],atol=1e-5)
        diffs.append(err)
    return max(diffs)

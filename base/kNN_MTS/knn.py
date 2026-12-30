"""Station-wise kNN-MTS retrieval. Zhang et al., arXiv:2505.11625 Eqs. 2 and 3.
A global index contains one entry per (training origin, station). Values are
raw observations. No query has access to validation or test entries.
"""
import faiss
import numpy as np
import torch

K=50
TEMPS=(.01,.1,1.,10.,100.,1000.)
PROBES=(32,64,128,256)

def read(values,dist,temperature=1.,k=K):
    w=(-dist[:,:k]/temperature).softmax(1)
    return torch.bmm(w[:,None],values[:,:k]).squeeze(1)

def adaptive(dist,alpha=.2):
    return alpha/(alpha+dist[:,:K].mean(1))

def original_scale(queries,keys,indices):
    """Recompute exact squared L2 for retrieved candidates; bounded temporary memory."""
    index=torch.from_numpy(indices)
    q=torch.from_numpy(queries)
    bank=torch.from_numpy(keys)
    pieces=[]
    for start in range(0,len(q),128):
        part=slice(start,start+128)
        v=bank[index[part]]
        d=v.sub_(q[part,None]).square_().sum(-1)
        pieces.append(d)
    dist=torch.cat(pieces)
    dist,order=dist.topk(K,largest=False,sorted=True)
    return dist,index.gather(1,order)

class GlobalIndex:
    """IVF-Flat. High-dimensional iTransformer uses a training-only PCA shortlist.
    Probe count is checked against an exhaustive validation sample, never test labels.
    """
    def __init__(self,keys):
        assert keys.ndim==2 and keys.dtype==np.float32 and keys.flags.c_contiguous
        self.keys=keys
        n,d=keys.shape
        self.pca=None
        nlist=8192 if n<2500000 else 16384
        rng=np.random.default_rng(42)
        rows=keys[rng.choice(n,min(40*nlist,300000),replace=False)]
        self.shortlist=K
        if d>256:
            self.pca=faiss.PCAMatrix(d,128)
            self.pca.train(rows[:50000])
            rows=self.pca.apply_py(rows)
            self.shortlist=192
        dim=rows.shape[1]
        # Flat coarse assignments during fitting; HNSW for query-time list selection.
        flat=faiss.IndexFlatL2(dim)
        ivf=faiss.IndexIVFFlat(flat,dim,nlist,faiss.METRIC_L2)
        ivf.cp.niter=10
        ivf.cp.seed=42
        ivf.cp.min_points_per_centroid=12
        ivf.train(rows)
        centroids=flat.reconstruct_n(0,nlist)
        quantizer=faiss.IndexHNSWFlat(dim,32)
        quantizer.hnsw.efConstruction=140
        quantizer.hnsw.efSearch=128
        quantizer.add(centroids)
        self.quantizer=quantizer
        index=faiss.IndexIVFFlat(quantizer,dim,nlist,faiss.METRIC_L2)
        assert index.is_trained
        for i in range(0,n,65536):
            index.add(self.encode(keys[i:i+65536]))
        assert index.ntotal==len(keys)
        self.index=index
        self.manifest=dict(size=n,width=d,ivf_width=dim,nlist=nlist,faiss=faiss.__version__,
                           training_rows=len(rows),audit=[])

    def encode(self,x):
        return self.pca.apply_py(x) if self.pca else x

    def search(self,query):
        _,ids=self.index.search(self.encode(query),self.shortlist)
        assert ids.min()>=0 and ids.max()<len(self.keys)
        return original_scale(query,self.keys,ids)

    def calibrate(self,validation):
        rng=np.random.default_rng(42)
        q=validation[rng.choice(len(validation),128,replace=False)]
        exact=faiss.IndexFlatL2(q.shape[1])
        # Avoid a second full copy of the bank; merge exact chunk-local top 50.
        exact_dist=np.full((len(q),K),np.inf,dtype=np.float32)
        exact_ix=np.zeros((len(q),K),np.int64)
        for i in range(0,len(self.keys),65536):
            exact.reset()
            exact.add(self.keys[i:i+65536])
            _,ix=exact.search(q,K)
            assert ix.min()>=0
            d,ix=original_scale(q,self.keys,ix+i)
            ds=np.concatenate([exact_dist,d.numpy()],axis=1)
            ids=np.concatenate([exact_ix,ix.numpy()],axis=1)
            pos=np.argsort(ds,axis=1)[:,:K]
            exact_dist=np.take_along_axis(ds,pos,axis=1)
            exact_ix=np.take_along_axis(ids,pos,axis=1)
        for p in PROBES:
            if self.pca:
                self.shortlist=max(192,p*3)
            self.index.nprobe=p
            self.quantizer.hnsw.efSearch=max(128,2*p)
            d,ix=self.search(q)
            recall=np.mean([np.isin(a,b).mean() for a,b in zip(ix.numpy(),exact_ix)])
            tied=(d.numpy()<=exact_dist[:,-1,None]+1e-6).mean()
            self.manifest["audit"].append(dict(probes=p,shortlist=self.shortlist,
                   id_recall=float(recall),within_exact_radius=float(tied)))
            if tied>=.98:
                break
        assert tied>=.95, self.manifest
        return self.manifest

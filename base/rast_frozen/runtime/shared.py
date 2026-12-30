# authorized server runner for the paired experiment. Adapted from base/visifold_benchmark/shared.py in STSF.
"""Single evaluation protocol for STSF. Run exclusively on the assigned research node."""
import os,sys,socket
if sys.platform!='linux' or socket.gethostname() != os.environ.get("STSF_SERVER_HOST"):
    raise SystemExit('Only the authorized authorized server node may execute these experiments.')
import csv,json,time,datetime
from pathlib import Path
import numpy as np
import torch
HOME=Path(__file__).resolve().parent
ROOT=HOME.parents[2]
VF=ROOT/'reproductions'/'VisiFold'
OUT=ROOT/'experiments'/'baselines_20261227'
PREV=ROOT/'experiments'/'pems_20261227'
sys.path[:0]=[str(VF),str(ROOT/'base')]
from run import load_data,IndexDataset,Batches,VERSION,atomic_save
from vendor.lib.metrics import RMSE_MAE_MAPE
from evaluate import scores,save_csv
from server_guard import training_device
SEED=42
DATASETS=('PEMS04','PEMS08')
HORIZONS=(24,48,96)
MODELS=('ARIMA','LSTM','GRU','STGCN','DCRNN','STAEformer','STDN')

def log(*a):print(datetime.datetime.now().isoformat(timespec='seconds'), *a,flush=True)
def csv_out(f,rows):
    if not rows:return
    tmp=f.with_suffix('.part')
    save_csv(tmp,rows);os.replace(tmp,f)
def read(f):
    with f.open(newline='') as fp:return list(csv.DictReader(fp))
def write(f,obj):
    tmp=f.with_suffix('.part')
    tmp.write_text(json.dumps(obj,indent=2,allow_nan=False,ensure_ascii=False)+'\n')
    os.replace(tmp,f)
def check():
    if (OUT/'STOP').exists():raise SystemExit('STOP')
def runpath(ds,h,m):
    return OUT/'runs'/f'{ds}_{h}_{m}_{SEED}'
def prepare():
    for x in ('runs','results','logs','control'):(OUT/x).mkdir(parents=True,exist_ok=True)

class Protocol:
    def __init__(self,ds,h):
        self.ds=ds;self.h=h
        self.x,self.cuts,self.r,group,m=load_data(ds)
        self.mult=m[group]
        self.n=self.x.shape[1]
        self.training=IndexDataset(self.x[:self.cuts[1]],h,h)
        self.sc=self.training.scaler
        self.mu=float(self.sc.mean);self.sd=float(self.sc.std)
        self.windows=[b-a-2*h+1 for a,b in zip(self.cuts,self.cuts[1:])]
        assert min(self.windows)>0 and self.sd>0
        if h in [24,48]:
            old=json.loads((PREV/'runs'/f'{ds}_{h}_42_full'/'config.json').read_text())
            assert old['version']==VERSION and old['cuts']==list(self.cuts)
            assert self.windows==[old['train_windows'],old['valid_windows'],old['test_windows']]
            assert self.mu==old['train_mean'] and self.sd==old['train_sd']
            assert np.flatnonzero(self.r).tolist()==old['strict']
        else:
            assert self.windows[2]==int(next(x for x in read(PREV/'results'/f'{ds}_test.csv') if int(x['H'])==h)['windows'])
    def batches(self,split,device):
        lo,hi=self.cuts[split:split+2]
        view=self.x[lo:hi]
        data=Batches(view,self.h,self.sc,device)
        oracle=IndexDataset(view,self.h,self.h,self.sc)
        assert len(data)==len(oracle)==self.windows[split]
        for i in [0,len(data)//2,len(data)-1]:
            x,y=data.get(torch.tensor([i],device=device))
            tx,ty=oracle[i]
            assert torch.equal(tx,x[0].cpu()) and torch.equal(ty,y[0].cpu())
        return data
    def info(self,model):
        return dict(dataset=self.ds,H=self.h,model=model,seed=SEED,cuts=list(self.cuts),train_windows=self.windows[0],
            validation_windows=self.windows[1],test_windows=self.windows[2],mean=self.mu,sd=self.sd,
            vf_commit=VERSION,torch=str(torch.__version__),numpy=np.__version__)
    def labels(self,split):
        lo,hi=self.cuts[split:split+2]
        return np.lib.stride_tricks.sliding_window_view(self.x[lo+self.h:hi,:,0],self.h,axis=0).transpose(0,2,1).copy()
    def score(self,model,p,epoch,validation,seconds,params):
        folder=runpath(self.ds,self.h,model)
        y=self.labels(2)
        assert y.shape==p.shape and np.isfinite(p).all() and np.isfinite(validation)
        y_t=torch.from_numpy(y);p_t=torch.from_numpy(p)
        rmse,mae,mape=RMSE_MAE_MAPE(y_t,p_t)
        meta=dict(dataset=self.ds,H=self.h,seed=SEED,epoch=epoch)
        full=scores(y,p,self.r,self.mult,model,meta)
        assert np.allclose([rmse,mae,mape],[full[0][k] for k in ('RMSE','MAE','MAPE')],rtol=1e-5)
        if self.h in (24,48):
            old=read(PREV/'runs'/f'{self.ds}_{self.h}_42_full'/'test'/'metrics.csv')
            for row in full:
                peer=next(x for x in old if x['group']==row['group'] and x['method']=='model')
                assert np.isclose(float(peer['valid_weight']),row['valid_weight'],rtol=1e-10)
        csv_out(folder/'metrics.csv',full)
        bystep=[]
        for j in range(self.h):
            sub=scores(y[:,j:j+1],p[:,j:j+1],self.r,self.mult,model,{**meta,'lead':j+1})
            bystep+=sub
        csv_out(folder/'horizons.csv',bystep)
        ans=dict(dataset=self.ds,H=self.h,model=model,seed=SEED,best_epoch=epoch,validation_huber=validation,
             MAE=full[0]['MAE'],RMSE=full[0]['RMSE'],MAPE=full[0]['MAPE'],R=full[1]['MAE'],U=full[2]['MAE'],
             trajectory=full[3]['MAE'],windows=self.windows[2],parameters=params,seconds=round(seconds,2))
        write(folder/'result.json',ans)
        log('TEST',ans)
        return ans

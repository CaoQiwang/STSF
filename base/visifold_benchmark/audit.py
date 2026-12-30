"""Cross-check saved records independently on A3. No model execution."""
import json
import math
from shared import OUT,PREV,SEED,runpath,read,log,csv_out

def audit(r):
    ds,h,m=r['dataset'],r['H'],r['model']
    folder=runpath(ds,h,m)
    c=json.loads((folder/'config.json').read_text())
    # Even at 96, use the complete training split of the earlier 24-step run.
    vf=json.loads((PREV/'runs'/f'{ds}_24_{SEED}_full'/'config.json').read_text())
    a,b,cuts=vf['cuts'][1:]
    assert [0,a,b,cuts]==c['cuts'] and c['seed']==SEED and c['vf_commit']==vf['version']
    assert vf['train_mean']==c['mean'] and vf['train_sd']==c['sd']
    sizes=[length-2*h+1 for length in (a,b-a,cuts-b)]
    assert sizes==[c['train_windows'],c['validation_windows'],c['test_windows']]
    assert sizes[2]==r['windows']
    if m!='ARIMA':
        epochs=read(folder/'epochs.csv')
        selected=json.loads((folder/'selected.json').read_text())
        best=min(epochs,key=lambda x:float(x['val_huber']))
        assert r['best_epoch']==int(best['epoch'])==selected['best_epoch']
        assert r['validation_huber']==float(best['val_huber'])==selected['val_huber']
        assert abs(selected['reloaded_val']-r['validation_huber'])<=.005
        assert len(epochs)==selected['epochs']
    allrows=read(folder/'metrics.csv')
    bylead=read(folder/'horizons.csv')
    assert len(allrows)==4 and len(bylead)==4*h
    mapped={'all':'MAE','strict':'R','others':'U','trajectory':'trajectory'}
    deltas=[]
    for rec in allrows:
        group=rec['group']
        assert r[mapped[group]]==float(rec['MAE'])
        if group=='all':
            assert r['RMSE']==float(rec['RMSE']) and r['MAPE']==float(rec['MAPE'])
        leads=[i for i in bylead if i['group']==group]
        assert [int(i['lead']) for i in leads]==list(range(1,h+1))
        den=math.fsum(float(i['valid_weight']) for i in leads)
        assert math.isclose(den,float(rec['valid_weight']),rel_tol=1e-10)
        for field,power in [('MAE',1),('MAPE',1),('RMSE',2)]:
            num=math.fsum(float(i['valid_weight'])*float(i[field])**power for i in leads)
            v=(num/den)**(1./power)
            diff=abs(v-float(rec[field]))
            assert diff<1e-6,(field,diff)
            deltas.append(diff)
    return dict(dataset=ds,H=h,model=m,train_windows=sizes[0],validation_windows=sizes[1],
                test_windows=sizes[2],groups=4,leads=h,selection='fixed' if m=='ARIMA' else 'validation',
                max_abs_error=max(deltas),status='pass')

def audit_rows(rows):
    records=[audit(r) for r in rows]
    csv_out(OUT/'results'/'audit.csv',records)
    return records

if __name__=='__main__':
    records=[json.loads(p.read_text()) for p in sorted((OUT/'runs').glob('*_42/result.json'))]
    verified=audit_rows(records)
    log('AUDIT',len(verified),'max_abs_error',max(x['max_abs_error'] for x in verified))

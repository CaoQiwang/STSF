"""Optional, one-shot GPU checks between jobs, under the same queue lock as training."""
from shared import HOME,OUT,MODELS,check,log
import sys,subprocess

def preflight():
    request=OUT/'control/preflight.request'
    if not request.is_file():return
    request.rename(request.with_suffix('.running'))
    failures=[]
    for model in MODELS[3:]:
        check()
        dest=OUT/'logs'/f'preflight_{model}.log'
        with dest.open('a') as fd:
            r=subprocess.run([sys.executable,'-B','-u',str(HOME/'train.py'),'PEMS04','96',model,'--smoke'],
                             stdout=fd,stderr=subprocess.STDOUT)
        log('PREFLIGHT',model,r.returncode)
        if r.returncode:failures.append(model)
    suffix='.failed' if failures else '.done'
    request.with_suffix('.running').rename(request.with_suffix(suffix))

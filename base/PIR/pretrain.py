"""Rebuild the two designated STSF backbones and retain their selected state for PIR."""
from protocol import BACK, OUT, H, b, st, it, audit, read, configure, clean
import sys

def run(ds,model):
    folder=configure(ds,model,'base')
    if (OUT/'runs'/f'{ds}_{H}_{model}+PIR_42'/'cleanup.json').exists():
        b.log("PIR already finished",ds,model)
        return
    if not (folder/'result.json').exists():
        if model=='iTransformer':
            # Keep the selected weights for phase two. Audit again below for both models.
            def keep_best(ds,h,name,release):
                report = audit.audit(read(folder/'result.json'))
                b.write(folder/'audit.json',report)
                return report
            it.audit_job = keep_best
            it.run(ds,H,model)
        else:
            st.run(ds,H,model)
    report = audit.audit(read(folder/'result.json'))
    ref = read(b.ROOT/'experiments/rast_frozen_20261230/backbones/runs'/folder.name/'config.json')
    cfg = read(folder/'config.json')
    for key in ('dataset','model','H','cuts','mean','sd','config','seed','train_windows',
                'validation_windows','test_windows','params','validation_batch','vf_commit'):
        assert cfg[key] == ref[key], key
    report['same_stsf_recipe']=True
    b.write(folder/'audit.json',report)
    assert (folder/'best.pt').is_file()
    clean(folder,['last.pt'])
    b.log('BASE READY', folder.name, read(folder/'selected.json'))

if __name__=='__main__':
    run(*sys.argv[1:])

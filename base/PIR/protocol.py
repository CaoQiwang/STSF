"""Use the existing STSF benchmark on a designated research server only."""
import os
import sys
import socket
import json
from pathlib import Path
from datetime import datetime

if (sys.platform != 'linux' or not __debug__ or
        socket.gethostname() != os.environ.get("STSF_SERVER_HOST")):
    raise SystemExit("Use an authorized STSF compute node with Python assertions enabled.")
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT / 'experiments/pir_20261230'
BACK = OUT / 'backbones'
RUNTIME = ROOT / 'base/rast_frozen/runtime'
sys.path[:0] = [str(RUNTIME), str(ROOT/'base/visifold_benchmark'), str(ROOT/'base')]
import shared as b
import train as st
import engine as it
import audit
import torch
import numpy as np

assert Path(st.__file__).parent == Path(it.__file__).parent == RUNTIME
MODELS = ('iTransformer','STAEformer')
H = 96

def read(path):
    return json.loads(path.read_text())

def check():
    if (OUT/'STOP').exists():
        raise SystemExit("PIR experiment stopped by request")

def configure(ds, model, stage):
    assert model in MODELS and ds in b.DATASETS
    assert stage in ('base','pir')
    root = BACK if stage=='base' else OUT
    b.OUT = st.OUT = it.OUT = audit.OUT = root
    b.check = st.check = check
    it.setup()
    assert torch.cuda.device_count() == 1
    return b.runpath(ds,H,model if stage=='base' else model+'+PIR')

def clean(folder, names):
    assert folder.resolve()==folder and folder.parent in (BACK/'runs',OUT/'runs')
    assert read(folder/'audit.json')['status']=='pass'
    log = folder/'cleanup.json'
    info = read(log) if log.exists() else {}
    for name in names:
        assert name in ('last.pt','best.pt')
        f = folder/name
        if not f.exists():
            assert name in info
            continue
        assert not f.is_symlink() and f.is_file() and f.stat().st_nlink == 1
        assert f.stat().st_mtime_ns <= (folder/'result.json').stat().st_mtime_ns
        info[name] = dict(bytes=f.stat().st_size, time=datetime.now().astimezone().isoformat())
        f.unlink()
        b.write(log,info)
        b.log("CLEANED",folder.name,name)

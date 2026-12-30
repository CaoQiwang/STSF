import numpy as np
import torch
import random
import os
import json

class StandardScaler:
    def __init__(self, mean, std, eps: float = 1e-6):
        self.mean = float(mean)
        self.std  = float(std) if std > 0 else float(eps)
        self.eps  = eps

    def fit_transform(self, data: torch.Tensor) -> torch.Tensor:
        self.mean = data.mean()
        self.std = data.std()
        return self.transform(data)

    def transform(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.mean) / max(self.std, self.eps)

    def inverse_transform(self, x: torch.Tensor) -> torch.Tensor:
        return x * max(self.std, self.eps) + self.mean

def print_log(*values, log=None, end="\n"):
    print(*values, end=end)
    if log:
        if isinstance(log, str):
            log = open(log, "a")
        print(*values, file=log, end=end)
        log.flush()

def seed_everything(seed):
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)  

def set_cpu_num(cpu_num: int):
    os.environ["OMP_NUM_THREADS"] = str(cpu_num)
    os.environ["OPENBLAS_NUM_THREADS"] = str(cpu_num)
    os.environ["MKL_NUM_THREADS"] = str(cpu_num)
    os.environ["VECLIB_MAXIMUM_THREADS"] = str(cpu_num)
    os.environ["NUMEXPR_NUM_THREADS"] = str(cpu_num)
    torch.set_num_threads(cpu_num)

class CustomJSONEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return f"Shape: {obj.shape}"
        elif isinstance(obj, torch.device):
            return str(obj)
        else:
            return super(CustomJSONEncoder, self).default(obj)
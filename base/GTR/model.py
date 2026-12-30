"""STSF inputs for the official GTR predictors. Model execution is server-only."""
import os
import socket
import sys
if sys.platform != "linux" or socket.gethostname() != os.environ.get("STSF_SERVER_HOST"):
    raise SystemExit("GTR experiments require the assigned research server.")

from types import SimpleNamespace
import torch
from torch import nn
from iTransformer.model import SDPA
from .upstream.models import GTR, GTRiTransformer

COMMIT = "d94161906151bdc0c94f4d21c2b0ca356aeb3135"
MLP = "GTR-MLP"
IT = "GTR-iTransformer"
MODELS = {MLP: GTR.Model, IT: GTRiTransformer.Model}
CYCLE = 288


def settings(ds, h, variant):
    n = {"PEMS04": 307, "PEMS08": 170}[ds]
    args = dict(seq_len=h, pred_len=h, enc_in=n, cycle=CYCLE)
    if variant == MLP:
        args.update(d_model=512, dropout=0., individual=False, use_revin=ds == "PEMS08")
        batch, lr = 32, 0.003
    elif variant == IT and h == 96:
        # Match the iTransformer baseline, including its optimizer and precision.
        width = 1024 if ds == "PEMS04" else 512
        args.update(output_attention=False, use_revin=False, embed="timeF", freq="t",
                    factor=1, dropout=0.1, n_heads=8, d_model=width,
                    d_ff=width, activation="gelu", e_layers=4)
        batch, lr = (32, 0.0005) if ds == "PEMS04" else (16, 0.001)
    else:
        raise ValueError((ds, h, variant))
    return dict(args=args, lr=lr, weight_decay=0., epochs=60, patience=10, clip=5.0,
                milestones=[25, 42], gamma=0.3, batch=batch, eval_batch=16,
                amp=variant == IT, loss="all-target raw Huber delta=1",
                inputs="train-z flow and first forecast slot inferred from last history slot",
                selection="mean validation batch loss, first minimum")


def phase(x):
    # The official Dataset_PEMS returns cycle_index[s_end], not cycle_index[s_begin].
    return ((x[:, -1, 0, 1] * CYCLE).round().long() + 1) % CYCLE


class Predictor(nn.Module):
    def __init__(self, ds, h, variant, sdpa=True):
        super().__init__()
        self.core = MODELS[variant](SimpleNamespace(**settings(ds, h, variant)["args"]))
        if variant == IT and sdpa:
            for layer in self.core.encoder.attn_layers:
                block = layer.attention
                block.inner_attention = SDPA(block.inner_attention)

    def forward(self, x):
        return self.core(x[..., 0], phase(x))

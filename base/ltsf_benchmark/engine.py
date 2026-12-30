"""Run a long-horizon baseline, using the existing STSF split, validation, test and audit code."""
import argparse
import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import random
from types import SimpleNamespace
import socket
import sys
import time

if not __debug__ or sys.platform != "linux" or socket.gethostname() != os.environ.get("STSF_SERVER_HOST"):
    raise SystemExit("STSF experiments require an authorized server and enabled assertions.")

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
COMMON = ROOT / "base/visifold_benchmark"
sys.path.insert(0, str(COMMON))
import shared as b

# This process has a private result root. Audit and score use the same runpath.
BASE = b.OUT
b.OUT = ROOT / "experiments/ltsf_20261229"
from audit import audit
from train import evaluate
from RAFT.model import RAFT
from iTransformer.model import iTransformer
from DLinear.model import Model as Linear
import numpy as np
import torch

OUT = b.OUT
VERSIONS = dict(RAFT="bfe2320f5d719d1e2a024330de3410b370bbb2a9",
                DLinear="0c113668a3b88c4c4ee586b8c5ec3e539c4de5a6",
                iTransformer="c2426e68ca13f74aaec08045c5c724d8ad328124")


class DLinear(Linear):
    def forward(self, x):
        return super().forward(x[..., 0])


def settings(ds, h, m):
    n = {"PEMS04": 307, "PEMS08": 170}[ds]
    args = dict(seq_len=h, pred_len=h, enc_in=n)
    if m == "DLinear":
        args.update(individual=False)
        batch, lr = 32, 0.001
    elif m == "RAFT":
        args.update(gpu=0, task_name="long_term_forecast", n_period=3, topm=20)
        batch, lr = 32, 0.0001
    elif m == "iTransformer":
        short = ds == "PEMS08" and h == 24
        width = 1024 if ds == "PEMS04" else 512
        args.update(output_attention=False, use_norm=short, embed="timeF", freq="t",
                    class_strategy="projection", factor=1, dropout=0.1, n_heads=8,
                    d_model=width, d_ff=width, activation="gelu", e_layers=2 if short else 4)
        batch, lr = ((32, 0.0005) if ds == "PEMS04" else ((32, 0.0001) if short else (16, 0.001)))
    else:
        raise ValueError(m)
    return dict(args=args, lr=lr, weight_decay=0., epochs=60, patience=10, clip=5.0,
                milestones=[25, 42], gamma=0.3, batch=batch, eval_batch=16,
                amp=m == "iTransformer", loss="all-target raw Huber delta=1",
                inputs="train-z flow", selection="mean validation batch loss, first minimum")


def build(ds, h, m):
    cls = dict(RAFT=RAFT, DLinear=DLinear, iTransformer=iTransformer)[m]
    return cls(SimpleNamespace(**settings(ds, h, m)["args"])).cuda()


def checksum(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()


def read_meta(p):
    return json.loads(p.read_text())


def setup():
    b.training_device("cuda")
    assert os.environ["CUDA_VISIBLE_DEVICES"] == os.environ["LTSF_GPU"]
    assert os.environ["LTSF_GPU"] in tuple(str(i) for i in range(8))
    assert os.environ["TZ"] == "Asia/Shanghai"
    torch.set_num_threads(2)
    torch.manual_seed(b.SEED)
    np.random.seed(b.SEED)
    random.seed(b.SEED)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    b.prepare()
    b.check()


def metadata(d, variant, net):
    files = [COMMON / x for x in ("train.py", "shared.py", "audit.py")]
    files.extend([HERE / "engine.py", b.VF / "run.py", b.VF / "evaluate.py"])
    files.extend(sorted((ROOT / "base" / variant).rglob("*.py")))
    return dict(**d.info(variant), source=VERSIONS[variant], config=settings(d.ds,d.h,variant),
                implementation={str(f.relative_to(ROOT)): checksum(f) for f in files},
                validation_batch=16, params=sum(p.numel() for p in net.parameters() if p.requires_grad),
                device="cuda:" + os.environ["LTSF_GPU"], gpu=torch.cuda.get_device_name(),
                hostname=socket.gethostname(), strict=np.flatnonzero(d.r).tolist())


def audit_job(ds, h, variant, release=False):
    folder = b.runpath(ds, h, variant)
    assert folder.resolve() == folder and folder.parent == OUT / "runs"
    result = read_meta(folder / "result.json")
    cfg = read_meta(folder / "config.json")
    for r in [result, cfg]:
        assert (r["dataset"], r["H"], r["model"], r["seed"]) == (ds, h, variant, b.SEED)
    checked = audit(result)
    rows = b.read(folder / "metrics.csv")
    before = [x for x in b.read(BASE / "results/metrics.csv")
              if (x["dataset"], x["H"], x["method"]) == (ds, str(h), "STDN")]
    assert len(before) == len(rows) == 4
    for rec in rows:
        ref, = [x for x in before if x["group"] == rec["group"]]
        assert rec["n_nodes"] == ref["n_nodes"]
        assert math.isclose(float(ref["valid_weight"]), float(rec["valid_weight"]), rel_tol=1e-11)
    selected = read_meta(folder / "selected.json")
    assert cfg["source"] == VERSIONS[variant] and cfg["config"] == settings(ds,h,variant)
    assert selected["batch_check"] == "pass"
    if variant == "RAFT":
        cache = read_meta(folder / "retrieval.json")
        assert set(cache) == {"train", "valid", "test"}
        for mode, count in (("train","train_windows"), ("valid","validation_windows"), ("test","test_windows")):
            row = cache[mode]
            assert row["queries"] == cfg[count] and row["candidates"] == cfg["train_windows"]
            assert row["train_only"] and row["k"] == 20 and row["scales"] == [4,2,1]
        assert cache["train"]["min_start_distance"] >= 2*h
    checked.update(mask_control="STDN", same_valid_counts=True)
    if release:
        b.write(folder / "audit.json", checked)
        clean = folder / "cleanup.json"
        history = read_meta(clean) if clean.exists() else {}
        for name in ("best.pt", "last.pt"):
            f = folder / name
            if not f.exists():
                continue
            if f.is_symlink() or not f.is_file() or f.stat().st_nlink != 1:
                raise RuntimeError(f"Unexpected checkpoint type: {f}")
            assert f.stat().st_mtime_ns <= (folder / "result.json").stat().st_mtime_ns
            history[name] = dict(bytes=f.stat().st_size,
                                 time=datetime.datetime.now().astimezone().isoformat())
            f.unlink()
            b.write(clean, history)
            b.log("CLEANED audited checkpoint", folder.name, name)
        assert not list(folder.glob("*.pt"))
    else:
        assert read_meta(folder / "audit.json") == checked
    return checked


@torch.inference_mode()
def check_batch(net, data):
    net.eval()
    indices = [0, 1, 3, len(data)//2, len(data)-1]
    def predict(part):
        x, _ = data.get(torch.tensor(part, device="cuda"))
        return net(x)
    mixed = predict(indices)
    single = torch.cat([predict([i]) for i in indices])
    reverse = predict(indices[::-1]).flip(0)
    for output in (reverse, single):
        torch.testing.assert_close(mixed, output, rtol=5e-5, atol=5e-5)
    return max((mixed-y).abs().max().item() for y in (reverse,single))


def run(ds, h, variant):
    setup()
    folder = b.runpath(ds, h, variant)
    folder.mkdir(parents=True, exist_ok=True)
    if folder.resolve() != folder:
        raise RuntimeError("Unexpected run directory symlink")
    if (folder / "result.json").is_file():
        audit_job(ds, h, variant, True)
        b.log("SKIP audited", ds, h, variant)
        return
    started = time.monotonic()
    d = b.Protocol(ds, h)
    CONFIG = settings(ds, h, variant)
    BATCH = CONFIG["batch"]
    source = train = d.batches(0, "cuda")
    val = d.batches(1, "cuda")
    net = build(ds, h, variant)
    if variant == "RAFT":
        train = net.prepare(source, source, "train")
        val = net.prepare(source, val, "valid")
        b.log("TRAIN-ONLY RETRIEVAL", net.audit)
    meta = metadata(d, variant, net)
    opt = torch.optim.Adam(net.parameters(), lr=CONFIG["lr"],
                           weight_decay=CONFIG["weight_decay"], fused=True)
    sched = torch.optim.lr_scheduler.MultiStepLR(opt, CONFIG["milestones"], CONFIG["gamma"])
    gen = torch.Generator().manual_seed(b.SEED + 1024)
    best = float("inf")
    be = 0
    curve = []
    elapsed = 0.
    if (folder / "last.pt").is_file():
        ck = torch.load(folder / "last.pt", map_location="cpu", weights_only=True)
        assert ck["meta"] == meta
        net.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        sched.load_state_dict(ck["scheduler"])
        gen.set_state(ck["order"])
        torch.set_rng_state(ck["cpu"])
        torch.cuda.set_rng_state(ck["cuda"])
        curve, best, be, elapsed = (ck[k] for k in ("curve", "best", "be", "elapsed"))
        del ck
    b.write(folder / "config.json", meta)
    b.log("START", ds, h, variant, "windows", d.windows, "parameters", meta["params"],
          "resuming after", len(curve))
    for ep in range(len(curve) + 1, CONFIG["epochs"] + 1):
        if be and len(curve) - be >= CONFIG["patience"]:
            break
        b.check()
        tick = time.monotonic()
        net.train()

        order = torch.randperm(len(train), generator=gen)[:len(train)//BATCH*BATCH].cuda()
        losses = []
        for idx in order.split(BATCH):
            x, y = train.get(idx)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=CONFIG["amp"]):
                out = net(x)
            p = out.float() * d.sd + d.mu
            assert p.shape == y.shape
            loss = torch.nn.functional.huber_loss(p, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), CONFIG["clip"])
            opt.step()
            losses.append(loss.detach())
        trainloss = torch.stack(losses).double().mean().item()
        if not math.isfinite(trainloss):
            raise FloatingPointError("non-finite training loss")

        value, _ = evaluate(net, variant, d, val)
        lr = opt.param_groups[0]["lr"]
        sched.step()
        if value < best:
            best, be = value, ep
            b.atomic_save(dict(meta=meta, model=net.state_dict(), epoch=ep, val=value),
                          folder / "best.pt")
        sec = time.monotonic() - tick
        curve.append(dict(epoch=ep, train_huber=trainloss, val_huber=value, best_epoch=be,
                          lr=lr, seconds=sec))
        state = dict(meta=meta, model=net.state_dict(), optimizer=opt.state_dict(),
                     scheduler=sched.state_dict(), order=gen.get_state(),
                     cpu=torch.get_rng_state(), cuda=torch.cuda.get_rng_state(),
                     curve=curve, best=best, be=be, elapsed=elapsed+time.monotonic()-started)
        b.atomic_save(state, folder / "last.pt")
        b.csv_out(folder / "epochs.csv", curve)
        b.log(ds, h, variant, ep, "val", round(value, 5), "best", be, "seconds", round(sec, 2))
    b.check()
    # A crash after atomic_save but before writing the CSV must be recoverable.
    b.csv_out(folder / "epochs.csv", curve)
    saved = torch.load(folder / "best.pt", map_location="cpu", weights_only=True)
    assert saved["meta"] == meta and saved["val"] == best
    assert saved["epoch"] == be == min(curve, key=lambda x: x["val_huber"])["epoch"]
    net.load_state_dict(saved["model"])

    net.eval()
    diff = check_batch(net, val)
    reloaded, _ = evaluate(net, variant, d, val)
    if abs(reloaded-best) > 0.005:
        raise RuntimeError(f"Best validation loss changed: {best} -> {reloaded}")
    b.write(folder / "selected.json", dict(best_epoch=be, epochs=len(curve), val_huber=best,
            reloaded_val=reloaded, batch_check="pass", max_mixed_z_error=diff))
    b.check()
    test = d.batches(2, "cuda")
    if variant == "RAFT":
        del net.retrieval_dict["train"], net.retrieval_dict["valid"]
        test = net.prepare(source, test, "test")
        b.write(folder / "retrieval.json", net.audit)
    _, pred = evaluate(net, variant, d, test, True)
    d.score(variant, pred, be, best, elapsed + time.monotonic() - started, meta["params"])
    b.log("AUDIT", audit_job(ds, h, variant, True))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("dataset", choices=b.DATASETS)
    p.add_argument("horizon", type=int, choices=b.HORIZONS)
    p.add_argument("variant", choices=tuple(VERSIONS))
    args = p.parse_args()
    run(args.dataset, args.horizon, args.variant)

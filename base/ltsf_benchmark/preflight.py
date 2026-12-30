"""Compare each adapter against the referenced code before any test evaluation."""
from engine import b, build, settings, setup, check_batch, OUT, VERSIONS
from types import SimpleNamespace
from copy import copy
from RAFT.upstream.RAFT import Model as OriginalRAFT
from iTransformer.upstream.iTransformer import Model as OriginalInverted
from DLinear.model import Model as OriginalLinear
import torch


def head(source, n):
    short = copy(source)
    length = n + 2*source.h - 1
    short.x = source.x[:length]
    short.y = source.y[:length]
    short.length = n
    return short


class ReferenceWindows:
    def __init__(self, src):
        self.x = src.x[:, :, 0].cpu().numpy()
        self.pred_len = src.h

    def __len__(self):
        return len(self.x) - 2*self.pred_len + 1

    def __getitem__(self, i):
        h = self.pred_len
        return i, self.x[i:i+h], self.x[i+h:i+2*h]


@torch.no_grad()
def reference(net, model, conf, train, val):
    args = SimpleNamespace(**conf["args"])
    ref = {"DLinear": OriginalLinear, "iTransformer": OriginalInverted, "RAFT": OriginalRAFT}[model](args)
    ref.load_state_dict(net.state_dict(), strict=True)
    ref.cuda().eval()
    net.eval()
    raw = [train, val]
    splits = raw.copy()
    error = 0.
    if model == "RAFT":
        ref.rt.prepare_dataset(ReferenceWindows(train))
        ref.retrieval_dict = {}
        splits = [net.prepare(train, train, "train"), net.prepare(train, val, "valid")]
        assert net.audit["train"]["min_start_distance"] >= 2*args.seq_len
    for i, mode in enumerate(("train", "valid")):
        m = len(raw[i])
        ix = torch.tensor([0, 3, m//2, m-2, m-1], device="cuda")
        x, y = raw[i].get(ix)
        flow = x[..., 0]
        if model == "DLinear":
            wanted = ref(flow)
        elif model == "iTransformer":
            wanted = ref(flow, None, None, None)
        else:
            keys = ref.rt.retrieve(flow.contiguous(), ix, train=(i == 0))
            torch.testing.assert_close(net.retrieval_dict[mode][:, ix], keys, rtol=3e-5, atol=3e-5)
            ref.retrieval_dict[mode] = keys
            wanted = ref(flow, torch.arange(len(ix), device="cuda"), mode)
        got = net(splits[i].get(ix)[0])
        assert got.shape == y.shape and torch.isfinite(got).all()
        torch.testing.assert_close(got, wanted, rtol=5e-5, atol=5e-5)
        error = max(error, (got-wanted).abs().max().item())
    return splits, error


def check(d, name):
    cfg = settings(d.ds, d.h, name)
    src = head(d.batches(0, "cuda"), 4*d.h+128)
    val = head(d.batches(1, "cuda"), 64)
    net = build(d.ds, d.h, name)
    (train, valid), error = reference(net, name, cfg, src, val)
    net.train()
    x, y = train.get(torch.arange(cfg["batch"], device="cuda"))
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=cfg["amp"]):
        out = net(x)
    loss = torch.nn.functional.huber_loss(out.float()*d.sd+d.mu, y)
    loss.backward()
    assert all(p.grad is not None for p in net.parameters() if p.requires_grad)
    torch.nn.utils.clip_grad_norm_(net.parameters(), cfg["clip"], error_if_nonfinite=True)
    delta = check_batch(net, valid)
    return dict(dataset=d.ds, H=d.h, model=name, train=d.windows[0], valid=d.windows[1],
                windows=d.windows[2], upstream_max_z_error=error,
                batch_max_z_error=delta, status="pass")


if __name__ == "__main__":
    setup()
    rows = []
    for ds in ("PEMS08","PEMS04"):
        for h in (96,24,48):
            d = b.Protocol(ds,h)
            for name in VERSIONS:
                b.check()
                row = check(d, name)
                b.log("PREFLIGHT",row)
                rows.append(row)
    b.csv_out(OUT/"results/preflight.csv", rows)

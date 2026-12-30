"""Reference checks on A3 before opening any test windows."""
from collections import deque
from engine import OUT, b, setup, check_batch
import numpy as np
import torch
from RAST.model import (BATCH, LIMIT, PRIMARY, SENSITIVITY, RAST, ReferenceRAST,
                        features, architecture, INTERVAL)


class ExactSearch:
    """Small independent flat L2 index for the upstream numpy/deque path."""
    def __init__(self, *args, **kwargs):
        self.temporal_vectors = deque(maxlen=kwargs["expected_size"])
        self.spatial_vectors = deque(maxlen=kwargs["expected_size"])

    def _rebuild_indices(self):
        self.keys = {True: np.stack(self.temporal_vectors), False: np.stack(self.spatial_vectors)}

    def search(self, q, k, temporal):
        keys = self.keys[temporal]
        sq = ((q*q).sum(1)[:, None] + (keys*keys).sum(1)[None, :] - 2 * q @ keys.T)
        ids = np.argsort(sq, axis=-1)[:, :k]
        return np.take_along_axis(sq, ids, axis=1), ids


@torch.no_grad()
def equivalent(data, validation, n, h):
    # Small full batches satisfy the same bucket inequality as the training batch.
    batch = 8
    assert batch * n >= LIMIT
    original = ReferenceRAST(store_factory=ExactSearch, database_path=".",
                             **architecture(n, h, batch)).cuda().eval()
    actual = RAST(n, h, PRIMARY, batch).cuda().eval()
    missing, extra = actual.load_state_dict(original.state_dict(), strict=False)
    assert not extra and set(missing) == set(dict(actual.named_buffers()))
    x, _ = validation.get(torch.tensor([3, 0, 1], device="cuda"))
    err = []
    for ep in (1, 10, 20):
        actual.begin_epoch(ep)
        if ep % INTERVAL == 0:
            z, _ = data.get(torch.arange(ep, ep+batch, device="cuda"))
            inp = features(z)
            temp = original.temporal_encoder(inp.transpose(1, 2).contiguous().view(
                batch, n, -1).transpose(1, 2).unsqueeze(-1))
            node = original.spatial_encoder.unsqueeze(0).expand(batch, -1, -1).transpose(1, 2).unsqueeze(-1)
            original._update_retrieval_tensors(temp, node, inp, ep)
            actual.train()
            actual(z)
            actual.eval()
            assert actual.update_epoch == ep and len(original.retrieval_store.temporal_tensors) == ep // INTERVAL
            for key, memory in [(True, actual.tp_keys), (False, actual.sp_keys)]:
                table = original.retrieval_store.keys[key]
                assert len(table) == LIMIT
                torch.testing.assert_close(memory.cpu(), torch.from_numpy(table), rtol=5e-5, atol=2e-5)
        wanted = torch.cat([original(features(q[None]), None, 0, ep, False)["prediction"]
                            for q in x], dim=0).squeeze(-1)
        got = actual(x)
        torch.testing.assert_close(got, wanted, rtol=1e-4, atol=1e-4)
        err.append(float((got - wanted).abs().max()))
    return max(err)


def smoke(d, train, val, variant):
    net = RAST(d.n, d.h, variant).cuda()
    x, y = train.get(torch.arange(BATCH, device="cuda"))
    assert torch.allclose(features(x)[..., 2]*7, x[..., 2])
    net.train()
    net.begin_epoch(10)
    train_out = net(x)
    assert train_out.shape == y.shape and net.update_epoch == 10
    loss = torch.nn.functional.huber_loss(train_out*d.sd+d.mu, y)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(net.parameters(), 5., error_if_nonfinite=True)
    for layer in [net.mlp_predictor.fc2, net.temporal_encoder, net.attn.out_proj]:
        assert layer.weight.grad is not None and torch.isfinite(layer.weight.grad).all()
    err = check_batch(net, val)
    other = RAST(d.n, d.h, variant).cuda().eval()
    other.restore(net.state_dict())
    assert other.update_epoch == 10
    with torch.inference_mode():
        vx, _ = val.get(torch.arange(2, device="cuda"))
        torch.testing.assert_close(net(vx), other(vx), atol=1e-6, rtol=1e-6)
        # Brute-force distance check on independent random vectors, avoiding exact ties.
        probe = torch.randn(1, 3, net.query_dim, device="cuda")
        keys = torch.randn(17, net.retrieval_dim, device="cuda")
        truth = torch.cdist(net.query_retrieval_proj(probe)[0], keys).argsort(dim=-1)
        assert torch.equal(net.nearest(probe, keys), truth[:, :net.top_k])
    return err


if __name__ == "__main__":
    setup()
    rows = []
    for ds in b.DATASETS:
        for h in (96, 24, 48):
            d = b.Protocol(ds, h)
            train = d.batches(0, "cuda")
            val = d.batches(1, "cuda")
            assert d.windows[2] == {"PEMS04": 3400, "PEMS08": 3573}[ds] - 2*h
            assert int(d.r.sum()) == {"PEMS04":22, "PEMS08":29}[ds]
            official = equivalent(train, val, d.n, d.h)
            main = smoke(d, train, val, PRIMARY)
            corrected = smoke(d, train, val, SENSITIVITY)
            row = dict(dataset=ds, H=h, train=d.windows[0], validation=d.windows[1],
                       test_origins=d.windows[2], strict=int(d.r.sum()),
                       upstream_max_z_error=official, mixed_max_z_error=main,
                       topk_mixed_max_z_error=corrected, status="pass")
            b.log("PREFLIGHT", row)
            rows.append(row)
    b.csv_out(OUT/"results/preflight.csv", rows)

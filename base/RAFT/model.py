"""STSF batched RAFT for frozen training-only retrieval. See upstream/ and LICENSE."""
import torch
import torch.nn.functional as F
from .upstream.RAFT import Model


class Indexed:
    """Attach the origin to a batch without exposing future labels to the model."""
    def __init__(self, source, mode):
        self.source, self.mode = source, mode

    def __len__(self):
        return len(self.source)

    def get(self, starts):
        x, y = self.source.get(starts)
        return (x, starts, self.mode), y


def segments(data, size, offset=0):
    # The shared loader puts standardized flow in channel zero.
    return data.x[offset:, :, 0].unfold(0, size, 1)[:len(data)].transpose(1, 2)


def aggregate(seq, g):
    pooled = seq.unfold(1, g, g).mean(-1)
    return pooled - pooled[:, -1:]


def normalized_keys(seq, g):
    # Match the original flattened, multi-sensor correlation, including repetition.
    flat = aggregate(seq, g).repeat_interleave(g, dim=1).flatten(1)
    return F.normalize(flat - flat.mean(-1, keepdim=True), dim=-1)


class RAFT(Model):
    def __init__(self, config):
        super().__init__(config)
        self.retrieval_dict = {}
        self.audit = {}

    @torch.no_grad()
    def prepare(self, train, queries, mode, chunk=256):
        assert mode in ("train", "valid", "test")
        assert (train is queries) == (mode == "train")
        assert mode not in self.retrieval_dict
        assert not torch.backends.cuda.matmul.allow_tf32
        assert self.seq_len == self.pred_len
        h, k = self.seq_len, self.rt.topm
        device = train.x.device
        n, count = len(train), len(queries)
        assert n >= 4*h + k and train.x.size(0) == n + 2*h - 1
        assert queries.x.size(0) == count + 2*h - 1
        hist = segments(train, h)
        future = segments(train, h, offset=h)
        current = segments(queries, h)
        bank = hist.new_empty((len(self.period_num), count, h, self.channels))
        candidate = torch.arange(n, device=device)
        minimum = torch.tensor(n, device=device)
        for level, g in enumerate(self.period_num):
            assert h % g == 0
            keys = normalized_keys(hist, g)
            # Repeated future rows are identical. Aggregate once and expand after averaging.
            vals = aggregate(future, g).flatten(1)
            for start in range(0, count, chunk):
                end = min(start + chunk, count)
                q = keys[start:end] if mode == "train" else normalized_keys(current[start:end], g)
                sim = q @ keys.T
                if mode == "train":
                    idx = torch.arange(start, end, device=device)[:, None]
                    sim.masked_fill_((candidate[None] - idx).abs() < 2*h, -torch.inf)
                score, ids = torch.topk(sim, k, dim=1)
                if mode == "train":
                    minimum = torch.minimum(minimum, (ids - idx).abs().amin())
                p = torch.softmax(score / self.rt.temperature, dim=1)
                weight = torch.zeros_like(sim).scatter_(1, ids, p)
                y = (weight @ vals).reshape(end-start, h//g, self.channels)
                bank[level, start:end].copy_(y.repeat_interleave(g, dim=1))
            del keys, vals, q
        assert torch.isfinite(bank).all()
        distance = minimum.item() if mode == "train" else None
        if mode == "train":
            assert distance >= 2*h
        self.audit[mode] = dict(queries=count, candidates=n, min_start_distance=distance,
                                train_only=True, scales=self.period_num, k=k, temperature=self.rt.temperature)
        self.retrieval_dict[mode] = bank
        return Indexed(queries, mode)

    def forward(self, sample):
        x, index, mode = sample
        if self.training:
            assert mode == "train"
        return super().forward(x[..., 0], index, mode)

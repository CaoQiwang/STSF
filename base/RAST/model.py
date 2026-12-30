"""A3 adapter for RWLinno/RAST. The upstream MLP, query, projections and readout are reused."""
import os
import socket
import sys

if sys.platform != "linux" or socket.gethostname() != os.environ.get("STSF_SERVER_HOST"):
    raise SystemExit("Run RAST only on the assigned research node.")

import torch
from .upstream.rast_arch import RAST as ReferenceRAST

COMMIT = "4b48a47a002dd8d4151afe47be8f436f0c028a67"
BATCH = 128
LIMIT = 1000
INTERVAL = 10
PRIMARY = "RAST"
SENSITIVITY = "RAST-TopK"


def architecture(nodes, horizon, batch=BATCH):
    return dict(num_nodes=nodes, input_len=horizon, output_len=horizon,
                input_dim=3, output_dim=1, spatial_dim=64, temporal_dim=64,
                encoder_layers=3, query_dim=256, retrieval_dim=128, top_k=3,
                update_interval=INTERVAL, batch_size=batch, dropout=0.1, use_amp=False)


def features(x):
    # The shared STSF loader emits weekday 0..6. BasicTS uses weekday / 7.
    z = x.clone()
    z[..., 2].div_(7)
    return z


def tensor_store(*args, **kwargs):
    # The adapter manages the non-parametric state with registered buffers.
    return None


class RAST(ReferenceRAST):
    """Original training graph with a vectorized one-origin evaluation path.

    RAST-TopK is a separately labelled check of query-level retrieval. Never pool
    its results with the upstream path or choose a version by test score.
    """

    def __init__(self, nodes, horizon, variant=PRIMARY, batch=BATCH):
        if variant not in (PRIMARY, SENSITIVITY):
            raise ValueError(variant)
        super().__init__(store_factory=tensor_store, database_path=".",
                         **architecture(nodes, horizon, batch))
        self.variant = variant
        self.epoch = 0
        self.register_buffer("last_update", torch.zeros((), dtype=torch.long))
        if variant == PRIMARY:
            # The published store retains <=1000 key rows. With full training
            # batches every returned ID lies in the first tensor bucket:
            # 0 <= index // (batch * nodes) < 1. At most six snapshots (60/10)
            # are inserted, so the 20-snapshot FIFO never evicts this tensor.
            if batch * nodes < LIMIT:
                raise ValueError("Upstream bucket reduction requires batch * nodes >= 1000")
            self.register_buffer("tp", torch.zeros(batch, nodes, self.temporal_dim))
            self.register_buffer("sp", torch.zeros(batch, nodes, self.spatial_dim))
        else:
            self.attn.batch_first = True
            for key, dim in (("tp", self.temporal_dim), ("sp", self.spatial_dim)):
                self.register_buffer(key, torch.zeros(LIMIT, dim))
        for tag in ("tp", "sp"):
            self.register_buffer(tag + "_keys", torch.zeros(LIMIT, self.retrieval_dim))

    def begin_epoch(self, epoch):
        if not 1 <= epoch <= 60:
            raise ValueError("The snapshot bound is verified for epochs 1..60.")
        self.epoch = epoch

    def restore(self, state):
        self.load_state_dict(state)
        self.update_epoch = int(self.last_update.item())

    @torch.no_grad()
    def _update_retrieval_tensors(self, temp_embed, node_embed, history_data, epoch):
        if not self.training or epoch != self.epoch or epoch % self.update_interval:
            raise RuntimeError("Non-training or unscheduled memory update")
        if temp_embed.shape[0] != self.batch_size or epoch > 60:
            raise RuntimeError("Unexpected retrieval-store batch or epoch")
        for tag, data, proj in (("tp", temp_embed, self.temporal_proj),
                                ("sp", node_embed, self.spatial_proj)):
            rows = data.squeeze(-1).transpose(1, 2).contiguous()
            if self.variant == PRIMARY:
                # Preserve the author's channel-first reshape for search keys.
                flat = data.squeeze(-1).reshape(-1, data.shape[1])
                getattr(self, tag + "_keys").copy_(proj(flat[-LIMIT:]))
                if epoch == self.update_interval:
                    # The source expands identical slices and averages them.
                    getattr(self, tag).copy_(rows)
            else:
                flat = rows.flatten(0, 1)
                if len(flat) < LIMIT:
                    raise ValueError("Need a full replacement of the 1000-key FIFO")
                values = flat[-LIMIT:]
                getattr(self, tag).copy_(values)
                getattr(self, tag + "_keys").copy_(proj(values))
        self.last_update.fill_(epoch)

    @torch.no_grad()
    def nearest(self, query, keys):
        # Exact per-query negative squared distance, ignoring the query-only term.
        q = self.query_retrieval_proj(query).flatten(0, 1)
        scores = torch.addmm(-keys.square().sum(-1), q, keys.T, alpha=2.)
        return scores.topk(self.top_k, dim=1).indices

    def _retrieve_tensors(self, query, history_data, embed, temporal=True):
        if self.update_epoch == 0:
            return query.new_zeros((*query.shape[:2], self.retrieval_dim))
        tag, proj = ("tp", self.temporal_proj) if temporal else ("sp", self.spatial_proj)
        values = getattr(self, tag)
        ids = self.nearest(query, getattr(self, tag + "_keys"))
        if self.variant == PRIMARY:
            # Every ID is in [0, LIMIT), so the list of unique snapshot IDs
            # consists of the bucket of the first returned ID (always zero).
            bucket = ids[0, :1] // (self.batch_size * self.num_nodes)
            snapshot = values.unsqueeze(0).index_select(0, bucket)[0]
            return proj(snapshot)
        # As in the repository, project the stored embeddings using current weights.
        picked = values[ids].mean(1).view(*query.shape[:2], -1)
        return proj(picked)

    def _attention(self, q, k, v, final=False):
        if self.variant == PRIMARY and final and not self.training:
            # Default MultiheadAttention is sequence first. Its final K,V depend
            # on the current queries. A length-one axis prevents using other
            # evaluation windows while preserving the upstream singleton result.
            width = q.shape[-1]
            pred = self.attn(q.reshape(1, -1, width), k.reshape(1, -1, width),
                             v.reshape(1, -1, width), need_weights=False)[0]
            return pred.reshape_as(q)
        return self.attn(q, k, v, need_weights=False)[0]

    def forward(self, x):
        if self.training and not self.epoch:
            raise RuntimeError("Call begin_epoch before training")
        raw = super().forward(history_data=features(x), future_data=None,
                              batch_seen=0, epoch=self.epoch, train=self.training)
        return raw["prediction"].squeeze(-1).contiguous()

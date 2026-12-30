"""PEMS adapter for THUML/iTransformer, using the authors' encoder and projection."""
from types import SimpleNamespace
import torch.nn as nn
import torch.nn.functional as F
from .upstream.iTransformer import Model


class SDPA(nn.Module):
    """The unmasked full attention path, with PyTorch kernel selection."""
    def __init__(self, attention):
        super().__init__()
        assert not attention.mask_flag and not attention.output_attention and attention.scale is None
        self.dropout = attention.dropout.p

    def forward(self, queries, keys, values, attn_mask, tau=None, delta=None):
        assert attn_mask is None
        out = F.scaled_dot_product_attention(
            queries.transpose(1, 2), keys.transpose(1, 2), values.transpose(1, 2),
            dropout_p=self.dropout if self.training else 0.0)
        return out.transpose(1, 2).contiguous(), None


class iTransformer(Model):
    def __init__(self, args):
        super().__init__(args)
        for layer in self.encoder.attn_layers:
            block = layer.attention
            block.inner_attention = SDPA(block.inner_attention)

    def forward(self, x):
        return super().forward(x[..., 0], None, None, None)

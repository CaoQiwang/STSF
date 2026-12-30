"""FreshCast forecasts and output-only integration for STSF. No network hooks.

Use the fitted retrieval kernel or load its cached predictions directly.
All forecast tensors have shape [origins, 96, sites] in physical units.
"""
from dataclasses import dataclass
import sys

import torch

from .freshcast import Channel, H, WEEK, DAY, closed_form, predict


def _server():
    if sys.platform != "linux":
        raise RuntimeError("Use the research server for retrieval, calibration and prediction.")


def _panel(*arrays):
    _server()
    x = arrays[0]
    if x.ndim != 3 or x.size(1) != H or min(x.shape) == 0:
        raise ValueError("Expected nonempty [origins, 96, sites] tensors.")
    for a in arrays:
        if a.shape != x.shape or a.device != x.device or a.dtype != x.dtype:
            raise ValueError("Forecasts, memory and targets must be aligned.")
        if not a.is_floating_point() or not torch.isfinite(a).all():
            raise ValueError("Expected finite floating point values.")


@torch.inference_mode()
def memory_forecast(kernel, flow, train_end, origins=None, *, policy="static"):
    """Generate an independent [B,H,N] forecast, reusable across forecasters.

    flow: [time, sites] on CPU. Origin t is the first unknown time. With no
    origins supplied, return the next 96 slots after the available history.
    """
    _server()
    if policy not in ("static", "stream"):
        raise ValueError("Use 'static' or 'stream'.")
    if flow.ndim != 2 or flow.size(1) == 0 or flow.device.type != "cpu":
        raise ValueError("Supply [time, sites] flow on CPU.")
    if not isinstance(train_end, int) or not WEEK + H < train_end <= len(flow) <= 112 * DAY:
        raise ValueError("Check the PeMS training boundary and series length.")
    if kernel.training or next(kernel.parameters()).device.type != "cpu":
        raise ValueError("Supply the fitted CPU kernel in evaluation mode.")
    t = torch.tensor([len(flow)]) if origins is None else torch.as_tensor(origins, device="cpu")
    if t.ndim != 1 or not t.numel() or t.dtype != torch.long or t.min() < train_end or t.max() > len(flow):
        raise ValueError("Expected integer origins in [train_end, len(flow)].")
    history = flow[:int(t.max())]
    if not torch.isfinite(history).all():
        raise ValueError("Observed history must be finite.")
    result = torch.empty((len(t), H, flow.size(1)), dtype=torch.float32)
    for site in range(flow.size(1)):
        channel = Channel(history[:, site].contiguous(), train_end)
        result[:, :, site] = predict(channel, t, policy == "static", kernel)
    _panel(result)
    return result


@dataclass(frozen=True)
class FreshCastReadout:
    """One frozen output rule per backbone, dataset and archive policy."""
    sites: int
    shares: tuple

    @classmethod
    @torch.inference_mode()
    def fit_native(cls, base, memory, target, train_std):
        """FreshCast Eq. 6. Fit on validation data only, including zeros."""
        _panel(base, memory, target)
        if (train_std.shape != (base.size(2),) or not torch.isfinite(train_std).all()
                or (train_std < 0).any()):
            raise ValueError("Expected one nonnegative training standard deviation per site.")
        beta = closed_form(base, memory, target, train_std.to(base.device))
        return cls(base.size(2), (beta,))

    @torch.inference_mode()
    def __call__(self, forecast, memory):
        """Apply a validation-fitted rule. No targets, embeddings or backbone required."""
        _panel(forecast, memory)
        if forecast.size(2) != self.sites:
            raise ValueError("The sensor count changed after calibration.")
        return torch.lerp(forecast, memory, self.shares[0])

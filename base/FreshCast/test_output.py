"""Server tests. Run from STSF with python -B -m unittest base.FreshCast.test_output."""
import unittest
import torch

from .freshcast import Channel, Kernel, predict, H
from .output import FreshCastReadout, memory_forecast


class OutputTest(unittest.TestCase):
    def test_forecast_boundaries(self):
        torch.manual_seed(42)
        kernel = Kernel().eval()
        flow = torch.randn(3200, 2)
        cut, t = 2400, 2900
        self.assertEqual(memory_forecast(kernel, flow[:cut], cut).shape, (1, H, 2))
        for policy in ("static", "stream"):
            full = memory_forecast(kernel, flow, cut, [t], policy=policy)
            changed = flow.clone()
            changed[t:] = 9000.
            if policy == "static":
                changed[cut:t-H] = -8000.
            same = memory_forecast(kernel, changed, cut, [t, t+150], policy=policy)
            torch.testing.assert_close(same[:1], full, atol=2e-5, rtol=2e-5)
            expected = predict(Channel(flow[:, 0], cut), torch.tensor([t]), policy=="static", kernel)
            torch.testing.assert_close(full[:, :, 0], expected)
        with self.assertRaises(ValueError):
            memory_forecast(kernel, flow, cut, [cut-1])

    def test_frozen_output(self):
        x = torch.ones(120, H, 2)
        mem = 3*x
        rule = FreshCastReadout.fit_native(x, mem, x*1.5, torch.ones(2))
        self.assertAlmostEqual(rule.shares[0], .25)
        torch.testing.assert_close(rule(x[:1], mem[:1]), 1.5*x[:1])
        with self.assertRaises(ValueError):
            rule(x, mem[:1])
        with self.assertRaises(ValueError):
            rule(x[:, :, :1], mem[:, :, :1])

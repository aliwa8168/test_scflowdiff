"""Checks for gshift, the RFM bridge and the two frozen decoders."""

import unittest
from types import SimpleNamespace

import numpy as np
import torch
from scpopflow.bridge import RFM, fit_kernel, donor_shift, fit_gshift, gshift_context, bridge_features
from scpopflow.decoder import restore_heads
from scpopflow.models import MODES, SharedQuantitativeAE
from scpopflow.utils import WEIGHTS, read, verify


class TestBridge(unittest.TestCase):
    def test_gshift_training_only_and_inference(self):
        gen = torch.Generator().manual_seed(13)
        means = torch.randn(2, 9, 4, 12, generator=gen)
        center = torch.randn(2, 4, 12, generator=gen)
        seen = torch.ones(9, 4, dtype=torch.bool)
        seen[0, 1] = False
        tr = torch.tensor([0, 2, 3, 4, 6, 7])
        mean, basis = fit_gshift(means, center, seen, tr)
        self.assertEqual(tuple(basis.shape), (2, 12, 5))
        other = means.clone()
        other[:, [1, 5, 8]] += 1000
        other[:, 0, 1] += 1000
        alt_mean, alt_basis = fit_gshift(other, center, seen, tr)
        torch.testing.assert_close(mean, alt_mean)
        torch.testing.assert_close(basis, alt_basis)
        for src in (0, 1):
            z = donor_shift(means[src], center[src], seen)
            torch.testing.assert_close(mean[src], z[tr].mean(0))
            ctx = gshift_context(means[src], center[src], seen, mean[src], basis[src])
            single = gshift_context(means[src, 1:2], center[src], seen[1:2], mean[src], basis[src])
            torch.testing.assert_close(single, ctx[1:2])
            torch.testing.assert_close(ctx[:, 0], ctx[:, -1])
            torch.testing.assert_close((ctx[tr, 0].double() @ basis[src].T),
                                       z[tr] - mean[src], atol=1e-6, rtol=1e-6)
            feats = bridge_features(means[src], ctx, torch.ones(9, 4, 2), torch.zeros(9, 2))
            self.assertEqual(feats.shape, (9, 4, 23))

    def test_block_press(self):
        rng = torch.Generator().manual_seed(7)
        x = torch.randn(12, 5, generator=rng)
        y = torch.randn(12, 4, generator=rng)
        d = torch.arange(4).repeat_interleave(3)
        s = torch.arange(3).repeat(4)
        bank = fit_kernel(x, y, d, s, torch.full((12,), 1 / 12), (4, 3))
        bridge = RFM(bank)
        # Direct uncentered Gaussian kernel on transformed coordinates.
        k = torch.cdist(x @ bridge.transform, bridge.bank).square()
        expected = torch.exp(-k / (2 * bridge.bandwidth)) @ bridge.alpha
        torch.testing.assert_close(bridge(x), expected, atol=1e-5, rtol=1e-5)

    def test_frozen_decoder(self):
        if not (WEIGHTS / "manifest.json").is_file():
            self.skipTest("requires a locked release")
        entry = read(WEIGHTS / "manifest.json")["decoder.pt"]
        verify(WEIGHTS / "decoder.pt", entry["sha256"])
        ck = torch.load(WEIGHTS / "decoder.pt", map_location="cpu", weights_only=True)
        self.assertEqual(ck["step"], entry["step"])
        with np.load(WEIGHTS / "preprocess.npz", allow_pickle=False) as prep:
            widths = tuple(len(prep[m]) for m in MODES)
        db = SimpleNamespace(
            ae=SharedQuantitativeAE(widths), mu=torch.zeros(2, 512), rms=torch.ones(2)
        )
        heads = restore_heads(db, ck["ema"])
        for h in heads:
            self.assertFalse(any(p.requires_grad for p in h.parameters()))
            states = torch.tensor([0, len(h.origin) - 1])
            x = h.origin[states] + h.scale
            args = (torch.zeros(2, 512), [1, 1], x, states)
            with self.assertRaises(ValueError):
                h(*args, training_donors=torch.tensor([0, 1]))
            delta = h.correction((x - h.origin[states]) / h.scale)
            h.correction.held.fill_(float("nan"))
            torch.testing.assert_close(h.correction((x - h.origin[states]) / h.scale), delta)
            self.assertTrue(torch.isfinite(delta).all())

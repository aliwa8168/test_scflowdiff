"""Offline tests for the F-feature decoders and observation families."""
import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import h5py
import numpy as np
import torch
from scipy.stats import nbinom, poisson

from evaluation.openproblem import Profiles, real_profiles, scores
from scipy.sparse import csr_matrix
from scpopflow.bridge import fit_kernel, use_agop
from scpopflow.decoder import logit_project
from scpopflow.losses import (
    expected_variance, profile_divergence, readout, rna_expect, sample_counts_torch,
)
from scpopflow.models import SharedQuantitativeAE, observation_nll, observation_kinds
from scpopflow.train import validation_score, weighted_loss
from scpopflow.utils import DEFAULTS
from scpopflow.prepare import open_layout, open_split


class Observations(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(2)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def test_logit_large_spread_and_rare_peaks(self):
        for n in [1, 13, 97]:
            x = torch.randn(n, 256, generator=torch.Generator().manual_seed(42)) * 250
            center = torch.linspace(-24., 20., 256)
            r = logit_project(x, center, True)
            self.assertTrue(((r > 0) & (r < 1)).all())
            self.assertTrue((r.sum(1) > 1).any())
            self.assertTrue((r.diff(dim=0) * x.diff(dim=0) >= 0).all())
            torch.testing.assert_close(r.double().mean(0), center.double().sigmoid(), atol=1e-7, rtol=0)
        # Tiny probabilities must have small relative error as well.
        p = torch.tensor([1e-8, 1e-7, 1e-5])
        x = torch.arange(21.).reshape(7, 3)
        torch.testing.assert_close(logit_project(x, p.logit()).mean(0), p, rtol=1e-5, atol=0)

    def test_chunked_projection(self):
        x = torch.randn(19, 37, requires_grad=True)
        c = torch.linspace(-18., 2., 37, requires_grad=True)
        full = logit_project(x, c, check=True)
        with patch("scpopflow.decoder._PROJECTION_ELEMENTS", 128):
            split = logit_project(x, c, check=True)
        torch.testing.assert_close(split, full)
        for a, b in zip(torch.autograd.grad(full.square().sum(), (x, c)),
                        torch.autograd.grad(split.square().sum(), (x, c))):
            torch.testing.assert_close(a, b)

    def test_logit_implicit_gradient(self):
        x = torch.tensor([[-5., 2.], [4., -1.], [0., 3.]], dtype=torch.double, requires_grad=True)
        c = torch.tensor([-3., 2.], dtype=torch.double, requires_grad=True)
        self.assertTrue(torch.autograd.gradcheck(logit_project, (x, c)))
        y = logit_project(x, c)
        y.mean(0).sum().backward()
        torch.testing.assert_close(x.grad, torch.zeros_like(x))
        torch.testing.assert_close(c.grad, c.sigmoid() * (-c).sigmoid())

    def test_poisson_expectation_and_gradient(self):
        r = torch.tensor([[0.5, 0.72, 0.0005]], dtype=torch.double, requires_grad=True)
        d = torch.tensor([100.], dtype=torch.double)
        fn = lambda x: rna_expect(x, d, order=32)
        cells = np.arange(240)
        y = np.log1p(100 * cells)
        expected = [poisson.pmf(cells, 100*p) @ y for p in r.detach().numpy()[0]]
        np.testing.assert_allclose(fn(r).detach().numpy()[0], expected, rtol=1e-6, atol=1e-7)
        self.assertTrue(torch.autograd.gradcheck(fn, (r,), eps=1e-7, rtol=1e-4))
        x = r.expand(3, -1)
        dep = torch.tensor([100., 100., 200.])
        groups = readout(x, [2, 1], "rate", dep, order=32)
        torch.testing.assert_close(groups[0], fn(r)[0])
        torch.testing.assert_close(groups[1], rna_expect(r, 200., order=32)[0])

    def test_nb_reconstruction_only(self):
        u = torch.tensor([[-3., 1., -7.]], requires_grad=True)
        theta = torch.tensor([2., .5, 4.], requires_grad=True)
        x = torch.tensor([[0., 14., 1.]])
        nll = observation_nll("rate", u, x, torch.tensor([30.]), theta)
        mean = u.detach().sigmoid().numpy() * 30
        t = theta.detach().numpy()
        expected = -nbinom.logpmf(x.numpy(), t, t/(t+mean)).mean()
        self.assertAlmostEqual(nll.item(), expected, places=5)
        nll.sum().backward()
        self.assertTrue(torch.isfinite(theta.grad).all())
        self.assertGreater(theta.grad.abs().sum().item(), 0)

    def test_poisson_sampling_and_variance(self):
        r = torch.tensor([[0.8, 0.75]]).expand(80000, -1)
        def draw():
            return sample_counts_torch("rna", r, 30, torch.Generator().manual_seed(7), None)
        y = draw()
        torch.testing.assert_close(y, draw(), atol=0, rtol=0)
        self.assertGreater(y.sum(1).max(), 30)
        torch.testing.assert_close(y.mean(0), r[0]*30, atol=0., rtol=.015)
        torch.testing.assert_close((y/30).var(0), expected_variance(
            "rna", r, 30, None), atol=0, rtol=.04)
        a = torch.tensor([[.5, .6], [.25, .3]])
        depth = torch.tensor([20., 40.])
        torch.testing.assert_close(expected_variance("rna", a, depth, None),
                                   a.var(0) + (a / depth[:, None]).mean(0))

    def test_target_loss_weights(self):
        config = DEFAULTS["coefficients"]
        self.assertEqual(config["rna"]["rep"], 0.005)
        self.assertEqual(config["atac"]["rep"], 0.016)
        self.assertEqual(config["atac"]["tail"], 0.012)
        for target in ("rna", "atac"):
            with self.subTest(target=target):
                self.check_weights(config[target])

    def check_weights(self, weights):
        names = ("rec", "kl", "level", "diff", "rep", "var", "tail")
        self.assertEqual(set(weights), set(names))
        self.assertEqual(weights["rec"], 1.)
        self.assertTrue(all(np.isfinite(w) and w > 0 for w in weights.values()))
        values = torch.arange(1., 8., requires_grad=True)
        terms = dict(zip(names, values.unbind()))
        total = weighted_loss(terms, weights)
        total.backward()
        torch.testing.assert_close(values.grad, torch.tensor([weights[k] for k in names]))
        terms["rep"] = torch.zeros(())
        self.assertAlmostEqual(float(weighted_loss(terms, weights).detach()),
                               float(total.detach()) - 5*weights["rep"], places=5)
        del terms["kl"]
        with self.assertRaises(ValueError):
            weighted_loss(terms, weights)

    def test_group_normalization(self):
        x = torch.tensor([[0.1, 0.3], [0.00002, 0.00004]], dtype=torch.double)
        y = (x * 1.2).requires_grad_()
        for binary in (False, True):
            scale = (x * (1-x) if binary else x).sum(1)
            raw = x*(x/y).log() + ((1-x)*((1-x)/(1-y)).log() if binary else y-x)
            d = profile_divergence(x, y, binary)
            torch.testing.assert_close(d, raw.sum(1)/scale)
            torch.testing.assert_close(d, profile_divergence(x.repeat(1,4), y.repeat(1,4), binary))
            torch.testing.assert_close(profile_divergence(x, x, binary), torch.zeros_like(d))
            grad = torch.autograd.grad(d.sum(), y)[0]
            expected = (y - x) / (y * (1-y) if binary else y) / scale[:, None]
            torch.testing.assert_close(grad, expected)
            # Take finite differences in logit space even for rates near 1e-5.
            logits = y.detach().logit().requires_grad_()
            self.assertTrue(torch.autograd.gradcheck(
                lambda z: profile_divergence(x, z.sigmoid(), binary), (logits,), eps=1e-4
            ))
        torch.testing.assert_close(profile_divergence(x,y), profile_divergence(.1*x,.1*y))
        a = torch.tensor([[0.,1.],[.5,0.]])
        torch.testing.assert_close(profile_divergence(a,a,True), torch.zeros(2))

    def test_unified_rate_head(self):
        self.assertEqual(observation_kinds({"kinds": ["rate", "binary"]}), ["rate", "binary"])
        ae = SharedQuantitativeAE((7, 12), ("rate","binary"))
        for head in ae.decoders:
            with torch.no_grad():
                head.readout.weight.zero_()
            head.initialize(torch.full_like(head.offset, .4))
            r = head.logits(torch.zeros_like(ae.modality)).sigmoid()
            torch.testing.assert_close(r, torch.full_like(r,.4))
            self.assertTrue((r.sum(1) > 1).all())

    def test_binary_and_feature_widths(self):
        for kinds in [("rate", "rate"), ("rate", "binary")]:
            ae = SharedQuantitativeAE((7, 12), kinds)
            for m, head in enumerate(ae.decoders):
                w = ae.widths[m]
                head.initialize(torch.full((w,), 1.0/w))
                self.assertEqual(head.readout.out_features, w)
                x = torch.ones(4, w)
                loss = ae(m, x, x.sum(1))
                self.assertTrue(torch.isfinite(loss))
                loss.backward()
                self.assertTrue(torch.isfinite(head.offset.grad).all())
        p = torch.tensor([[.2, .8], [.4, .6]])
        torch.testing.assert_close(expected_variance("atac", p, 1., None, binary=True),
                                   p.var(0) + (p*(1-p)).mean(0))
        self.assertTrue(torch.isfinite(profile_divergence(torch.eye(2), p, binary=True)).all())
        sampled = sample_counts_torch("atac", p, 12, torch.Generator(), None, binary=True)
        self.assertTrue(((sampled == 0) | (sampled == 1)).all())

    def test_openproblem_donor_split_and_constant_sex(self):
        self.assertEqual(open_split(4), [2, 1, 1])
        self.assertEqual(open_split(20), [12, 4, 4])
        with h5py.File("paired.h5mu", "w", driver="core", backing_store=False) as f:
            for mode in ("rna", "atac"):
                mod = f.create_group("mod/" + mode)
                obs = mod.create_group("obs")
                obs["_index"] = np.arange(20).astype("S")
                obs["DonorID"] = np.repeat(np.arange(10), 2).astype("S")
                obs["cell_type"] = np.tile([b"T", b"B"], 10)
                genes = mod.create_group("var")
                genes.attrs["_index"] = "names"
                genes["names"] = [b"x", b"y"]
                mod.create_group("X").attrs["shape"] = [20, 2]
            _, _, dev, test = open_layout(f)
            parts = dev[0] + test[0]
            self.assertEqual([p["split"] for p in parts],
                             ["train"] * 6 + ["validation"] * 2 + ["test"] * 2)
            self.assertEqual(len({p["id"] for p in parts}), 10)
            self.assertEqual({p["sex"] for p in parts}, {"unknown"})
            np.testing.assert_array_equal(np.sort(np.r_[dev[1], test[1]]), np.arange(20))
            f["mod/rna/obs"]["DonorGender"] = np.repeat([b"F", b"M"], 10)
            _, _, dev2, test2 = open_layout(f)
            np.testing.assert_array_equal(test[1], test2[1])
            self.assertEqual({p["sex"] for p in dev2[0] + test2[0]}, {"female", "male"})
            f["mod/atac/obs/DonorID"][1] = b"9"
            with self.assertRaisesRegex(ValueError, "Unpaired DonorID"):
                open_layout(f)

    def test_small_donors(self):
        with patch.dict(os.environ, SCPOPFLOW_AGOP="auto"):
            self.assertFalse(use_agop(6))
            self.assertTrue(use_agop(284))
        with patch.dict(os.environ, SCPOPFLOW_AGOP="on"):
            self.assertTrue(use_agop(6))
        rng = torch.Generator().manual_seed(7)
        x = torch.randn(6, 4, generator=rng)
        d = torch.arange(3).repeat_interleave(2)
        k = fit_kernel(x, x, d, torch.arange(2).repeat(3), torch.ones(6)/6, (3, 2), agop=False)
        torch.testing.assert_close(k["transform"], torch.eye(4))
        for n in [1, 2]:
            a = np.random.default_rng(7).random((n, 3, 8))
            db = SimpleNamespace(raw=[a, a], val=np.arange(n), counts=np.full((n, 3), 25))
            self.assertAlmostEqual(validation_score(db, None, a, 0), 0.)
            self.assertGreater(validation_score(db, None, a+.01, 1), 0.)

    def test_streaming_groups(self):
        d = np.repeat([0, 1], 50)
        s = np.tile(np.repeat([0, 1], 25), 2)
        x = np.random.default_rng(7).uniform(size=(len(d), 4)).astype("f")
        real, counts = real_profiles(csr_matrix(x), d, s, 2, 2)
        sink = Profiles(d, s, 2, 2, 4)
        sink[1::2] = x[1::2]
        with self.assertRaises(ValueError):
            sink.logged()
        sink[0::2] = x[0::2]
        vals = scores(real, sink.logged(), counts, (np.zeros(4), np.eye(4), 1.0))
        self.assertAlmostEqual(vals["mmd2"], 0., places=10)
        self.assertAlmostEqual(vals["bulk_pcc"], 1., places=8)
        self.assertEqual(vals["groups"], 4)

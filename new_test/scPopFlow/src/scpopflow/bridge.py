"""Fixed Gaussian recursive feature machine."""

import os

import torch
from torch import nn

from .utils import DEFAULTS


def use_agop(n_donors):
    mode = os.environ.get("SCPOPFLOW_AGOP", DEFAULTS["agop"])
    if mode not in ("on", "off", "auto"):
        raise ValueError("AGOP must be auto, on or off")
    return mode == "on" or (mode == "auto" and n_donors >= 16)


def donor_shift(means, center, observed):
    """Mean source latent displacement across observed states, one vote per state."""
    x = (means.double() - center.double()).masked_fill(~observed[..., None], 0.)
    return x.sum(1) / observed.sum(1).clamp_min(1)[:, None]


@torch.no_grad()
def fit_gshift(means, center, observed, train):
    """Fit the two source projections on training donors only, in RNA/ATAC order."""
    offsets, bases = [], []
    for mu, ref in zip(means, center):
        x = donor_shift(mu[train], ref, observed[train])
        offset = x.mean(0)
        _, _, vh = torch.linalg.svd(x - offset, full_matrices=False)
        bases.append(vh[:min(DEFAULTS["gshift_dim"], len(x) - 1)].T.contiguous())
        offsets.append(offset)
    return torch.stack(offsets), torch.stack(bases)


def gshift_context(means, center, observed, offset, basis):
    """Use frozen source-specific preprocessing for both fitting and prediction."""
    scores = (donor_shift(means, center, observed) - offset) @ basis
    return scores.to(means.dtype)[:, None, :].expand(-1, means.shape[1], -1)


def bridge_features(means, context, abundance, sex):
    states = means.shape[1]
    return torch.cat([means, context, abundance[:, None, :, 0].expand(-1, states, -1),
                      sex[:, None, :].expand(-1, states, -1)], -1)


def distances(a, b):
    return (a.square().sum(-1, keepdim=True) + b.square().sum(-1)[None] - 2 * a @ b.T).clamp_min(0)


@torch.no_grad()
def fit_kernel(x, y, d, s, w, shape, *, agop=True):
    """Gaussian kernel ridge, optionally refit after one multi-output AGOP update."""
    x, y, w = x.double(), y.double(), w.double()
    z = x
    transform = torch.eye(x.shape[1], device=x.device, dtype=x.dtype)
    for i in range(2 if agop else 1):
        dist = distances(z, z)
        h = dist.median().clamp_min(1e-10)
        kernel = (-dist / (2 * h)).exp()
        regularizer = (-0.5 * dist.median() / h).exp() / (h * w)
        mat = kernel.clone()
        mat.diagonal().add_(regularizer)
        chol = torch.linalg.cholesky(mat)
        alpha = torch.cholesky_solve(y, chol)
        if i == 0 and agop:
            # J_i = sum_j K_ij (x_j-x_i) outer alpha_j / h.
            # A common scalar cancels under median bandwidth normalization.
            grad = x.new_zeros(x.size(1), x.size(1))
            estimate = kernel @ alpha
            for ix in torch.arange(len(x), device=x.device).split(32):
                a = kernel[ix].float()[:, :, None] * alpha.float()[None]
                g = x.T.float() @ a - x[ix].float()[:, :, None] * estimate[ix].float()[:, None, :]
                g = g * w[ix].float().sqrt()[:, None, None]
                grad.add_((g @ g.mT).double().sum(0))
            eig, vec = torch.linalg.eigh((grad + grad.T) / 2)
            transform = vec * (eig.clamp_min(0) / eig.mean().clamp_min(1e-20)).sqrt()
            z = x @ transform

    # Block PRESS removes the donor from the last solve only. The AGOP is shared.
    inv = torch.cholesky_inverse(chol)
    ind = d.new_zeros(shape)
    ind[d, s] = torch.arange(len(d), device=d.device)
    mask = torch.zeros_like(ind, dtype=torch.bool)
    mask[d, s] = True
    sub = inv[ind[:, :, None], ind[:, None, :]] * (mask[:, :, None] & mask[:, None, :])
    sub.diagonal(dim1=1, dim2=2).add_((~mask).double())
    held = y - torch.linalg.solve(sub, alpha[ind] * mask[..., None])[d, s]
    test = d == d[0]
    direct = kernel[test][:, ~test] @ torch.linalg.solve(mat[~test][:, ~test], y[~test])
    torch.testing.assert_close(held[test], direct, atol=1e-7, rtol=1e-6)
    lookup = y.new_zeros(*shape, y.shape[1])
    lookup[d, s] = held
    assert torch.isfinite(held).all()
    return dict(
        transform=transform.float(),
        bank=z.float(),
        alpha=alpha.float(),
        bandwidth=h.float(),
        held=lookup.float(),
    )


@torch.no_grad()
def prepare(db, m, raw):
    """Use only training subjects. Each donor carries the same total weight."""
    tr = db.train_donors
    mask = db.n[tr] >= 20
    a, s = mask.nonzero(as_tuple=True)
    d = tr[a]
    if len(torch.unique(d)) < 2:
        raise ValueError("Two or more supported training donors required")
    w = 1 / mask.sum(1)[a].double()
    w /= w.sum()

    def center(mat):
        eligible = torch.where(mask.any(0), mask, db.n[tr] >= 2)
        return (mat[tr] * eligible[..., None]).sum(0) / eligible.sum(0).clamp_min(1)[:, None]

    raw, target = raw.double(), db.means[m].double()
    origin, anchor = center(raw), center(target)
    xx = raw[tr] - origin
    scale = torch.cat(
        [
            ((v.square().mean(1) * w).sum().sqrt().clamp_min(1e-6)).expand(v.size(1))
            for v in xx[a, s].split([target.size(-1), xx.size(-1) - target.size(-1)], 1)
        ]
    )
    xx /= scale
    yy = target[tr] - anchor
    agop = use_agop(len(torch.unique(d)))
    bank = fit_kernel(xx[a, s], yy[a, s], d, s, w, db.n.shape, agop=agop)
    db.agop = agop
    prior = dict(origin=origin.float(), anchor=anchor.float(), scale=scale.float())
    return prior, bank


class RFM(nn.Module):
    fields = ("transform", "bank", "alpha", "bandwidth", "held")

    def __init__(self, buffers):
        super().__init__()
        for key in self.fields:
            self.register_buffer(key, buffers[key])

    def forward(self, x):
        return (
            -distances(x @ self.transform, self.bank) / (2 * self.bandwidth)
        ).exp() @ self.alpha

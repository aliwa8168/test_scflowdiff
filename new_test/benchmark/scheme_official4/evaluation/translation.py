"""Numerical kernels shared by the two donor-state evaluation protocols."""
import numpy as np
import torch
from scpopflow.utils import require


def frechet(x, y):
    x, y = [np.asarray(t, np.float64) for t in (x, y)]
    a, b = [np.cov(t, rowvar=False) for t in (x, y)]
    e, u = np.linalg.eigh(a)
    root = (u * np.sqrt(e.clip(0))) @ u.T
    prod = root @ b @ root
    # Do not floor eigenvalues of the covariance product to a positive epsilon.
    return max(
        0.0,
        float(
            np.square(x.mean(0) - y.mean(0)).sum()
            + np.trace(a)
            + np.trace(b)
            - 2 * np.sqrt(np.linalg.eigvalsh((prod + prod.T) * 0.5).clip(0)).sum()
        ),
    )


def rbf(d, bw):
    t = d.clamp_min_(0).mul_(-0.25 / bw).exp_()
    s = t.clone()
    for i in range(4):
        s.add_(t.square_())
    return s


def kernel_sum(a, b, bw, same=False, block=4096):
    out = a.new_zeros((), dtype=torch.float64)
    aa = a.square().sum(1)
    bb = b.square().sum(1)
    for i in range(0, len(a), block):
        for j in range(0, i + 1 if same else len(b), block):
            d = a[i : i + block] @ b[j : j + block].T
            d.mul_(-2).add_(aa[i : i + block, None]).add_(bb[None, j : j + block])
            if same and i == j:
                d.fill_diagonal_(0.0)
            v = rbf(d, bw).sum(dtype=torch.float64)
            out.add_(v, alpha=2 if same and i != j else 1)
    return out / (len(a) * len(b))


def mmd(x, y, bw, block=4096):
    # A biased kernel mean discrepancy is nonnegative. Accumulate distances in
    # float64 too, so off-diagonal self matches do not acquire float32 noise.
    x, y = x.double(), y.double()
    value = (kernel_sum(x, x, bw, True, block)
             + kernel_sum(y, y, bw, True, block)
             - 2 * kernel_sum(x, y, bw, False, block))
    require(bool(torch.isfinite(value)) and float(value) >= -1e-10, "Invalid MMD squared")
    return max(0.,float(value))


def row_corr(x, y):
    x = x - x.mean(-1, keepdims=True)
    y = y - y.mean(-1, keepdims=True)
    return (x * y).sum(-1) / np.maximum((np.sum(x * x, -1) * np.sum(y * y, -1)) ** 0.5, 1.0e-16)


def profile_pcc(panel, truth, counts):
    """Aggregation: cell-count weighted bulk and equal-weight mean across cell states."""
    d, s = np.where(counts >= 20)
    x, y = panel[d, s].astype(float), truth[d, s].astype(float)
    require(
        len(d) and np.isfinite(x).all() and np.isfinite(y).all(),
        "Invalid paired profiles",
    )
    w = counts[d, s].astype(float)
    w /= w.sum()
    return (
        row_corr(w @ x, w @ y),
        np.mean([row_corr(x[s == k].mean(0), y[s == k].mean(0)) for k in np.unique(s)]),
    )

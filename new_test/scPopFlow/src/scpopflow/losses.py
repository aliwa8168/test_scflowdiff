"""Measurement and population losses. RNA dispersion is used only for reconstruction."""
from functools import lru_cache

import numpy as np
import torch
from torch.nn import functional as F


def _rna(m):
    if m not in (0, 1, "rna", "atac"):
        raise ValueError(f"Unknown modality {m!r}")
    return m in (0, "rna")


def _inputs(rates, depth, *, integer_depth=True):
    if rates.ndim != 2 or not rates.shape[1] or not rates.is_floating_point():
        raise ValueError("Expected a floating-point cell by feature matrix")
    r = rates if rates.dtype == torch.float64 else rates.float()
    d = torch.as_tensor(depth, dtype=r.dtype, device=r.device).detach().reshape(-1, 1)
    if integer_depth:
        d = d.round()
    if d.shape[0] not in (1, len(r)):
        raise ValueError("Depth must be scalar or one per cell")
    if not d.is_cuda and not torch.all(torch.isfinite(d) & (d > 0)):
        raise ValueError("Depth must be positive and finite")
    return r, d


@lru_cache(maxsize=16)
def _nodes(order, device, dtype):
    x, w = np.polynomial.legendre.leggauss(order)
    return tuple(torch.as_tensor(v, device=device, dtype=dtype) for v in (1 + x, w))


class _ExpectedLog(torch.autograd.Function):
    """Keep only the integrated derivative for first-order backpropagation."""

    @staticmethod
    def forward(ctx, rates, depth, order):
        x, w = _nodes(order, rates.device, rates.dtype)
        # log(1+y) = integral exp(-t) (1-exp(-t*y)) dt/t.
        # The Poisson PGF is exp(-D*r*u).
        # The omitted upper tail is at most exp(-end)/end.
        end = 16.0 if order <= 16 else 32.0
        result = torch.empty_like(rates)
        if ctx.needs_input_grad[0]:
            derivative = torch.empty_like(rates)
        rows = max(1, 4_194_304 // (rates.size(1) * order))
        for start in range(0, len(rates), rows):
            sl = slice(start, start + rows)
            p = rates[sl, :, None]
            d = depth[sl if len(depth) > 1 else slice(None), :, None]
            a = 5.0 / (1.0 + 1.0e4 * p + 1.0e4 / d)
            h = 0.5 * torch.log1p(end / a)
            t = a * torch.expm1(h * x)
            u = -torch.expm1(-1.0e4 * t / d)
            weight = torch.exp(-t) * (1.0 + a / t) * w
            log_pgf = -d * p * u
            result[sl] = ((-torch.expm1(log_pgf)) * weight).sum(-1) * h.squeeze(-1)
            if ctx.needs_input_grad[0]:
                derivative[sl] = ((d * u * torch.exp(log_pgf) * weight).sum(-1) * h.squeeze(-1))
        if ctx.needs_input_grad[0]:
            ctx.save_for_backward(derivative)
        return result

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad_output):
        return grad_output * ctx.saved_tensors[0], None, None


def rna_expect(rates, depth, order=16):
    """E[log1p(1e4*C/D)] for Poisson measurements."""
    r, d = _inputs(rates, depth)
    if not isinstance(order, int) or order < 1:
        raise ValueError("Invalid quadrature order")
    return _ExpectedLog.apply(r, d, order)


def expected_variance(m, rates, depth, atac_q, *, binary=False):
    """Unbiased variance of observations at the training reference exposure."""
    r, d = _inputs(rates, depth, integer_depth=False)
    if len(r) < 2:
        raise ValueError("Sample variance requires at least two cells")
    if _rna(m):
        noise = r / d
    elif binary:
        noise = r * (1 - r)
    else:
        noise = (2.0 - atac_q) * r / d
    return r.var(dim=0, correction=1) + noise.mean(0)


@torch.no_grad()
def sample_counts_torch(m, rates, depth, generator, atac_q, *, binary=False):
    """Poisson RNA counts or binary/compound-Poisson ATAC. No row closure."""
    r, d = _inputs(rates, depth)
    if _rna(m):
        return torch.poisson(d * r, generator=generator)
    if binary:
        return torch.bernoulli(r, generator=generator)
    mu = r * d
    return torch.poisson(atac_q * mu, generator=generator) + 2 * torch.poisson(
        0.5 * (1.0 - atac_q) * mu, generator=generator
    )


def profile_divergence(obs, avg, binary=False):
    """Normalize each group's divergence by its measured scale before donor weighting."""
    def term(x, y):
        return torch.xlogy(x, x) - x * y.clamp_min(1e-30).log() + y - x

    obs = obs.detach()
    value = term(obs, avg)
    if binary:
        value = value + term(1 - obs, 1 - avg)
        scale = (obs * (1 - obs)).sum(1)
    else:
        scale = obs.sum(1)
    return value.sum(1) / scale.clamp_min(1e-8)


def readout(rates, sizes, kind, depth=None, order=16):
    """Single aggregation contract used in training, validation and prediction."""
    x = rna_expect(rates, depth, order) if depth is not None else rates
    out = torch.stack([p.mean(0, dtype=torch.float64 if order == 32 else None)
                       for p in x.split(sizes)])
    return torch.log1p(1e6 * out) if depth is None and kind == "rate" else out


def huber(x):
    return F.huber_loss(x, torch.zeros_like(x), reduction="none")


def paired_losses(groups, head, m, rng):
    """scPopFlow reconstruction and paired population losses on training donors only."""
    from .data import tensor

    db = groups.db
    ds = rng.choice(db.tr, 2, replace=False)
    ids = [db.rows[d * db.S + rng.choice(groups.available[d])] for d in ds]
    ids = [rng.choice(i, 128, replace=False) if len(i) > 128 else i for i in ids]
    rows = np.concatenate(ids)
    assert db.train[db.d[rows]].all()
    mat, rank, dep = groups.counts[m]
    index = groups.rank[rows]
    counts = tensor(mat[rank[index]].toarray().astype("f"))
    nll = head.reconstruct(
        db.z[tensor(rows) + db.N * m], counts, tensor(dep[index], torch.float32)
    )
    rec = torch.stack([a.mean() for a in nll.split(list(map(len, ids)))]).mean()
    ds, state = db.pair(rng)
    assert db.train[ds].all() and ds[0] != ds[1]
    d = tensor(ds)
    s = torch.full_like(d, int(state))
    chunks = [db.rows[i * db.S + state] for i in ds]
    sizes = list(map(len, chunks))
    assert min(sizes) >= 20
    r = head(
        groups.endpoints(m, np.concatenate(chunks)),
        sizes,
        groups.raw[m][d, s],
        s,
        training_donors=d,
    )
    tr = groups.tridx[d]
    sex = db.sex_gpu[d]
    w = db.pair_weight[d]
    w = w / w.sum()
    avg = torch.stack([p.mean(0) for p in r.split(sizes)])
    obs = groups.panel[m][tr, s]
    binary = head.kind == "binary"
    kl = (w * profile_divergence(obs, avg, binary)).sum()
    rates = r
    depth = None
    if m == 0:
        depth = groups.reference[sex, s].repeat_interleave(tensor(sizes), output_size=len(rates))
    b = readout(rates, sizes, head.kind, depth)
    err = b - groups.truth[m][tr, s]
    sd = groups.sd[m][state]
    ok = sd > 1e-8
    den = sd.clamp_min(0.1 * sd.mean()).clamp_min(1e-7)
    level = ((huber(err / den) * ok).sum(1) * w).sum() / ok.sum().clamp_min(1)
    if m and not binary:
        err = err - err.mean(1, keepdim=True)
    diff = (huber((err[0] - err[1]) * (0.5**0.5) / den) * ok).sum() / ok.sum().clamp_min(1)
    rep = err.new_zeros(())
    if groups.rep[m] is not None:
        proj = err @ groups.rep[m]["basis"][state]
        rep = ((proj.square() * groups.rep[m]["weight"][state]).sum(1) * w).sum()
    observed, pool, harmonic, tail = groups.stats[m]
    vd = harmonic[sex, s]
    estimate = torch.stack(
        [
            expected_variance(m, p, d0, db.meta["atac_q"], binary=binary)
            for p, d0 in zip(rates.split(sizes), vd.unbind())
        ]
    )
    shrink = (db.n[d, s].float() - 1)[:, None]
    shrink = shrink / (shrink + 64.0)

    def stabilize(v):
        return shrink * v + (1 - shrink) * pool[state] + 0.01 * pool[state].mean() + 1e-16

    a, b = stabilize(estimate), stabilize(observed[tr, s])
    ratio = (a / b).log()
    var = ((huber(ratio).mean(1) + huber((a.sum(1) / b.sum(1)).log())) * w).sum()
    hot = ratio.relu().topk(max(1, ratio.shape[1] // 10), dim=1).values
    excess = torch.zeros(len(rates), device=rates.device) if binary else torch.log1p((rates.amax(1) / tail[state].clamp_min(1e-8) - 1).relu()).square()
    tail_loss = (
        (hot.square().mean(1) + torch.stack([v.mean() for v in excess.split(sizes)])) * w
    ).sum()
    return dict(
        rec=rec,
        kl=kl,
        level=level,
        diff=diff,
        rep=rep,
        var=var,
        tail=tail_loss,
    )

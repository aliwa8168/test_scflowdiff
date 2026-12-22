"""Split-cell reproducibility of training donor spectra, independent of clocks."""

import numpy as np
import torch
from scipy.sparse import csr_matrix
from threadpoolctl import threadpool_limits

RANK = 16
CHECKS = 2
SEED = 20261213


def cell_values(x, depth, mode, binary=False):
    """Convert a private CSR block to per-cell observations before pooling."""
    if binary:
        return x
    x.data /= np.repeat(depth, np.diff(x.indptr))
    if mode == "rna":
        np.log1p(1e4 * x.data, out=x.data)
    return x


def group_profiles(matrix, depth, ids, counts, mode, *, binary=False):
    """Equal-cell training, validation and PCC reference. Empty groups stay zero."""
    total = np.zeros((counts.size, matrix.shape[1]), dtype=np.float64)
    for i in range(0, len(ids), 4096):
        sl = slice(i, i + 4096)
        x = cell_values(matrix[sl].astype(np.float64), depth[sl], mode, binary)
        keys, inv = np.unique(ids[sl], return_inverse=True)
        pool = csr_matrix((np.ones(len(inv)), (inv, np.arange(len(inv)))),
                          shape=(len(keys), len(inv)))
        total[keys] += (pool @ x).toarray()
    total /= counts.reshape(-1, 1).clip(1)
    if mode == "atac" and not binary:
        np.log1p(total * 1e6, out=total)
    return total.reshape(*counts.shape, -1)


def _halves(counts, chunks, m, rng, repeats, *, binary=False):
    """Pool balanced, disjoint random cell halves. Drop one random odd cell."""
    matrix, physical, depth = counts
    p = matrix.shape[1]
    result = np.empty((repeats, 2, len(chunks), p), np.float64)
    for start in range(0, len(chunks), 12):
        parts = chunks[start : start + 12]
        k = len(parts)
        ids = np.concatenate(parts)
        x = matrix[physical[ids]].astype(np.float32, copy=False)
        if not x.has_canonical_format:
            x.sum_duplicates()
        cell_values(x, depth[ids], "atac" if m else "rna", binary)
        lengths = np.diff(x.indptr)
        for trial in range(repeats):
            label = np.full(len(ids), 2 * k, np.int32)
            off = 0
            for j, rows in enumerate(parts):
                h = len(rows) // 2
                perm = rng.permutation(len(rows)) + off
                label[perm[:h]] = j
                label[perm[h : 2 * h]] = k + j
                off += len(rows)
            index = np.repeat(label, lengths)
            index *= p
            index += x.indices
            sums = np.bincount(index, weights=x.data, minlength=2 * k * p)[: 2 * k * p]
            denom = np.bincount(label, minlength=2 * k)[: 2 * k]
            b = sums.reshape(2 * k, p) / denom[:, None]
            if m == 1 and not binary:
                b = np.log1p(1.0e6 * b)
                # Isolate relative ATAC changes. Full-spectrum loss still covers level.
                b -= b.mean(1, keepdims=True)
            result[trial, :, start : start + k] = b.reshape(2, k, p)
    result -= result.mean(2, keepdims=True)
    return result


def _directions(fit):
    """Diagonalize (A'B+B'A)/(2(n-1)) in the span of the 2n donor rows."""
    _, n, p = fit.shape
    z = fit.reshape(2 * n, p)
    values, q = np.linalg.eigh(z @ z.T)
    keep = values > max(1.0e-12, values[-1] * 1.0e-7)
    q = q[:, keep]
    singular = np.sqrt(values[keep])
    f = q * singular
    h = f[:n].T @ f[n:]
    lam, u = np.linalg.eigh((h + h.T) / (2 * (n - 1)))
    take = np.flatnonzero(lam > max(1.0e-12, lam.max(initial=0.0) * 1.0e-6))[::-1][:RANK]
    basis = z.T @ ((q / singular) @ u[:, take])
    return basis, lam[take]


def build_modes(db, data, m):
    """Estimate modes on 3/4 of eligible training donors at each state.

    The other training donors score directions on two fresh cell partitions.
    These checks reuse donors, so treat their minimum as a shrinkage factor,
    not as independent tests of statistical significance.
    """
    rng = np.random.default_rng(SEED + m)
    rows = data.train_rows
    train = db.train
    counts = data.counts[m]
    if len(rows) != counts[0].shape[0] or not train[db.d[rows]].all():
        raise ValueError("Expected aligned training cells only")
    ns = db.sizes.shape[1]
    p = counts[0].shape[1]
    group = (np.cumsum(train)[db.d[rows]] - 1) * ns + db.s[rows]
    order = np.argsort(group, kind="stable")
    sizes = np.bincount(group, minlength=int(train.sum()) * ns).reshape(-1, ns)
    np.testing.assert_array_equal(sizes, db.sizes[train])
    if not (np.count_nonzero(sizes >= 20, axis=0) >= 16).any():
        return None
    binary = db.kinds[m] == "binary"
    offset = np.r_[0, sizes.ravel().cumsum()]
    out = dict(
        basis=np.zeros((ns, p, RANK), np.float32),
        weight=np.zeros((ns, RANK), np.float32),
        eigenvalues=np.zeros((ns, RANK), np.float32),
        repeat_r=np.zeros((ns, CHECKS, RANK), np.float32),
        support=np.zeros((ns, 2), np.int64),
    )
    with threadpool_limits(limits=4, user_api="blas"):
        for state in range(ns):
            eligible = rng.permutation(np.flatnonzero(sizes[:, state] >= 20))
            if len(eligible) < 16:
                continue
            groups = eligible * ns + state
            chunks = [order[offset[g] : offset[g + 1]] for g in groups]
            n = len(groups) - max(8, len(groups) // 4)
            out["support"][state] = (n, len(groups) - n)
            fit = _halves(counts, chunks[:n], m, rng, 1, binary=binary)[0]
            basis, lam = _directions(fit)
            k = len(lam)
            if k == 0:
                continue
            check = _halves(counts, chunks[n:], m, rng, CHECKS, binary=binary)
            a, b = (check @ basis).transpose(1, 0, 2, 3)
            denom = np.sqrt((a * a).sum(1) * (b * b).sum(1))
            corr = ((a * b).sum(1) / denom.clip(min=1.0e-12)).clip(-1.0, 1.0)
            confidence = corr.min(0).clip(min=0.0) ** 2
            energy = (fit.mean(0) @ basis).var(0)
            scale = max(confidence @ energy, 0.1 * energy.sum(), 1.0e-10)
            out["basis"][state, :, :k] = basis
            out["eigenvalues"][state, :k] = lam
            out["repeat_r"][state, :, :k] = corr
            out["weight"][state, :k] = confidence / scale
    if not all(np.isfinite(v).all() for v in out.values()):
        raise FloatingPointError("Non-finite training modes")
    print("Repeatable modes", m, (out["weight"] > 0).sum(1).tolist(), flush=True)
    return {k: torch.as_tensor(v, device=db.z.device) for k, v in out.items()}

"""CIMA paired translation. No access to clocks or age labels."""

import json
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import torch
from scipy import sparse
from scpopflow.utils import CACHE, MODEL, PACK, TEST_KEY, check, digest, read, rel, require, write
from sklearn.neighbors import NearestNeighbors
from threadpoolctl import threadpool_limits

from scpopflow import losses, statistics

IN = CACHE / TEST_KEY
FIELDS = ["mmd2", "fd", "ilisi", "bulk_pcc", "ct_pcc"]


def tensor(x, dtype=None):
    return torch.as_tensor(x, dtype=dtype, device="cuda")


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


def bandwidth(x, y):
    n = len(x) + len(y)
    a = x.double()
    b = y.double()
    return float(
        (a.square().sum() + b.square().sum() - (a.sum(0) + b.sum(0)).square().sum() / n)
        * 2
        / (n - 1)
    )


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
    return float(
        kernel_sum(x, x, bw, True, block)
        + kernel_sum(y, y, bw, True, block)
        - 2 * kernel_sum(x, y, bw, False, block)
    )


def knn(x, n):
    return (
        NearestNeighbors(n_neighbors=n, algorithm="brute", metric="euclidean", n_jobs=1)
        .fit(x)
        .kneighbors()
    )


def ilisi(x, y):
    assert len(x) == len(y)
    a = np.concatenate([x, y])
    neighbors = min(90, len(a) - 1)
    d, j = knn(a, neighbors)
    target_entropy = np.log(min(30.0, max(1., neighbors / 3)))
    d = d.astype(float)
    d -= d[:, :1]
    lo = np.zeros((len(d), 1))
    hi = lo + 1.0e4
    for _ in range(27):
        beta = (lo + hi) * 0.5
        t = np.exp(-beta * d)
        norm = t.sum(1, keepdims=True)
        w = t / norm
        h = np.log(norm) + beta * (w * d).sum(1, keepdims=True)
        lo = np.where(h > target_entropy, beta, lo)
        hi = np.where(h > target_entropy, hi, beta)
    a = (w * (j < len(x))).sum(1)
    raw = 1 / (a * a + (1 - a) ** 2)
    return float(np.median(raw) - 1), float(np.mean(raw) - 1)


def raw_panel(m, ids, counts):
    data = sparse.load_npz(IN / (m + ".npz"))
    depth = np.load(IN / (m + "_depth.npy")).astype("d")
    return statistics.group_profiles(data, depth, ids, counts, m)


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


# Joint PCA in blocks to fit 12 GB.
# Real counts, after log normalization, are losslessly packed on the GPU.
class Real:
    def __init__(self, m, scale):
        mat = sparse.load_npz(IN / (m + ".npz"))
        self.shape = mat.shape
        self.tiles = []
        self.sum = torch.zeros(self.shape[1], device="cuda", dtype=torch.float64)
        depth = tensor(np.load(IN / (m + "_depth.npy")), torch.float32)
        N = self.shape[0]
        for i in range(0, N, 8192):
            z = slice(i, min(N, i + 8192))
            a = tensor(mat[z].toarray(), torch.float32)
            a = torch.log1p(a / depth[z, None] * scale)
            self.sum += a.sum(0, dtype=torch.float64)
            idx = torch.nonzero(a.flatten(), as_tuple=True)[0]
            self.tiles.append((a.shape, idx.int(), a.flatten()[idx]))

    def blocks(self):
        for shape, idx, v in self.tiles:
            a = v.new_zeros(shape)
            a.flatten().scatter_(0, idx.long(), v)
            yield a


def project(real, generated):
    n, w = real.shape
    avg = ((real.sum + generated.sum(0, dtype=torch.float64)) / (2 * n)).float()

    def cov(v):
        offset = avg @ v
        u = 0
        for a in real.blocks():
            mid = a @ v - offset
            u = u + (a.T @ mid - avg[:, None] * mid.sum(0))
        mid = generated @ v - offset
        u = u + (generated.T @ mid - avg[:, None] * mid.sum(0))
        return u / (2 * n)

    v = torch.randn(
        (w, 128),
        device="cuda",
        generator=torch.Generator(device="cuda").manual_seed(707),
    )
    for _ in range(8):
        v = torch.linalg.qr(cov(v), mode="reduced")[0]
    cv = cov(v)
    small = v.T.double() @ cv.double()
    _, u = torch.linalg.eigh((small + small.T) * 0.5)
    u = u[:, -50:].flip(1).float()
    v = v @ u
    offset = avg @ v
    return torch.cat([a @ v - offset for a in real.blocks()]), generated @ v - offset


def distribution(real, values, sub):
    x, y = project(real, values)
    split = len(sub) // 2
    med, _ = ilisi(x[sub[:split]].cpu().numpy(), y[sub[split:]].cpu().numpy())
    return dict(
        mmd2=mmd(x, y, bandwidth(x, y)),
        fd=frechet(x.cpu().numpy(), y.cpu().numpy()),
        ilisi=med,
    )


def draws(m, s, d, sex):
    """Sample from training depth distributions conditioned on source state and sex."""
    with h5py.File(PACK) as f:
        donors = json.loads(f.attrs["manifest"])["donors"]
        dt = f["donor_index"][:].astype(int)
        st = f["state_index"][:].astype(int)
        sx = np.array([int(x["sex"] == "male") for x in donors])
        train = np.array([x["split"] == "train" for x in donors])
        tr = np.flatnonzero(train[dt])
        require(len(tr) > 0 and not train.all(), "Unexpected training split")
        dep = f[m]["depth"][:].astype("f")
    out = np.zeros((3, len(d)), dtype="f")
    rngs = [np.random.default_rng(7610 + 100 * int(m == "atac") + k) for k in range(3)]
    for j in np.unique(s):
        for g in (0, 1):
            a = tr[(st[tr] == j) & (sx[dt[tr]] == g)]
            if not len(a):
                a = tr[st[tr] == j]
            sel = (s == j) & (sex[d] == g)
            for y, rng in zip(out, rngs):
                y[sel] = rng.choice(dep[a], sel.sum())
    assert out.min() > 0
    return tensor(out)


def evaluate_mode(root, lock, m, s, d, sex, atac_q, n_states):
    folder = root / TEST_KEY / MODEL / m
    rec = read(check(folder / "locked.json", lock["files"][MODEL + "/" + m]))
    require(rec["protocol"] == lock["protocol"] and rec["target"] == m, "Wrong target")
    panel = np.load(check(folder / "panel.npy", rec["files"]["panel.npy"]))
    ids = d * n_states + s
    counts = np.bincount(ids, minlength=len(sex) * n_states).reshape(-1, n_states)
    bulk, ct = profile_pcc(panel, raw_panel(m, ids, counts), counts)
    rates = np.load(folder / "rates.npy", mmap_mode="r")
    scale = 1e4 if m == "rna" else 1e6
    real = Real(m, scale)
    require(rates.shape == real.shape and len(rates) == len(d), "Wrong prediction shape")
    values = torch.empty(real.shape, device="cuda")
    sub = tensor(np.random.default_rng(407).choice(len(d), min(8192, 2 * (len(d) // 2)), replace=False))
    dep = draws(m, s, d, sex)
    rows = []
    for k in range(3):
        gen = torch.Generator(device="cuda").manual_seed(3711 + 100 * int(m == "atac") + k)
        for i in range(0, len(d), 512):
            z = slice(i, i + 512)
            r = tensor(rates[z].copy())
            c = losses.sample_counts_torch(m, r, dep[k, z], gen, atac_q)
            values[z] = torch.log1p(c / dep[k, z, None] * scale)
        metrics = distribution(real, values, sub)
        rows.append(dict(target=m, replicate=k, n=len(d), **metrics))
        print(m, k, metrics, flush=True)
    summary = dict(
        target=m,
        direction="RNA → ATAC" if m == "atac" else "ATAC → RNA",
        **{key: np.mean([row[key] for row in rows]) for key in ("mmd2", "fd", "ilisi")},
        bulk_pcc=bulk,
        ct_pcc=ct,
    )
    return summary, rows


@torch.inference_mode()
def run(root):
    out = root / "translation"
    out.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(3)
    torch.backends.cuda.matmul.allow_tf32 = False
    lockfile = root / TEST_KEY / "translations.lock.json"
    lock = read(lockfile)
    tt = read(IN / "meta.json")
    s = np.load(IN / "s.npy")
    d = np.load(IN / "d.npy")
    sex = np.array([int(a["sex"] == "male") for a in tt["donors"]])
    with h5py.File(PACK) as f:
        atac_q = json.loads(f.attrs["manifest"])["atac_q"]
        require(tt["states"] == json.loads(f.attrs["manifest"])["states"], "State order")
    require(len(d) == len(s) == tt["cells"] and len(sex) > 0
            and np.array_equal(np.unique(d), np.arange(len(sex))), "Test donor index mismatch")
    summary, draws_all = [], []
    with threadpool_limits(limits=3):
        for m in ("atac", "rna"):
            point, detail = evaluate_mode(root, lock, m, s, d, sex, atac_q, len(tt["states"]))
            summary.append(point)
            draws_all.extend(detail)
            torch.cuda.empty_cache()
    frame = pd.DataFrame(summary)
    require(np.isfinite(frame[FIELDS]).all().all(), "Invalid translation metric")
    frame.to_csv(out / "summary.tsv", index=False, sep="\t")
    pd.DataFrame(draws_all).to_csv(out / "distribution.tsv", index=False, sep="\t")
    paths = [
        Path(__file__),
        Path(losses.__file__),
        Path(statistics.__file__),
        out / "distribution.tsv",
        out / "summary.tsv",
    ]
    write(
        out / "metric_lock.json",
        dict(
            translation=digest(lockfile),
            files={rel(p): digest(p) for p in paths},
        ),
    )
    return frame

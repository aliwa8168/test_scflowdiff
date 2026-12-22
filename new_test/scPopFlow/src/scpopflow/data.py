"""Development data for paired translation. No downstream files."""

import json
import os
from datetime import datetime
from pathlib import Path

import h5py
import numpy as np
import torch
from scipy.sparse import csr_matrix

from .bridge import bridge_features, fit_gshift, gshift_context, prepare
from .decoder import RFMHead
from .models import (CONTEXT_CELLS, FLOW_CELLS, LATENT_DIM, MODES,
                     SharedQuantitativeAE, observation_kinds)
from .statistics import build_modes, group_profiles
from .utils import (
    AE,
    ARM,
    DECODER_PLAN,
    FLOW,
    FLOW_PLAN,
    OUT,
    PACK,
    RESULTS,
    WEIGHTS,
    read,
    require_pack,
    verify_files,
    write,
)
from .utils import digest as sha

ROOT = Path(__file__).resolve().parent
FLOW_GROUPS = 8


def setup():
    if any((RESULTS / p).exists() for p in ("report.lock.json", "translation.lock.json")):
        raise RuntimeError("Training cannot overwrite a completed experiment.")
    for folder in (FLOW, ARM):
        folder.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(3)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(42)


def save(p, obj):
    tmp = p.with_suffix(".partial")
    torch.save(obj, tmp)
    os.replace(tmp, p)


def load(p):
    return torch.load(p, map_location="cpu", weights_only=False)


def status(phase, **fields):
    item = dict(
        time=datetime.now().astimezone().isoformat(),
        pid=os.getpid(),
        phase=phase,
        **fields,
    )
    write(OUT / "status.json", item)
    print(item, flush=True)


def record(p, **kw):
    with p.open("a", encoding="utf8") as f:
        f.write(json.dumps(kw, allow_nan=False) + "\n")


def tensor(x, dtype=None):
    return torch.as_tensor(x, device="cuda", dtype=dtype)


def verify():
    ref = read(AE / "references.json")
    if ref["pack"] != require_pack() or ref["sha256"] != sha(WEIGHTS / "ae.pt"):
        raise ValueError("Development inputs or encoder changed")
    verify_files(ref["files"])
    return dict(ref["files"])


class Development:
    def __init__(self):
        with h5py.File(PACK, "r") as f:
            self.meta = json.loads(f.attrs["manifest"])
            self.d = f["donor_index"][:].astype(np.int64)
            self.s = f["state_index"][:].astype(np.int64)
            self.ref = f["rna_reference_depth"][:]
        self.kinds = observation_kinds(self.meta)
        donors = self.meta["donors"]
        self.train = np.array([d["split"] == "train" for d in donors])
        self.sex = np.array([int(d["sex"] == "male") for d in donors])
        self.val = np.flatnonzero(~self.train)
        self.valid = np.flatnonzero(~self.train[self.d])
        self.S = len(self.meta["states"])
        self.widths = tuple(len(self.meta["axes"][m]) for m in MODES)
        self.key = self.d * self.S + self.s
        self.sizes = np.bincount(self.key, minlength=len(donors) * self.S).reshape(len(donors), -1)
        self.counts = self.sizes[self.val]
        self.group = np.searchsorted(self.val, self.d[self.valid]) * self.S + self.s[self.valid]
        if not (self.train.any() and len(self.val) and self.S > 0):
            raise ValueError("Invalid training/validation split")
        self.reference = tensor(
            self.ref[self.sex[self.d[self.valid]], self.s[self.valid]], torch.float32
        )
        self.raw = []

    def init_sampling(self):
        # Each split has its own sampling width. topk still needs room for padded draws.
        def columns(mask):
            return torch.arange(
                max(CONTEXT_CELLS, int(self.sizes[mask].max())), device=self.n.device
            )

        self.train_cols = columns(self.train)
        self.val_cols = torch.arange(
            max(len(self.train_cols), int(self.sizes[~self.train].max())),
            device=self.n.device,
        )

    def draw_cells(self, keys, n, k, gen, *, validation=False):
        # Independent random permutations within groups. Padded slots never enter a mean.
        cols = self.val_cols if validation else self.train_cols
        scores = torch.rand((*keys.shape, len(cols)), generator=gen, device=keys.device)
        scores.masked_fill_(cols >= n[..., None], -1.0)
        pos = scores.topk(k, sorted=True).indices
        pos = torch.where(pos < n[..., None], pos, 0)
        flat = self.offsets[keys][..., None] + pos
        return self.sorted_cells[flat.clamp_max(self.N - 1)]

    def ecosystem(self, d, source, gen, state=None, *, validation=False):
        n = self.n[d]
        key = d[:, None] * self.S + self.state_ids
        rows = self.draw_cells(key, n, CONTEXT_CELLS, gen, validation=validation)
        take = ((n + 1) // 2).clamp(max=CONTEXT_CELLS)
        x = self.z[rows + source[:, None, None] * self.N]
        mask = torch.arange(CONTEXT_CELLS, device=n.device) < take[..., None]
        means = (x * mask[..., None]).sum(2) / take.clamp_min(1)[..., None]
        observed = n > 0
        if state is not None:
            drop = torch.rand(n.shape, device="cuda", generator=gen) < 0.1
            observed = observed & (~drop | (self.state_ids == state[:, None]))
        residual = (means - self.center[source]) * observed[..., None]
        return residual, self.abundance[d], observed, source, self.sex_onehot[d]

    def pair(self, rng):
        d = int(rng.choice(self.pair_donors))
        s = int(rng.choice(self.pair_states[d]))
        peers = self.peers[s]
        return np.array([d, rng.choice(peers[peers != d])]), s


class Data(Development):
    def __init__(self):
        super().__init__()
        assert len(self.valid) == self.counts.sum()
        self.N = len(self.d)
        self.tr = np.flatnonzero(self.train)
        self.rows = np.split(
            np.argsort(self.key, kind="stable"), np.cumsum(self.sizes.ravel())[:-1]
        )
        self.n = tensor(self.sizes)
        self.train_donors = tensor(self.tr)
        self.sex_gpu = tensor(self.sex)
        self.sex_onehot = torch.stack((1 - self.sex_gpu, self.sex_gpu), 1).float()
        self.state_ids = torch.arange(self.S, device=self.n.device)
        self.init_sampling()
        self.offsets = tensor(np.cumsum(self.sizes.ravel()) - self.sizes.ravel())
        self.sorted_cells = tensor(np.argsort(self.key, kind="stable"))
        clr = np.log(self.sizes + 0.5)
        clr -= clr.mean(1, keepdims=True)
        self.clr = (clr - clr[self.train].mean(0)) / clr[self.train].std(0).clip(1e-8)
        self.abundance = tensor(np.stack([self.clr, np.log1p(self.sizes)], -1), torch.float32)
        self.ae = SharedQuantitativeAE(self.widths, self.kinds).cuda().eval().requires_grad_(False)
        self.ae.load_state_dict(load(WEIGHTS / "ae.pt")["model"])
        stats = load(AE / "stats.pt")
        self.mu, self.rms = [torch.stack([v[k] for v in stats]).cuda() for k in ("mean", "rms")]
        self.z = torch.empty((2 * self.N, LATENT_DIM), device="cuda")
        self.means = []
        self.center = []
        for m, name in enumerate(MODES):
            z = self.z[m * self.N : (m + 1) * self.N]
            raw = np.load(AE / f"{name}_latent.npy", mmap_mode="r")
            for i in range(0, self.N, 4096):
                z[i : i + 4096] = (tensor(raw[i : i + 4096].copy()) - self.mu[m]) / self.rms[m]
            v = torch.zeros((self.sizes.size, LATENT_DIM), device="cuda", dtype=torch.float64)
            for i in range(0, self.N, 8192):
                v.index_add_(0, tensor(self.key[i : i + 8192]), z[i : i + 8192].double())
            v = v.view(-1, self.S, LATENT_DIM)
            self.means.append((v / self.n.clamp_min(1)[..., None]).float())
            self.center.append(
                (v[self.train_donors].sum(0) / self.n[self.train_donors].sum(0)[:, None]).float()
            )
        self.means = torch.stack(self.means)
        self.center = torch.stack(self.center)
        self.peers = [np.flatnonzero(self.train & (self.sizes[:, s] >= 20)) for s in range(self.S)]
        self.pair_states = [
            np.flatnonzero((row >= 20) & (np.array(list(map(len, self.peers))) >= 2))
            for row in self.sizes
        ]
        self.pair_weight = tensor([1 / max(1, len(v)) for v in self.pair_states], torch.float32)
        self.valid_states = [np.flatnonzero(row >= 2) for row in self.sizes]

        self.flow_donors = self.tr[[len(self.valid_states[d]) > 0 for d in self.tr]]
        self.pair_donors = self.tr[[len(self.pair_states[d]) > 0 for d in self.tr]]

    @staticmethod
    def flow_plan():
        return FLOW_PLAN

    @staticmethod
    def decoder_plan():
        return DECODER_PLAN

    def sample(self, rng, gen, validation=None):
        if validation is None:
            ds = rng.choice(self.flow_donors, 2 * FLOW_GROUPS)
            states = [rng.choice(self.valid_states[d]) for d in ds]
            modes = np.arange(len(ds)) % 2
        else:
            ds, states, modes = validation.T
        sizes = np.minimum(FLOW_CELLS, self.sizes[ds, states])
        d, s, src = map(tensor, (ds, states, modes))
        n = self.n[d, s]

        def draw(m):
            rows = self.draw_cells(d * self.S + s, n, FLOW_CELLS, gen, validation=validation is not None)
            return self.z[rows + m[:, None] * self.N] - self.means[m, d, s][:, None]

        x, y = draw(src), draw(1 - src)
        features = self.ecosystem(
            d,
            src,
            gen,
            s if validation is None else None,
            validation=validation is not None,
        )
        meta = torch.cat([self.sex_onehot[d], (n > 0).float()[:, None]], 1)
        t = torch.rand(len(d), device="cuda", generator=gen)
        return features, x, y, t, s, src, meta, sizes


def training_keys(db, rows):
    """Map logical cells to the compact training donor x state axis."""
    donors = db.d[rows]
    if not db.train[donors].all():
        raise ValueError("Non-training donor in count cache")
    return (np.cumsum(db.train)[donors] - 1) * db.S + db.s[rows]


def profile_scale(raw, sizes, training):
    """Freeze per-state feature scales using training donors only."""
    scales = []
    for state in range(sizes.shape[1]):
        keep = training & (sizes[:, state] >= 20)
        if keep.sum() < 2:
            keep = training & (sizes[:, state] > 0)
        block = raw[keep, state].astype(np.float64)
        scales.append(block.std(0, ddof=1) if len(block) > 1 else np.zeros(raw.shape[-1]))
    return np.stack(scales)


def prepare_counts(db, m):
    """Build targets from the pack, so reusing AE/Flow never imports stale group means."""
    rows = np.flatnonzero(db.train[db.d])
    keys = training_keys(db, rows)
    sizes = db.sizes[db.train]
    width = db.widths[m]
    with h5py.File(PACK) as f:
        h = f[MODES[m]]
        depth = h["depth"][:].astype("d")
        x = csr_matrix(
            (h["data"][:], h["indices"][:], h["indptr"][:]),
            shape=tuple(h.attrs["shape"]),
        )
    binary = db.kinds[m] == "binary"
    raw = group_profiles(x, depth, db.key, db.sizes, MODES[m], binary=binary).astype("f")
    raw[db.sizes == 0] = np.nan
    sd = profile_scale(raw, db.sizes, db.train)
    x, depth = x[rows], depth[rows]
    sums = np.zeros((sizes.size, width), np.float64)
    sq = np.zeros_like(sums)
    maxima = np.empty(len(rows), np.float64)
    for start in range(0, len(rows), 8192):
        part = slice(start, start + 8192)
        y = x[part].astype("d")
        if not binary:
            y.data /= np.repeat(depth[part], np.diff(y.indptr))
        maxima[part] = y.max(axis=1).toarray().ravel()
        unique, inv = np.unique(keys[part], return_inverse=True)
        mat = csr_matrix(
            (np.ones(len(inv)), (inv, np.arange(len(inv)))),
            shape=(len(unique), len(inv)),
        )
        sums[unique] += (mat @ y).toarray()
        np.square(y.data, out=y.data)
        sq[unique] += (mat @ y).toarray()
    n = sizes.reshape(-1, 1)
    linear = (sums / n.clip(1)).reshape(*sizes.shape, width).astype("f")
    assert np.isfinite(linear).all() and linear.min() >= 0 and linear.max() <= 1
    var = ((sq - sums**2 / n.clip(1)) / (n - 1).clip(1)).clip(0).reshape(*sizes.shape, width)
    pool, tail = [], []
    harmonic = np.ones((2, db.S))
    for s in range(db.S):
        valid = sizes[:, s] >= 20
        if not valid.any():
            valid = sizes[:, s] >= 2
        if not valid.any():
            raise ValueError("State has no training variability")
        pool.append(var[valid, s].mean(0))
        same = db.s[rows] == s
        tail.append(np.quantile(maxima[same], 0.999))
        if binary:
            continue
        for sex in (0, 1):
            use = same & (db.sex[db.d[rows]] == sex)
            harmonic[sex, s] = 1 / (1 / depth[use if use.any() else same]).mean()
    stats = [tensor(np.asarray(v, dtype="f")) for v in (var, pool, harmonic, tail)]
    return (x, np.arange(len(rows)), depth), tensor(linear), stats, raw, tensor(sd, torch.float32)


class Groups:
    def __init__(self, db):
        self.db = db
        db.gshift_mean, db.gshift_basis = fit_gshift(
            db.means, db.center, db.n > 0, db.train_donors
        )
        self.rep = []
        self.train_rows = np.flatnonzero(db.train[db.d])
        self.tridx = tensor(np.cumsum(db.train) - 1)
        self.rank = np.cumsum(db.train[db.d]) - 1
        self.available = [np.flatnonzero(row > 0) for row in db.sizes]
        self.reference = tensor(db.ref, torch.float32)
        self.raw, self.prior, self.res, self.counts, self.panel = [], [], [], [], []
        self.truth, self.sd, self.stats = [], [], []
        self.banks = []
        info = read(FLOW / "cache.json")
        assert info["flow"] == read(FLOW / "locked.json")["sha256"] == sha(WEIGHTS / "flow.pt")
        for m, name in enumerate(MODES):
            path = FLOW / (name + ".pt")
            assert sha(path) == info["files"][path.name]
            item = torch.load(path, mmap=True, map_location="cpu", weights_only=False)
            assert item["flow"] == info["flow"] and item["center_error"] < 1e-5
            self.res.append(item["residual"].numpy())
            src = 1 - m
            ctx = gshift_context(db.means[src], db.center[src], db.n > 0,
                                 db.gshift_mean[src], db.gshift_basis[src])
            raw = bridge_features(db.means[src], ctx, db.abundance, db.sex_onehot)
            self.raw.append(raw)
            prior, bank = prepare(db, m, raw)
            self.prior.append(prior)
            self.banks.append(bank)
            count, linear, stats, truth, sd = prepare_counts(db, m)
            db.raw.append(truth)
            self.stats.append(stats)
            self.counts.append(count)
            self.panel.append(linear)
            self.truth.append(tensor(truth[db.train], torch.float32))
            self.sd.append(sd)
            self.rep.append(build_modes(db, self, m))

    def heads(self):
        return (
            torch.nn.ModuleList(
                [
                    RFMHead(self.db, m, self.prior[m], self.banks[m])
                    for m in (0, 1)
                ]
            )
            .cuda()
            .eval()
        )

    def endpoints(self, m, ids):
        return tensor(self.res[m][ids])

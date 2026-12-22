"""Frozen source-only inference for paired modalities, independent of training data and labels."""

from types import SimpleNamespace

import numpy as np
import torch
from scipy.sparse import csr_matrix

from .bridge import bridge_features, gshift_context
from .decoder import restore_heads
from .losses import readout
from .models import (CONTEXT_CELLS, ECO_WIDTH, LATENT_DIM, MODES, TOKENS,
                     TOKEN_WIDTH, BatchedHeun, EcoFlow, SharedQuantitativeAE)
from .utils import MODEL, WEIGHTS, read, require, verify


def tensor(x, dtype=None):
    return torch.as_tensor(x, device="cuda", dtype=dtype)


def load_bundle():
    """Load the scPopFlow bundle without training files or donor identifiers."""
    spec = read(WEIGHTS / "manifest.json")
    for name in ("ae.pt", "flow.pt", "preprocess.npz"):
        verify(WEIGHTS / name, spec[name]["sha256"])

    def restore(name):
        ck = torch.load(WEIGHTS / name, map_location="cpu", weights_only=True)
        require(ck["step"] == spec[name]["step"], "Unexpected checkpoint")
        return ck

    with np.load(WEIGHTS / "preprocess.npz", allow_pickle=False) as data:
        db = SimpleNamespace(**{key: data[key] for key in data.files})
    for key in ("mu", "rms", "center"):
        setattr(db, key, tensor(getattr(db, key)))
    db.rfm_context = str(db.rfm_context)
    require(db.rfm_context == "gshift", "Expected a gshift projection")
    db.gshift_mean = tensor(db.gshift_mean)
    db.gshift_basis = tensor(db.gshift_basis)
    db.widths = tuple(len(getattr(db, m)) for m in MODES)
    db.kinds = tuple(db.kinds)
    db.ae = SharedQuantitativeAE(db.widths, db.kinds).cuda().eval().requires_grad_(False)
    db.ae.load_state_dict(restore("ae.pt")["model"])
    net = EcoFlow(len(db.states)).cuda().eval().requires_grad_(False)
    net.load_state_dict(restore("flow.pt")["ema"])
    meta = spec["decoder.pt"]
    verify(WEIGHTS / "decoder.pt", meta["sha256"])
    ck = restore("decoder.pt")
    require(
        meta["model"] == MODEL
        and ck["passed"]
        and ck["step"] == meta["step"]
        and ck["version"] == meta["protocol"],
        "Wrong decoder artifact",
    )
    return db, net, restore_heads(db, ck["ema"])


class Translator:
    """CUDA inference. Use one instance for sequential predictions in either direction."""

    def __init__(self):
        if not torch.cuda.is_available():
            raise RuntimeError("The Heun solver requires a CUDA-enabled PyTorch installation")
        self.db, self.net, self.heads = load_bundle()
        self.solver = BatchedHeun(self.net.flow)

    @torch.inference_mode()
    def predict(self, source, counts, depth, donor, state, sex=None, *, features, destination=None, return_panel=True):
        """Return [donor,state,feature] aggregates. Optional destination receives all cell rates in input order.

        With return_panel=False only stream to destination and skip molecular readout.
        Donor and state codes are zero based. sex has one entry per donor, female=0, male=1.
        May be omitted for a model trained without a sex annotation.
        Input features must exactly follow the corresponding axis in preprocess.npz.
        Preserve cohort and row order to reproduce the seeded source context.
        """
        db = self.db
        n_states = len(db.states)
        src = MODES.index(source)
        m = 1 - src
        require(
            np.array_equal(features, getattr(db, source)),
            "Incorrect source feature order",
        )
        counts = csr_matrix(counts)
        d, s = map(np.asarray, (donor, state))
        if sex is None:
            require(getattr(db, "sex_placeholder", False), "Missing sex for a sex-conditioned model")
            sex = np.zeros(len(np.unique(d)), dtype=np.int64)
        sex_code = np.asarray(sex)
        depth = np.asarray(depth)
        N, D = len(d), len(sex_code)
        require(
            N > 0
            and D > 0
            and d.shape == s.shape == depth.shape == (N,)
            and sex_code.shape == (D,),
            "Inconsistent shapes",
        )
        require(
            all(a.dtype.kind in "iu" for a in (d, s, sex_code)),
            "Codes must be integer arrays",
        )
        d, s, sex_code = [a.astype(np.int64) for a in (d, s, sex_code)]
        require(
            np.array_equal(np.unique(d), np.arange(D))
            and s.min() >= 0
            and s.max() < n_states
            and np.isin(sex_code, [0, 1]).all(),
            "Invalid donor/state/sex codes",
        )
        require(
            counts.shape == (N, db.widths[src])
            and np.isfinite(counts.data).all()
            and (counts.data >= 0).all()
            and np.isfinite(depth).all()
            and (depth > 0).all(),
            "Invalid source counts or depth",
        )
        if not return_panel and destination is None:
            raise ValueError("Streaming predictions require a destination")
        if destination is not None:
            require(
                destination.shape == (N, db.widths[m]) and destination.dtype == np.float32,
                "Invalid rate buffer",
            )
        net, heads, solver = self.net, self.heads, self.solver
        key = d * n_states + s
        sex = tensor(sex_code)
        onehot = torch.stack((1 - sex, sex), 1).float()
        n = np.bincount(key, minlength=D * n_states).reshape(D, n_states)
        masks = tensor(n) > 0
        idx = tensor(key)
        z = torch.empty((N, LATENT_DIM), device="cuda")
        for i in range(0, N, solver.batch):
            sl = slice(i, i + solver.batch)
            v = db.ae.encode(
                src, tensor(counts[sl].toarray(), torch.float32), tensor(depth[sl], torch.float32)
            )
            z[sl] = (v - db.mu[src]) / db.rms[src]
        del counts

        def means(z):
            acc = z.new_zeros((n.size, LATENT_DIM), dtype=torch.float64)
            for i in range(0, N, 8192):
                acc.index_add_(0, idx[i : i + 8192], z[i : i + 8192].double())
            return (acc / tensor(n.ravel()).clamp_min(1)[:, None]).float()

        mu = means(z)
        order = np.argsort(key, kind="stable")
        groups = np.split(order, n.ravel().cumsum()[:-1])
        clr = np.log(n + 0.5)
        clr -= clr.mean(1, keepdims=True)
        clr = (clr - db.clr_mean) / db.clr_std
        ab = tensor(np.stack((clr, np.log1p(n)), -1), torch.float32)
        mode = torch.full_like(sex, src)

        def encode(v):
            lo, gl = net.eco(
                (v.view(D, n_states, LATENT_DIM) - db.center[src]) * masks[..., None],
                ab,
                masks,
                mode,
                onehot,
            )
            return torch.cat([lo, gl[:, None].expand(-1, n_states, -1)], -1)

        local = mu.view(D, n_states, LATENT_DIM)
        context = gshift_context(local, db.center[src], masks,
                                 db.gshift_mean[src], db.gshift_basis[src])
        raw = bridge_features(local, context, ab, onehot).flatten(0, 1)
        # Sample the Flow context in stable donor/state order with one RNG stream.
        gen = torch.Generator(device="cuda").manual_seed(1024 + src)
        width = max(int(db.width), int(n.max()), CONTEXT_CELLS)
        scores = torch.rand((n.size, width), device="cuda", generator=gen)
        lengths = tensor(n.ravel())[:, None]
        scores.masked_fill_(torch.arange(width, device="cuda") >= lengths, -1.0)
        pos = scores.topk(CONTEXT_CELLS, sorted=True).indices
        take = ((lengths + 1) // 2).clamp(max=CONTEXT_CELLS)
        start = tensor(n.ravel().cumsum() - n.ravel())[:, None]
        row = tensor(order)[(start + pos).clamp_max(N - 1)]
        half = (z[row] * (torch.arange(CONTEXT_CELLS, device="cuda") < take)[..., None]).sum(
            1
        ) / take.clamp_min(1)
        del scores
        ctx = encode(half).flatten(0, 1)
        y = torch.empty_like(z)
        for i in range(0, N, solver.batch):
            rows = tensor(order[i : i + solver.batch])
            ids = idx[rows]
            x = z[rows] - mu[ids]
            info = torch.cat([onehot[ids // n_states], x.new_ones((len(x), 1))], 1)
            y[rows] = solver(
                x.reshape(-1, TOKENS, TOKEN_WIDTH),
                ctx[ids, :ECO_WIDTH],
                ctx[ids, ECO_WIDTH:],
                ids % n_states,
                torch.full_like(ids, src),
                info,
                torch.arange(len(rows), device="cuda"),
            ).flatten(1)
        drift = means(y)
        for i in range(0, N, 8192):
            y[i : i + 8192] -= drift[idx[i : i + 8192]]
        require(float(means(y).abs().max()) < 1.0e-5, "Residual centering")
        del z
        if return_panel:
            panel = np.full((n.size, db.widths[m]), np.nan, dtype="f")
        nonempty = np.flatnonzero(n.ravel())
        max_mass = 0.0
        for g in nonempty:
            ids = groups[g]
            state = int(g % n_states)
            r = heads[m](y[tensor(ids)], [len(ids)], raw[g : g + 1], tensor([state]), True)
            rates = r.contiguous()
            require(
                bool(torch.isfinite(rates).all()) and float(rates.min()) >= 0 and float(rates.max()) <= 1,
                "Invalid rates",
            )
            if destination is not None:
                destination[ids] = rates.cpu().numpy()
            if not return_panel:
                continue
            max_mass = max(max_mass, float(rates.double().sum(1).max()))
            ref = None if m else tensor(db.ref, torch.float32)[sex[g // n_states], state].expand(len(ids))
            b = readout(rates, [len(ids)], heads[m].kind, ref, order=32)
            panel[g] = b[0].cpu().numpy()
        if not return_panel:
            return None
        require(np.isfinite(panel[nonempty]).all(), "Invalid group")
        return panel.reshape(D, n_states, -1), max_mass

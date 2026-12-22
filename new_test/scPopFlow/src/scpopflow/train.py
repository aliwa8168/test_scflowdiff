"""Fit scPopFlow state offsets and target decoders with fixed RFM population centers."""

import copy
import math
import shutil
import time

import numpy as np
import torch

from .data import (
    ARM,
    FLOW,
    ROOT,
    Data,
    Groups,
    load,
    read,
    record,
    save,
    setup,
    sha,
    status,
    tensor,
    verify,
    write,
)
from .losses import paired_losses, readout
from .models import MODES
from .utils import (AE, BASE, CONFIG, DEFAULTS, MODEL, OUT, REUSE_BACKBONE, WEIGHTS,
                    decoder_selection, rel, require, verify as verify_file)


def validation_score(db, rep, panel, m):
    """Molecular selection objective. Return only the scalar used by the optimizer loop."""
    target = db.raw[m][db.val]
    n = db.counts
    d, s = np.where(n >= 20)
    if not len(d):
        raise ValueError("No validation group with at least 20 cells")
    w = 1.0 / np.bincount(d)[d]
    w /= w.sum()
    x, y = panel[d, s].astype("d"), target[d, s].astype("d")

    def energy(a):
        return w @ np.einsum("ij,ij->i", a, a)

    total = energy(x - y)
    for j in np.unique(s):
        keep = s == j
        for arr in (x, y):
            arr[keep] -= np.average(arr[keep], axis=0, weights=w[keep])
    denom = energy(y)
    err = energy(x - y)
    if denom <= 1e-20:
        # A single validation donor cannot define between-donor variation.
        return float(total / max(energy(target[d, s].astype("d")), 1e-20))
    error = err / denom
    cosine = w @ np.einsum("ij,ij->i", x, y) / max(1e-25, math.sqrt(energy(x) * denom))
    center_peaks = m and getattr(db, "kinds", ["rate", "rate"])[m] != "binary"
    if center_peaks:
        x -= x.mean(1, keepdims=True)
        y -= y.mean(1, keepdims=True)
        if energy(y) > 1e-20:
            error = 0.5 * (error + energy(x - y) / energy(y))
    num = np.zeros(len(db.val))
    den = np.zeros_like(num)
    for j in range(n.shape[1]) if rep is not None else ():
        valid = n[:, j] >= 20
        weights = rep["weight"][j]
        if not valid.any() or not weights.any():
            continue
        delta = (panel[valid, j] - target[valid, j]).astype("d")
        if center_peaks:
            delta -= delta.mean(1, keepdims=True)
        num[valid] += ((delta @ rep["basis"][j]) ** 2) @ weights
        den[valid] += 1
    has_rep = bool((den > 0).any())
    repeat = float(np.mean(num[den > 0] / den[den > 0])) if has_rep else 0.0
    value = (
        0.4 * error
        + 0.2 * (1 - cosine)
        + 0.2 * math.log1p((total - err) / denom)
        + 0.2 * math.log1p(repeat)
    )
    if not has_rep:
        value /= 0.8
    if not math.isfinite(value):
        raise ValueError("Non-finite validation objective")
    return float(value)


class Validation:
    def __init__(self, groups):
        self.g = groups
        db = groups.db
        self.rep = [None if r is None else {k: v.cpu().numpy() for k, v in r.items()} for r in groups.rep]

        self.batches = []
        order = np.argsort(db.group, kind="stable")
        blocks = np.split(order, np.cumsum(db.counts.flatten())[:-1])
        nonempty = np.flatnonzero(db.counts.flatten())
        # Keep whole groups together. Bound temporary logits on wide feature sets.
        i = 0
        while i < len(nonempty):
            end = i + 1
            cells = len(blocks[nonempty[i]])
            while end < min(i + 8, len(nonempty)):
                cells += len(blocks[nonempty[end]])
                if cells * max(db.widths) > 64 * 1024 * 1024:
                    break
                end += 1
            keys = nonempty[i:end]
            i = end
            pos = np.concatenate([blocks[j] for j in keys])
            self.batches.append(
                (
                    pos,
                    db.valid[pos],
                    [len(blocks[j]) for j in keys],
                    tensor(db.val[keys // db.S]),
                    tensor(keys % db.S),
                    tensor(keys),
                )
            )

    @torch.inference_mode()
    def __call__(self, heads, step, *, check=False):
        db = self.g.db
        start = time.perf_counter()
        scores = {}
        for m, name in enumerate(MODES):
            sums = torch.zeros((db.counts.size, db.widths[m]), dtype=torch.float64, device="cuda")
            head = heads[m]
            for pos, ids, sizes, d, s, keys in self.batches:
                r = head(self.g.endpoints(m, ids), sizes, self.g.raw[m][d, s], s, check)
                dep = None if m else db.reference[tensor(pos)]
                sums[keys] = readout(r, sizes, head.kind, dep, order=32)
            panel = sums.cpu().numpy().reshape(*db.counts.shape, -1)
            panel[db.counts == 0] = np.nan
            panel = panel.astype("f")
            assert np.isfinite(panel[db.counts > 0]).all()
            scores[name] = validation_score(db, self.rep[m], panel, m)
        return dict(
            step=step,
            passed=True,
            validation=scores,
            score=float(np.mean(list(scores.values()))),
            seconds=time.perf_counter() - start,
        )


def weighted_loss(terms, weights):
    """Apply the coefficients for one target modality."""
    if terms.keys() != weights.keys():
        raise ValueError("Decoder losses and weights differ")
    return sum(value * weights[name] for name, value in terms.items())


class Fit:
    def __init__(self, g, config):
        setup()
        self.g = g
        self.plan = g.db.decoder_plan()
        self.heads = g.heads()
        self.avg = copy.deepcopy(self.heads).requires_grad_(False)
        self.rng = [np.random.default_rng(1200 + m) for m in (0, 1)]
        self.weights = config
        self.opt = []
        for h in self.heads:
            self.opt.append(
                torch.optim.AdamW(
                    [p for p in h.parameters() if p.requires_grad],
                    weight_decay=0.01,
                    lr=5e-5,
                    betas=(0.9, 0.95),
                    fused=True,
                )
            )

    def update(self, m, step):
        head = self.heads[m]
        opt = self.opt[m]
        opt.zero_grad(set_to_none=True)
        losses = paired_losses(self.g, head, m, self.rng[m])
        loss = weighted_loss(losses, self.weights[MODES[m]])
        loss.backward()
        params = list(head.parameters())
        grad = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        opt.param_groups[0]["lr"] = self.plan.lr(step, 5e-5, 2.5e-6)
        opt.step()
        with torch.no_grad():
            torch._foreach_lerp_(list(self.avg[m].parameters()), params, 0.01)
        return {k: v.detach() for k, v in dict(loss=loss, grad=grad, **losses).items()}

    def state(self):
        return dict(
            model=self.heads.state_dict(),
            ema=self.avg.state_dict(),
            opt=[o.state_dict() for o in self.opt],
            rng=[r.bit_generator.state for r in self.rng],
            cuda=torch.cuda.get_rng_state(),
        )

    def restore(self, ck):
        self.heads.load_state_dict(ck["model"])
        self.avg.load_state_dict(ck["ema"])
        for o, c in zip(self.opt, ck["opt"]):
            o.load_state_dict(c)
        for r, c in zip(self.rng, ck["rng"]):
            r.bit_generator.state = c
        torch.cuda.set_rng_state(ck["cuda"])


def reuse_backbone():
    """Copy only the two locked checkpoints. Read precomputed inputs from the source run."""
    WEIGHTS.mkdir(parents=True, exist_ok=True)
    for folder, name in ((AE, "ae.pt"), (FLOW, "flow.pt")):
        source = BASE / "weights" / name
        dest = WEIGHTS / name
        expected = read(folder / "locked.json")["sha256"]
        verify_file(source, expected)
        if not dest.exists():
            tmp = dest.with_suffix(".partial")
            shutil.copyfile(source, tmp)
            verify_file(tmp, expected)
            tmp.replace(dest)
        verify_file(dest, expected)
    flow = read(FLOW / "protocol.json")
    require(flow["ae"] == sha(WEIGHTS / "ae.pt") and
            flow["pack"] == read(AE / "references.json")["pack"], "Flow inputs changed")


def register(db, coefficients):
    files = verify()
    for p in [
        *(
            ROOT / name
            for name in (
                "bridge.py",
                "statistics.py",
                "decoder.py",
                "losses.py",
                "train.py",
                "data.py",
                "models.py",
                "utils.py",
            )
        ),
        CONFIG,
        FLOW / "protocol.json",
        FLOW / "locked.json",
        WEIGHTS / "flow.pt",
        FLOW / "cache.json",
    ]:
        files[rel(p)] = sha(p)
    spec = dict(
        **db.decoder_plan().protocol(),
        pack=db.meta["id"],
        ae=sha(WEIGHTS / "ae.pt"),
        seed=42,
        panel=list(db.widths),
        split=[len(db.tr), len(db.val)], agop=db.agop, kinds=db.kinds,
        files=files,
        selection="Minimum EMA molecular validation score per target. Tie earliest. No downstream outcomes.",
        loss="Target-specific weights. Normalized profile divergence and Poisson RNA measurement.",
        coefficients=coefficients,
        atac_aggregation="cell_mean_probability" if db.kinds[1] == "binary" else "log1p_cpm_mean_cell_rate",
        rfm_context="gshift",
        gshift_dim=db.gshift_basis.shape[-1],
        model=MODEL,
    )
    protocol = OUT / "protocol.json"
    if protocol.exists():
        require(read(protocol) == spec, "Decoder protocol changed")
    else:
        write(protocol, spec)
    return sha(protocol)


def train(groups, screen, calibration, version):
    plan = groups.db.decoder_plan()
    fit = Fit(groups, calibration)
    resume = ARM / "resume.pt"
    start = 0
    history = []
    selected = {}
    if resume.exists():
        ck = load(resume)
        assert ck["version"] == version
        fit.restore(ck)
        start, history = ck["step"], ck["history"]
        selected = ck["selected"]
        del ck
    tick = time.perf_counter()
    buf = [[], []]
    for step in plan.steps(start, history):
        for m in (0, 1):
            buf[m].append(fit.update(m, step))
        if step in (1, 100, 300) or step % 500 == 0 or step % plan.interval == 0:
            log = {}
            for name, q in zip(MODES, buf):
                log[name] = {k: float(torch.stack([x[k] for x in q]).mean()) for k in q[0]}
                q.clear()
            row = dict(
                step=step,
                seconds=time.perf_counter() - tick,
                lr=plan.lr(step, 5e-5, 2.5e-6),
                peak_mib=torch.cuda.max_memory_allocated() / 2**20,
                **log,
            )
            record(ARM / "train.jsonl", **row)
            status("decoder_train", **row)
        if step % plan.interval == 0:
            row = screen(fit.avg, step)
            row["shift_rms"] = {
                name: float(h.state_shift.square().mean().sqrt())
                for name, h in zip(MODES, fit.avg)
            }
            plan.observe(history, row)
            best = decoder_selection(history)
            for m, name in enumerate(MODES):
                if best["step"][name] == step:
                    selected[name] = {
                        k: v.to("cpu", copy=True) for k, v in fit.avg[m].state_dict().items()
                    }
            write(ARM / "validation.json", history)
            save(resume, dict(step=step, version=version, history=history,
                              selected=selected, **fit.state()))
            status("decoder_validate", **row)
    require(history[-1]["step"] == plan.max_steps, "Incomplete decoder training")
    best = decoder_selection(history)
    for m, name in enumerate(MODES):
        fit.avg[m].load_state_dict(selected[name])
    replay = screen(fit.avg, best["step"], check=True)
    for name in MODES:
        require(abs(replay["validation"][name] - best["validation"][name]) < 1e-6,
                f"Selected {name} checkpoint does not reproduce its validation score")
    best.update(passed=True, steps_run=plan.max_steps,
                shift_rms={k: float(v["state_shift"].square().mean().sqrt())
                           for k, v in selected.items()})
    save(WEIGHTS / "decoder.pt", dict(ema=fit.avg.state_dict(), version=version, **best))
    write(ARM / "validation.json", history)
    files = {"decoder.pt": sha(WEIGHTS / "decoder.pt")}
    write(
        ARM / "locked.json",
        dict(
            best,
            arm=MODEL,
            ae=sha(WEIGHTS / "ae.pt"),
            pack=groups.db.meta["id"],
            protocol_sha256=version,
            files=files,
            sha256=files["decoder.pt"],
        ),
    )
    status("translation_locked", **best)


def publish(db):
    train = db.train
    arr = dict(
        mu=db.mu.cpu().numpy(),
        rms=db.rms.cpu().numpy(),
        center=db.center.cpu().numpy(),
        ref=db.ref,
        width=int(db.sizes[db.train].max()),
        states=np.array(db.meta["states"]),
        sex_placeholder=all(d["sex"] == "unknown" for d in db.meta["donors"]),
        atac_q=np.nan if db.meta["atac_q"] is None else db.meta["atac_q"], kinds=db.kinds, dataset=db.meta["dataset"], agop=db.agop,
        **{m: np.asarray(v) for m, v in db.meta["axes"].items()},
    )
    clr = np.log(db.sizes + 0.5)
    clr -= clr.mean(1, keepdims=True)
    arr.update(clr_mean=clr[train].mean(0), clr_std=clr[train].std(0).clip(1e-8))
    arr.update(rfm_context="gshift", gshift_mean=db.gshift_mean.cpu().numpy(),
               gshift_basis=db.gshift_basis.cpu().numpy())
    prep = WEIGHTS / "preprocess.npz"
    tmp = prep.with_suffix(".tmp.npz")
    np.savez(tmp, **arr)
    tmp.replace(prep)
    manifest = {"preprocess.npz": dict(sha256=sha(prep))}
    for name, folder in (("ae.pt", AE), ("flow.pt", FLOW), ("decoder.pt", ARM)):
        lock = read(folder / "locked.json")
        require(lock["sha256"] == sha(WEIGHTS / name), name)
        manifest[name] = {key: lock[key] for key in ("step", "steps_run", "sha256")}
    manifest["decoder.pt"].update(model=MODEL, protocol=sha(OUT / "protocol.json"))
    write(WEIGHTS / "manifest.json", manifest)
    status(
        "release_locked",
        steps=[manifest[k]["step"] for k in ("ae.pt", "flow.pt", "decoder.pt")],
    )


def main():
    if (WEIGHTS / "manifest.json").exists():
        from .utils import verify_release

        verify_release()
        return
    setup()
    require(
        sha(FLOW / "protocol.json") == read(FLOW / "locked.json")["version"],
        "Flow protocol changed",
    )
    if REUSE_BACKBONE:
        reuse_backbone()
    status("fit_rfm")
    db = Data()
    plan = db.decoder_plan()
    coefficients = DEFAULTS["coefficients"]
    groups = Groups(db)
    version = register(groups.db, coefficients)
    if not (ARM / "locked.json").exists():
        status("decoder_start", **plan.protocol(), context="gshift",
               agop=db.agop, atac_rep=coefficients["atac"]["rep"])
        train(groups, Validation(groups), coefficients, version)
    publish(groups.db)


if __name__ == "__main__":
    main()

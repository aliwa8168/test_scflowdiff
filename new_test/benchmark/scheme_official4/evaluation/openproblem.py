"""Donor-held-out BMMC evaluation. Only donor/state summaries are persisted."""
from pathlib import Path
import json

import h5py
import numpy as np
import pandas as pd
from scipy import sparse
import torch

from scpopflow.inference import Translator
import aggregate
from scpopflow.prepare import MODES, open_layout, open_counts, raw_identity
from scpopflow.utils import (
    CACHE, OPEN, PACK, PAIRED, RESULTS, WEIGHTS, digest, manifest, read, require,
    require_pack, verify_release, verify_files, write,
)
from . import translation
from .translation import frechet, mmd, profile_pcc


def real_profiles(x, d, s, nd, ns):
    out, n = aggregate.observed(x, d, s, nd, ns, strict=True)
    return np.log1p(1e4 * out), n


def reference(pack, m):
    meta = json.loads(pack.attrs["manifest"])
    di, si = pack["donor_index"][:], pack["state_index"][:]
    train = np.flatnonzero([p["split"] == "train" for p in meta["donors"]])
    use = np.flatnonzero(np.isin(di, train))
    a = pack[m]
    counts = sparse.csr_matrix((a["data"][:], a["indices"][:], a["indptr"][:]),
                               shape=tuple(a.attrs["shape"]))
    z, n = real_profiles(counts[use], np.searchsorted(train, di[use]), si[use],
                         len(train), len(meta["states"]))
    x = z[n >= 20]
    # Dual PCA avoids a 36553 x 36553 covariance matrix.
    mu = x.mean(0)
    x -= mu
    eig, u = np.linalg.eigh(x @ x.T)
    cols = np.flatnonzero(eig > eig.max() * 1e-10)[-50:][::-1]
    require(len(cols) >= 2, "Insufficient training rank")
    v = x.T @ (u[:, cols] / np.sqrt(eig[cols]))
    bw = float(2 * eig[cols].sum() / (len(x) - 1))
    return mu, v, bw


def scores(real, pred, n, ref):
    mu, v, bw = ref
    keep = n >= 20
    require(keep.sum() >= 2, "Not enough held-out groups")
    a, b = [(z[keep] - mu) @ v for z in (real, pred)]
    bulk, ct = profile_pcc(pred, real, n)
    row = dict(groups=int(keep.sum()), pcs=len(v.T),
               mmd2=mmd(torch.from_numpy(a), torch.from_numpy(b), bw),
               fd=frechet(a, b), bulk_pcc=float(bulk), ct_pcc=float(ct))
    require(np.isfinite(list(row.values())).all(), "Invalid translation score")
    return row


@torch.inference_mode()
def main():
    require(OPEN, "Set SCPOPFLOW_DATASET=openproblem")
    verify_release()
    lock = RESULTS / "translation.lock.json"
    code = {p.name: digest(p) for p in (Path(__file__), Path(translation.__file__), Path(aggregate.__file__))}
    if lock.exists():
        record = read(lock)
        require(record["code"] == code, "OpenProblems evaluator changed")
        verify_files(record["files"])
        return
    require_pack()
    identity = raw_identity()
    require(identity == read(CACHE / "development.json")["inputs"], "Changed input")
    out = RESULTS / "translation"
    out.mkdir(exist_ok=True, parents=True)
    model = Translator()
    records, files = [], [WEIGHTS / "manifest.json", CACHE / "development.json"]
    with h5py.File(PACK) as pack, h5py.File(PAIRED) as raw:
        meta = json.loads(pack.attrs["manifest"])
        axes, states, dev, (people, rows, d, s) = open_layout(raw)
        require(meta["donors"] == dev[0] and meta["states"] == states and meta["axes"] == axes
                and not np.intersect1d(pack["paired_row"][:], rows).size, "Split mismatch")
        require(model.db.states.tolist() == states and all(
            getattr(model.db, m).tolist() == axes[m] for m in MODES), "Model axes mismatch")
        sex = np.array([int(p["sex"] == "male") for p in people])
        for src, tgt in (MODES, MODES[::-1]):
            x, depth = open_counts(raw["mod/" + src], src, rows)
            groups = aggregate.GroupPanel(d, s, len(people), len(states), len(axes[tgt]), strict=True)
            model.predict(src, x, depth, d, s, sex, features=axes[src],
                          destination=groups, return_panel=False)
            pred = groups.logged()
            del x, groups
            measured, _ = open_counts(raw["mod/" + tgt], tgt, rows)
            real, n = real_profiles(measured, d, s, len(people), len(states))
            del measured
            ref = reference(pack, tgt)
            record = scores(real, pred, n, ref)
            records.append(dict(source=src, target=tgt, **record))
            path = out / (tgt + "_profiles.npz")
            np.savez_compressed(path, pred=pred, real=real, counts=n,
                                states=states, donors=[p["id"] for p in people],
                                features=axes[tgt], mu=ref[0], components=ref[1], bandwidth=ref[2])
            files.append(path)
    table = out / "summary.tsv"
    pd.DataFrame(records).to_csv(table, sep="\t", index=False)
    write(lock, dict(files=manifest(files + [table]), code=code, seed=identity["seed"], donors=identity["split"],
                     scope="unsampled donor-state profiles", dataset="openproblem"))
    verify_release()
    print(table)


if __name__ == "__main__":
    main()

"""Stream cell rates to relative translation profiles and/or frozen-clock inputs."""
import numpy as np
import torch
from scipy import sparse
from common import check, obj, other

BLOCK = 512


def relative(x):
    den = x.sum(1, keepdim=True)
    return x / torch.where(den > 0, den, torch.ones_like(den))


def groups(d, s, nd, ns):
    d, s = np.asarray(d), np.asarray(s)
    check(d.ndim == 1 and d.shape == s.shape and len(d) > 0
          and d.dtype.kind in "iu" and s.dtype.kind in "iu"
          and d.min() >= 0 and d.max() < nd and s.min() >= 0 and s.max() < ns,
          "Invalid donor/state indices")
    ids = d.astype(np.int64)*ns + s.astype(np.int64)
    return ids, np.bincount(ids, minlength=nd*ns).reshape(nd, ns)


class GroupPanel:
    """Accept slices or disjoint row lists. No cell-level predictions are saved."""
    def __init__(self, d, s, nd, ns, width, device="cpu", *, profiles=True,
                 target=None, reference=None, strict=False):
        self.ids, self.counts = groups(d, s, nd, ns)
        self.shape = len(d), width
        self.dtype = np.dtype("float32")
        self.seen = np.zeros(len(d), bool)
        self.device, self.target, self.strict = device, target, strict
        self.zero_rows = 0
        self.sums = np.zeros((nd*ns, width), np.float64) if profiles else None
        self.clock = np.zeros((nd*ns, width), np.float64) if target else None
        self.ref = reference
        if target == "rna":
            check(reference is not None and reference.shape == (nd, ns)
                  and np.isfinite(reference).all() and (reference > 0).all(), "RNA reference")

    def __setitem__(self, index, values):
        if not isinstance(index, slice):
            index = np.asarray(index)
            check(index.ndim == 1 and index.dtype.kind in "iu"
                  and (index >= 0).all() and (index < len(self.ids)).all()
                  and len(np.unique(index)) == len(index), "Invalid or repeated row IDs")
        ids = self.ids[index]
        check(values.shape == (len(ids), self.shape[1]) and not self.seen[index].any(),
              "Prediction batch overlaps or does not match the feature axis")
        for start in range(0, len(ids), BLOCK):
            sl = slice(start, start + BLOCK)
            x = torch.as_tensor(values[sl], dtype=torch.float32, device=self.device)
            check(bool(torch.isfinite(x).all() & (x >= 0).all()), "Invalid cell values")
            if self.target:
                check(bool((x <= 1).all()), "Expected per-feature rates")
            keys, inverse = np.unique(ids[sl], return_inverse=True)
            # Accumulate both branches in float64 with the exact same row mapping.
            w = sparse.csr_matrix((np.ones(len(inverse)), (inverse, np.arange(len(inverse)))),
                                  shape=(len(keys), len(inverse)))
            if self.sums is not None:
                p = relative(x)
                self.zero_rows += int((p.sum(1) == 0).sum())
                self.sums[keys] += w @ p.cpu().numpy()
            if self.target:
                if self.target == "rna":
                    from scpopflow.losses import rna_expect
                    x = rna_expect(x, self.ref.ravel()[ids[sl]], order=32)
                self.clock[keys] += w @ x.cpu().numpy()
        self.seen[index] = True

    def _mean(self, sums):
        check(self.seen.all(), "Incomplete cell coverage")
        return sums.reshape(*self.counts.shape, -1) / self.counts.clip(1)[..., None]

    def result(self):
        out = self._mean(self.sums)
        check(not self.strict or self.zero_rows == 0, "Empty OpenProblems profile")
        check(np.isfinite(out).all() and np.isclose((out.sum(2)*self.counts).sum(),
              self.shape[0]-self.zero_rows, rtol=2e-6), "Group mass mismatch")
        return out

    def logged(self):
        return np.log1p(1e4 * self.result())

    def save(self, folder):
        if self.sums is not None:
            np.save(folder/"relative.npy", self.result())
        panel = self._mean(self.clock)
        if self.target == "atac":
            panel = np.log1p(1e6 * panel)
        check(np.isfinite(panel).all(), "Invalid clock features")
        panel[self.counts == 0] = np.nan
        np.save(folder/"panel.npy", panel)


def observed(matrix, d, s, nd, ns, device="cpu", *, strict=False):
    buf = GroupPanel(d, s, nd, ns, matrix.shape[1], device, strict=strict)
    for start in range(0, len(d), BLOCK):
        sl = slice(start, start+BLOCK)
        buf[sl] = matrix[sl].toarray()
    return buf.result(), buf.counts


class Cohort:
    """One source modality plus the row mapping. No target data are loaded here."""
    def __init__(self, root, src, meta):
        self.root, self.src = root, src
        self.info = obj(root/"meta.json")
        check(self.info["states"] == meta["states"], "State order")
        self.features = meta["axes"][src]
        self.width = len(meta["axes"][other(src)])
        people = self.info["donors"]
        check(all(p["sex"] in ("male","female") for p in people), "Unknown sex")
        self.sex = np.array([int(p["sex"] == "male") for p in people])
        self.d, self.s = (np.load(root/(k+".npy")) for k in ("d","s"))
        _, self.n = groups(self.d,self.s,len(people),len(meta["states"]))
        check((self.n.sum(1)>0).all() and len(self.d)==self.info["cells"], "Cohort rows")

    def source(self):
        x = sparse.load_npz(self.root/(self.src+".npz")).tocsr()
        depth = np.load(self.root/(self.src+"_depth.npy")).astype(np.float32).reshape(-1)
        check(x.shape == (len(self.d),len(self.features)) and depth.shape == self.d.shape
              and np.isfinite(depth).all() and (depth>0).all()
              and (x.sum(1).A1 <= depth).all(), "Source matrix or full depth mismatch")
        return x, depth

    def destination(self, paired, ref, device):
        target = other(self.src)
        if target == "rna":
            check(ref is not None and ref.shape == (2,self.n.shape[1]), "RNA reference dimensions")
        return GroupPanel(self.d,self.s,*self.n.shape,self.width,device,profiles=paired,
                          target=target,reference=ref[self.sex] if target=="rna" else None)

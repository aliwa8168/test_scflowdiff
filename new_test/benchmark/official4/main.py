"""Official model entry points. Only train284 and dev32 are accessible here."""
import hashlib
import importlib
import json
import os
from pathlib import Path
import random
import re
import subprocess
import sys
import time
import zipfile

import numpy as np
from scipy import sparse
import torch
from diffusion_schedule import Stage

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[2]
GPU = "GPU-a03c9722-3bc7-c1ed-1d99-b492d649caf7"
NAMES = {"multiDGD":"dgd", "scPair":"pair", "scDiffusion-X":"diffusion", "scMM":"models.mmvae_rna_atac", "scPairing":"scPairing.scPairing"}
SOURCE_DIGESTS = {'multiDGD': 'd79d2ca5ec8436f90ca2cd64b427fddd352f3dd2bb476de7fa263d497a588ae1', 'scPair': 'adcf9f9200dfe65e27ec746aa5e14a7d463f3d5280ccb8f1ac0a8ce5ab77a0b0', 'scDiffusion-X': '4bac7c85478720c4b45510e0300a121f0b198b647cea29b5daac64d81648c007', 'scMM': 'afb44778375e4cd5ce4545f5c5647a75a1053061fc903546d3a0199d3a7d6f4a', 'scPairing': 'b0a86e001ddfe11639fd85b3138e95687629fa1ce508de4cb53c791d9fc6817f'}
MODS = ["rna", "atac"]
DIMS = [2283, 8979]
PINS = {"scMM":"c5c8579dd088883a31f220170c39393084ff4c03",
        "scPairing":"65b73be8577d2fd8ea94f4413fe2b05aaec55fe6",
        "multiDGD":"3887a98506769553a0eb347ae6a081cce0b451e7",
        "scPair":"c585949ca8ea1314f5e68b260e3d9c5b2dabe61c",
        "scDiffusion-X":"d60d928b635ab7a52ace030a641efd02137c193f"}


def sha(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for block in iter(lambda: f.read(4194304), b""):
            h.update(block)
    return h.hexdigest()


def dump(p, obj):
    tmp = p.with_suffix(".pending")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False))
    tmp.replace(p)


def prefix(p, n, w):
    # Read just the first n rows of an archived CSR. Never load the full split for smoke.
    with zipfile.ZipFile(p) as z:
        def read(k, size):
            with z.open(k+".npy") as f:
                ver = np.lib.format.read_magic(f)
                shape, order, dt = np.lib.format.read_array_header_1_0(f)
                assert ver == (1, 0) and shape[0] >= size and not dt.hasobject
                return np.frombuffer(f.read(size * dt.itemsize), dtype=dt, count=size).copy()
        ptr = read("indptr", n+1)
        return sparse.csr_matrix((read("data",ptr[-1]), read("indices",ptr[-1]), ptr), shape=(n,w))


class Split(list):
    """Raw panel counts and matched per-cell full-library exposures."""
    def __init__(self):
        super().__init__()
        self.depth = []

    def bias(self,i):
        total = self[i].sum(axis=0,dtype=np.float64).A1
        rate = (total + .5) / (self.depth[i].sum(dtype=np.float64) + 1.)
        return torch.logit(torch.tensor(rate,dtype=torch.float64)).float()


def inputs(smoke):
    splits = []
    donors = set()
    for i, sub in enumerate(["train284", "dev32"]):
        root = BASE/"data"/sub
        meta = json.loads((root/"meta.json").read_text())
        assert meta["split"] == ("train","validation")[i] and meta["n_cells"] == (562648,63807)[i]
        ids = {v["id"] for v in meta["donors"]}
        assert len(ids) == (284,32)[i] and donors.isdisjoint(ids)
        donors.update(ids)
        if not i:
            axes = meta["axes"]
        assert meta["axes"] == axes
        if not smoke:
            assert all(sha(root/f) == h for f,h in meta["files"].items())
        n = (512,64)[i] if smoke else meta["n_cells"]
        matrices = Split()
        for mod,w in zip(MODS,DIMS):
            assert len(axes[mod]) == w == len(set(axes[mod]))
            assert hashlib.sha256("\n".join(axes[mod]).encode()).hexdigest() == meta[mod]["axis_sha256"]
            p = root/(mod+".npz")
            a = (prefix(p,n,w) if smoke else sparse.load_npz(p)).astype(np.float32, copy=False)
            assert a.shape == (n,w) and a.data.min() >= 0 and np.isfinite(a.data).all()
            depth = np.load(root/(mod+"_depth.npy"),mmap_mode="r")[:n].astype(np.float32).reshape(-1)
            assert depth.shape == (n,) and np.isfinite(depth).all() and (depth > 0).all()
            assert (depth >= a.sum(1).A1).all() and (a.data == np.floor(a.data)).all()
            matrices.append(a)
            matrices.depth.append(depth)
        splits.append(matrices)
    return axes, splits


def activate(name):
    repo = BASE/"model"/name
    rev = subprocess.check_output(["git","-C",repo,"rev-parse","HEAD"],text=True).strip()
    assert rev == PINS[name], rev
    diff = subprocess.check_output(["git","-C",repo,"diff","--no-ext-diff","--binary","HEAD","--"])
    assert hashlib.sha256(diff).hexdigest() == SOURCE_DIGESTS[name], name
    if name in ("scMM","scPairing"):
        sys.path.insert(0,str(repo/"src"))
    return importlib.import_module(NAMES[name])


class DevSelection(Stage):
    """Keep the best post-warmup checkpoint on CPU until training stops."""
    def __init__(self, limit, interval, patience, warmup=0):
        super().__init__(limit, interval, patience)
        self.run = warmup
        self.state = None

    def observe(self, model, epoch, loss):
        if super().observe(epoch, loss):
            self.state = {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        print("Dev32", epoch, "loss", loss, "best epoch", self.best, flush=True)
        return self.reason is not None

    def restore(self, model):
        result = self.summary()
        model.load_state_dict(self.state, strict=True)
        return result


def main(mode, name, run):
    assert mode in ("smoke","train") and name in NAMES and re.fullmatch("[a-zA-Z0-9_-]{1,64}",run)
    smoke = mode == "smoke"
    path = BASE/"output"/name/("smoke" if smoke else "formal")/run
    assert path.resolve() == path and not any(p.name != "run.log" for p in path.iterdir())
    assert os.environ["CUDA_VISIBLE_DEVICES"] == GPU and torch.cuda.device_count() == 1
    assert subprocess.check_output(["nvidia-smi","-i","1","--query-gpu=uuid","--format=csv,noheader"],text=True).strip()==GPU
    if smoke:
        torch.cuda.set_per_process_memory_fraction(0.17)
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    start = time.monotonic()
    print(name,mode,GPU,torch.cuda.get_device_name(0),torch.__version__)
    os.chdir(path)
    adapter = activate(name)
    axes,(train,val) = inputs(smoke)
    files = [HERE/"main.py",HERE/"run.sh"]
    if "." not in NAMES[name]:
        files.append(HERE/(NAMES[name]+".py"))
    if name=="scDiffusion-X":
        files.append(HERE/"diffusion_schedule.py")
    plan = dict(name=name, mode=mode, seed=42, device=GPU, torch=str(torch.__version__),
                repo=PINS[name], source_sha=SOURCE_DIGESTS[name], units="full_library_rate", train=train[0].shape[0], val=val[0].shape[0],
                train_sha=sha(BASE/"data/train284/meta.json"), dev_sha=sha(BASE/"data/dev32/meta.json"),
                code={p.name: sha(p) for p in files})
    dump(path/"protocol.json",plan)
    print(plan,flush=True)
    stats = adapter.fit(train,val,axes,path,smoke)
    if smoke:
        # Use only this smoke subset to exercise the clock feature readout.
        ref_depth = float(np.median(train.depth[0]))
        sys.path.insert(0,str(BASE/"model/scPopFlow/src"))
        from scpopflow.losses import readout
    del train
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    if smoke:
        # Reload from disk. Never feed a measured target, target depth, age or donor metadata.
        # Only tensor integrity is tested; do not compute a score or store the cell outputs.
        pred = adapter.load(path,axes)
        sizes = {}
        for i,mod in enumerate(MODS):
            n = 13
            x = val[i][:n].copy()
            y = pred(i,x,val.depth[i][:n].copy())
            assert isinstance(y, np.ndarray) and y.shape == (n,DIMS[1-i])
            total = y.sum(1)
            assert np.isfinite(y).all() and y.min() >= 0 and (total>0).all()
            assert not np.allclose(total,1) and np.any(y[1:] != y[:1])
            key = mod+"_to_"+MODS[1-i]
            sizes[key] = dict(shape=list(y.shape),mean_total=float(total.mean()),
                              max_rate=float(y.max()),min_total=float(total.min()),max_total=float(total.max()))
            assert y.max()<=1.
            panel = readout(torch.from_numpy(y).cuda(),[n],"rate",ref_depth if i else None,order=32)
            assert torch.isfinite(panel).all() and panel.min()>=0 and panel.std()>0
            sizes[key].update(feature_mean=float(panel.mean()),feature_sd=float(panel.std()))
            print("source-only reload OK",key,sizes[key],flush=True)
        stats["smoke"] = sizes
    torch.cuda.synchronize()
    weights = {str(f.relative_to(path)):sha(f) for f in path.rglob("*")
               if f.suffix in (".pt",".ckpt",".pth") and f.is_file()}
    assert weights and torch.cuda.max_memory_allocated()>0
    result = dict(**plan,details=stats, weights=weights,elapsed_s=round(time.monotonic()-start,2),
                  peak_MiB=round(torch.cuda.max_memory_allocated()/2**20,1))
    dump(path/"complete.json",result)
    print("OK",stats,result["elapsed_s"],result["peak_MiB"])


if __name__=="__main__":
    main(*sys.argv[1:])

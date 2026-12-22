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

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[2]
GPU = "GPU-a03c9722-3bc7-c1ed-1d99-b492d649caf7"
NAMES = {"MultiVI": "vi", "multiDGD": "dgd", "scPair": "pair", "scDiffusion-X": "diffusion"}
MODS = ["rna", "atac"]
DIMS = [2283, 8979]
PINS = {"MultiVI":"ad51ca7b8f63ad17955f8231c5442f49b201d1d4",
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
        matrices = []
        for mod,w in zip(MODS,DIMS):
            assert len(axes[mod]) == w == len(set(axes[mod]))
            assert hashlib.sha256("\n".join(axes[mod]).encode()).hexdigest() == meta[mod]["axis_sha256"]
            p = root/(mod+".npz")
            a = (prefix(p,n,w) if smoke else sparse.load_npz(p)).astype(np.float32, copy=False)
            assert a.shape == (n,w) and a.data.min() >= 0 and np.isfinite(a.data).all()
            matrices.append(a)
        splits.append(matrices)
    return axes, splits


def activate(name):
    repo = BASE/"model"/name
    rev = subprocess.check_output(["git","-C",repo,"rev-parse","HEAD"],text=True).strip()
    assert rev == PINS[name], rev
    assert not subprocess.check_output(["git","-C",repo,"status","--porcelain","--untracked-files=no"])
    return importlib.import_module(NAMES[name])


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
    plan = dict(name=name, mode=mode, seed=42, device=GPU, torch=str(torch.__version__),
                repo=PINS[name], train=train[0].shape[0], val=val[0].shape[0],
                train_sha=sha(BASE/"data/train284/meta.json"), dev_sha=sha(BASE/"data/dev32/meta.json"),
                code={p.name: sha(p) for p in [HERE/"main.py",HERE/(NAMES[name]+".py"),HERE/"run.sh"]})
    dump(path/"protocol.json",plan)
    print(plan,flush=True)
    stats = adapter.fit(train,val,axes,path,smoke)
    del train
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    if smoke:
        # Reload from disk. Never feed a measured target, target depth, age or donor metadata.
        # Only tensor integrity is tested; do not compute a score or store the cell outputs.
        pred = adapter.load(path,axes)
        sizes = {}
        for i,mod in enumerate(MODS):
            x = val[i][:8].copy()
            y = pred(i,x)
            assert isinstance(y, np.ndarray) and y.shape == (8,DIMS[1-i])
            assert np.isfinite(y).all() and y.min() >= 0 and (y.sum(1)>0).all()
            prob = i == 0 and name in ["MultiVI","scPair"]
            if prob:
                assert y.max() <= 1.00001
            else:
                np.testing.assert_allclose(y.sum(1),1,rtol=1e-4,atol=1e-5)
            sizes[mod+"_to_"+MODS[1-i]] = list(y.shape)
            print("source-only reload OK",mod,y.shape,flush=True)
        stats["checked_shapes"] = sizes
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

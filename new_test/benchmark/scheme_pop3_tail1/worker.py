"""Baseline inference runs in its own training environment. No target input or age labels."""
import argparse
import random
import time
from aggregate import GroupPanel
import subprocess
import sys
from pathlib import Path
import numpy as np
import torch
from scipy import sparse
from common import ROOT, TRAIN, MODES, ENVS, bundle, check, obj, sha

def load(name):
    ready = bundle(name)
    spec = obj(ready)
    sys.path.insert(0,str(ROOT/"model/benchmark/official4"))
    from main import activate, GPU, PINS
    import os
    check(os.environ["CUDA_VISIBLE_DEVICES"]==GPU and torch.cuda.device_count()==1,"Expected GPU1")
    check(spec["repo"]==PINS[name] and str(torch.__version__)==spec["torch"],"Version mismatch")
    tr = obj(TRAIN/"meta.json")
    return activate(name).load(ready.parent,tr["axes"]),tr

def infer(net,tr,src,source,folder,paired,seed,name):
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    meta = obj(source/"meta.json")
    check(meta["states"] == tr["states"], "State order")
    d,s = (np.load(source/(x+".npy")).astype(np.int64) for x in ("d","s"))
    x = sparse.load_npz(source/(src+".npz")).tocsr()
    i = MODES.index(src)
    width = len(tr["axes"][MODES[1-i]])
    check(x.shape == (len(d),len(tr["axes"][src])), "Wrong source")
    ns = len(meta["states"])
    nd = len(meta["donors"])
    idx = d*ns+s
    n = np.bincount(idx,minlength=nd*ns)
    sums = np.zeros((len(n),width),np.float64)
    grouped = GroupPanel(d,s,nd,ns,width,"cuda") if paired else None
    batch = {"MultiVI":1024, "multiDGD":512, "scPair":512, "scDiffusion-X":2000}[name]
    x = x.astype(np.float32,copy=False)
    started = time.monotonic()
    for start in range(0,len(d),batch):
        if start % (batch*32)==0:
            print(name,src,"source rows",start,"of",len(d),flush=True)
        sl = slice(start,min(start+batch,len(d)))
        y = net(i,x[sl])
        check(y.shape==(sl.stop-sl.start,width) and np.isfinite(y).all() and y.min()>=0,
              f"Bad native values {name}/{src}/{start}")
        if paired:
            grouped[sl] = y
        for group in np.unique(idx[sl]):
            sums[group] += y[idx[sl]==group].sum(0,dtype=np.float64)
        if sl.stop==len(d) or start % (batch*16)==0:
            done = min(len(d),start+batch)
            elapsed = time.monotonic()-started
            print(f"{name} {src} {done}/{len(d)} {elapsed:.1f}s {done/elapsed:.2f} cells/s",flush=True)
    if paired:
        np.save(folder/"relative.npy",grouped.result())
    panel = sums / np.maximum(n[:,None],1)
    panel[n==0] = np.nan
    np.save(folder/"panel.npy",panel.reshape(nd,ns,width))

if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("name",choices=list(ENVS))
    cli.add_argument("--predict",required=True,nargs=5,metavar=("SRC","CACHE","OUT","PAIRED","SEED"))
    args = cli.parse_args()
    model,info = load(args.name)
    if args.predict:
        src,cache,dest,flag,seed = args.predict
        infer(model,info,src,Path(cache),Path(dest),bool(int(flag)),int(seed),args.name)

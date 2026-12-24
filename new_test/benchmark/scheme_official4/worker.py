"""Baseline inference runs in its own training environment. No target input or age labels."""
import argparse
import random
import time
from aggregate import Cohort
import sys
from pathlib import Path
import numpy as np
import torch
from common import ROOT, TRAIN, MODES, ENVS, bundle, check, obj

def load(name):
    ready = bundle(name)
    spec = obj(ready)
    sys.path.insert(0,str(ROOT/"model/benchmark/official4"))
    from main import activate, GPU, PINS, SOURCE_DIGESTS
    import os
    check(os.environ["CUDA_VISIBLE_DEVICES"]==GPU and torch.cuda.device_count()==1,"Expected GPU1")
    check(spec["repo"]==PINS[name] and str(torch.__version__)==spec["torch"],"Version mismatch")
    check(spec["source_sha"]==SOURCE_DIGESTS[name],"Changed quantitative source")
    tr = obj(TRAIN/"meta.json")
    return activate(name).load(ready.parent,tr["axes"]),tr

def infer(net,tr,src,source,folder,paired,seed,name,ref=None):
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    data = Cohort(source,src,tr)
    x,depth = data.source()
    x = x.astype(np.float32,copy=False)
    i = MODES.index(src)
    sink = data.destination(paired,ref,"cuda" if torch.cuda.is_available() else "cpu")
    batch = 2000 if name=="scDiffusion-X" else 512
    started = time.monotonic()
    for start in range(0,x.shape[0],batch):
        if start % (batch*32)==0:
            print(name,src,"source rows",start,"of",x.shape[0],flush=True)
        sl = slice(start, min(start+batch, x.shape[0]))
        sink[sl] = net(i,x[sl],depth[sl])
        if name=="scDiffusion-X":
            done = sl.stop
            elapsed = time.monotonic()-started
            print(f"{name} {src} {done}/{x.shape[0]} {elapsed:.1f}s {done/elapsed:.2f} cells/s",flush=True)
    sink.save(folder)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("name",choices=list(ENVS))
    cli.add_argument("--predict",required=True,nargs=5,metavar=("SRC","CACHE","OUT","PAIRED","SEED"))
    args = cli.parse_args()
    model,info = load(args.name)
    if args.predict:
        src,cache,dest,flag,seed = args.predict
        ref = None
        if src=="atac":
            import h5py
            from scpopflow.utils import PACK
            with h5py.File(PACK) as f:
                ref = f["rna_reference_depth"][:]
        infer(model,info,src,Path(cache),Path(dest),bool(int(flag)),int(seed),args.name,ref)

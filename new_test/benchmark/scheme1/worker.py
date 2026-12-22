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
from common import ROOT, TRAIN, MODES, ENVS, bundle, check, obj, sha, training_folder

def load(name):
    path = bundle(name)
    cfg = obj(path.parent.parent / "protocol.json")
    folder = training_folder(name)
    check(str(torch.__version__) == cfg["torch"], "PyTorch version mismatch")
    check(subprocess.check_output(["git","-C",str(ROOT/"model"/name),"rev-parse","HEAD"],
                                  text=True).strip() == cfg["git"], "Repository revision changed")
    for directory,items in [(folder,cfg["code"]), (folder.parent,cfg["wrappers"])]:
        for key,h in items.items():
            check(sha(directory / (key+".py")) == h, "Trained wrapper changed: "+key)
    sys.path.insert(0, str(folder))
    from networks import make
    tr = obj(TRAIN / "meta.json")
    net = make(name, tr["axes"], None, tr["n_cells"])
    net.load_state_dict(torch.load(path,map_location="cpu",weights_only=True),strict=True)
    net.eval().requires_grad_(False)
    return net, tr

def infer(net,tr,src,source,folder,paired,seed,name):
    net.cuda()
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
    # The XAge panel is the native raw mean. Only the translation branch undoes ATAC IDF.
    idf = net.idf.detach() if name=="scDAU" and src=="rna" else None
    grouped = GroupPanel(d,s,nd,ns,width,"cuda",idf) if paired else None
    batch = 8192 if name=="scDiffusion-X" else 512
    started = time.monotonic()
    for start in range(0,len(d),batch):
        if start % (batch*32)==0:
            print(name,src,"source rows",start,"of",len(d),flush=True)
        sl = slice(start,start+batch)
        a = torch.as_tensor(x[sl].toarray(),device="cuda",dtype=torch.float32)
        # multiDGD locally enables gradients to infer the source representation.
        with torch.no_grad():
            y = net.translate(i,a).detach().float().cpu().numpy()
        check(y.shape==(len(a),width) and np.isfinite(y).all() and y.min()>=0,
              f"Bad native values {name}/{src}/{start}")
        if paired:
            grouped[sl] = y
        for group in np.unique(idx[sl]):
            sums[group] += y[idx[sl]==group].sum(0,dtype=np.float64)
        if name=="scDiffusion-X":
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
    cli.add_argument("--predict",nargs=5,metavar=("SRC","CACHE","OUT","PAIRED","SEED"))
    args = cli.parse_args()
    model,info = load(args.name)
    if args.predict:
        src,cache,dest,flag,seed = args.predict
        infer(model,info,src,Path(cache),Path(dest),bool(int(flag)),int(seed),args.name)
    else:
        print(args.name,"CPU checkpoint + training protocol OK (no forward pass)")

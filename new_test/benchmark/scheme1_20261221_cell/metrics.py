"""Scheme 1. All seven methods share one target, projection and kernel per resolution."""
import json
from pathlib import Path
import numpy as np
import torch
import h5py
from scipy import sparse
from scipy.stats import rankdata
from common import TRAIN, POP, check, sha, obj, lock
from evaluation import translation as base
from scpopflow import losses
from scpopflow.utils import PACK

def relative(a, idf=None):
    if idf is not None:
        a = a / idf
    den = a.sum(1,keepdim=True)
    return a / torch.where(den>0,den,torch.ones_like(den))

def logged(a):
    return torch.log1p(1.e4*a)

def groups(d,s,nd,ns):
    ids = d.astype(np.int64)*ns + s
    n = np.bincount(ids,minlength=nd*ns).reshape(nd,ns)
    return ids,n

def add_groups(out,ids,block):
    # Sum on CPU in fixed cell order, no non-deterministic GPU scatter.
    ix,k = np.unique(ids,return_inverse=True)
    w = sparse.csr_matrix((np.ones(len(k)),(k,np.arange(len(k)))),shape=(len(ix),len(k)))
    out[ix] += w @ block.cpu().numpy()

def average(sums,n):
    return (sums/np.maximum(1,n.reshape(-1,1))).reshape(*n.shape,-1)

def donor_score(pred,truth,n,min_donors=20):
    # Exclude constant truth only. Constant predictions score zero on variable truth.
    scores,features = [],0
    for state in range(n.shape[1]):
        ok = n[:,state]>=20
        if ok.sum()<min_donors:
            continue
        a,b = [rankdata(x[ok,state],axis=0,method="average") for x in (pred,truth)]
        a -= a.mean(0)
        b -= b.mean(0)
        ab = (a*b).sum(0)
        den = np.sqrt((a*a).sum(0)*(b*b).sum(0))
        keep = (b*b).sum(0)>0
        if keep.any():
            r = np.divide(ab,den,out=np.zeros_like(ab),where=den>0)
            scores.append(float(r[keep].mean()))
            features += int(keep.sum())
    check(len(scores)>0,"No valid donor comparisons")
    return float(np.mean(scores)),len(scores),features

def profiles(pred,truth,n):
    bulk,ct = base.profile_pcc(np.log1p(1e4*pred),np.log1p(1e4*truth),n)
    rho,states,total = donor_score(pred,truth,n)
    return dict(bulk_pcc=float(bulk),ct_pcc=float(ct),donor_spearman=rho,
                states=states,variable_features=total,groups=int((n>=20).sum()))

def reference(gram,total,n,dim=50):
    # Same seeded block subspace iteration as P1, now fitted on training truth only.
    mu = total/n
    cov = gram/n - torch.outer(mu,mu)
    v = torch.randn((len(mu),min(128,len(mu))),dtype=cov.dtype,device=mu.device,
                    generator=torch.Generator(device=mu.device).manual_seed(707))
    for _ in range(8):
        v = torch.linalg.qr(cov@v,mode="reduced")[0]
    small = v.T@cov@v
    e,u = torch.linalg.eigh((small+small.T)*.5)
    v = v@u[:,-dim:].flip(1)
    # Mean squared off-diagonal distance in the reference PC space.
    bw = float(2*n/(n-1)*e[-dim:].sum())
    check(np.isfinite(bw) and bw>0,"Invalid reference bandwidth")
    return mu.float(),v.float(),bw

def fit(m,dest,device="cuda"):
    dest.mkdir(parents=True,exist_ok=True)
    path = dest/(m+".npz")
    record = dest/(m+".json")
    meta = obj(TRAIN/"meta.json")
    identity = dict(train=sha(TRAIN/"meta.json"),code=sha(__file__),target=m)
    if record.exists():
        r = obj(record)
        check(r["input"]==identity and sha(path)==r["sha256"],"Changed PCA reference")
    else:
        for f in ("d.npy","s.npy",m+".npz"):
            check(sha(TRAIN/f)==meta["files"][f],"Changed training matrix/index")
        data = sparse.load_npz(TRAIN/(m+".npz")).tocsr()
        d,s = [np.load(TRAIN/f) for f in ("d.npy","s.npy")]
        ids,n = groups(d,s,284,21)
        check(data.shape==(562648,len(meta["axes"][m])) and len(d)==len(s)==562648,"Train set")
        w = data.shape[1]
        sums = np.zeros((n.size,w),dtype="d")
        gram = torch.zeros((w,w),device=device,dtype=torch.float64)
        total = gram.new_zeros(w)
        for i in range(0,len(d),2048):
            sl = slice(i,i+2048)
            p = relative(torch.as_tensor(data[sl].toarray(),device=device,dtype=torch.float32))
            add_groups(sums,ids[sl],p)
            a = logged(p).double()
            gram.addmm_(a.T,a)
            total += a.sum(0)
        cell = reference(gram,total,len(d))
        a = logged(torch.as_tensor(average(sums,n)[n>=20],device=device))
        group = reference(a.T@a,a.sum(0),len(a))
        arrays = {scope+key:(val.cpu().numpy() if torch.is_tensor(val) else val)
                  for scope,ref in (("cell",cell),("group",group))
                  for key,val in zip(("_mu","_v","_bw"),ref)}
        np.savez(path,**arrays)
        lock(record,dict(input=identity,sha256=sha(path)))
    with np.load(path) as f:
        return {k:torch.as_tensor(f[k],device=device) for k in f.files}

def project(a,ref,scope):
    return (a.float()-ref[scope+"_mu"])@ref[scope+"_v"]

def ilisi(x,y,k=30,perplexity=10):
    # P1 estimator with smaller neighborhoods for the supplementary group table.
    d,j = base.knn(np.concatenate([x,y]),k)
    d = d.astype(float)
    d -= d[:,:1]
    lo = np.zeros((len(d),1))
    hi = lo+1e4
    for _ in range(27):
        beta = (lo+hi)*.5
        t = np.exp(-beta*d)
        norm = t.sum(1,keepdims=True)
        w = t/norm
        h = np.log(norm)+beta*(w*d).sum(1,keepdims=True)
        lo,hi = np.where(h>np.log(perplexity),beta,lo),np.where(h>np.log(perplexity),hi,beta)
    p = (w*(j<len(x))).sum(1)
    return float(np.median(1/(p*p+(1-p)**2))-1)

def distribution(x,y,bw,scope):
    check(x.shape==y.shape and len(x)>0,"Unaligned PC arrays")
    a,b = x.cpu().numpy(),y.cpu().numpy()
    if scope=="cell":
        sub = np.random.default_rng(407).choice(len(x),8192,replace=False)
        mix = base.ilisi(a[sub[:4096]],b[sub[4096:]])[0]
    else:
        mix = ilisi(a,b)
    return dict(mmd2=base.mmd(x,y,float(bw)), fd=base.frechet(a,b), ilisi=mix)

def score(model,m,folder,cache,meta,ref,ablations=False):
    device = ref["cell_mu"].device
    d,s = (np.load(cache/(k+".npy")).astype(int) for k in ("d","s"))
    ids,n = groups(d,s,len(meta["donors"]),len(meta["states"]))
    truth = sparse.load_npz(cache/(m+".npz")).tocsr()
    pred = np.load(folder/"rates.npy",mmap_mode="r")
    check(truth.shape==pred.shape and len(pred)==len(d)==meta["cells"],"Test78 shape")
    idf = None
    if model=="scDAU" and m=="atac":
        idf = torch.as_tensor(np.load(folder/"idf.npy"),device=device)
        check(idf.shape==(pred.shape[1],) and bool((idf>0).all()),"Invalid training IDF")
    chunks = range(0,len(d),512)
    real_sum = np.zeros((n.size,truth.shape[1]),dtype="d")
    pred_sum = np.zeros_like(real_sum)
    means = np.zeros_like(real_sum) if ablations and model==POP else None
    xs,ys = [],[]
    zeros = [0,0]
    for i in chunks:
        sl = slice(i,i+512)
        rx = torch.as_tensor(truth[sl].toarray(),dtype=torch.float32,device=device)
        ry = torch.as_tensor(pred[sl].copy(),device=device)
        if means is not None:
            add_groups(means,ids[sl],ry)
        for j,(mat,total,pcs) in enumerate(((relative(rx),real_sum,xs),(relative(ry,idf),pred_sum,ys))):
            zeros[j] += int((mat.sum(1)==0).sum())
            add_groups(total,ids[sl],mat)
            pcs.append(project(logged(mat),ref,"cell"))
    x,y = torch.cat(xs),torch.cat(ys)
    real,estimate = average(real_sum,n),average(pred_sum,n)
    profile = profiles(estimate,real,n)
    ga,gb = [project(logged(torch.as_tensor(z[n>=20],device=device)),ref,"group")
             for z in (real,estimate)]
    group = distribution(ga,gb,ref["group_bw"],"group")
    profile.update(zero_rows_truth=zeros[0],zero_rows_score=zeros[1])
    def cell(z):
        return distribution(x,z,ref["cell_bw"],"cell")
    if model!=POP:
        return [dict(variant="native",draw=0,**cell(y))],group,profile
    rows = []
    variants = ["native"]
    if means is not None:
        variants.append("group_mean_sampled")
        means /= np.maximum(n.reshape(-1,1),1)
        rows.append(dict(variant="unsampled",draw=0,**cell(y)))
    sex = np.array([int(t["sex"]=="male") for t in meta["donors"]])
    dep = base.draws(m,s,d,sex)
    with h5py.File(PACK) as f:
        q = json.loads(f.attrs["manifest"])["atac_q"]
    for variant in variants:
        for k in range(3):
            gen = torch.Generator(device=device).manual_seed(3711+100*int(m=="atac")+k)
            pcs = []
            empty = 0
            for i in chunks:
                sl = slice(i,i+512)
                r = pred[sl].copy() if variant=="native" else means[ids[sl]].astype("f")
                c = losses.sample_counts_torch(m,torch.as_tensor(r,device=device),dep[k,sl],gen,q)
                empty += int((c.sum(1)==0).sum())
                pcs.append(project(logged(relative(c.float())),ref,"cell"))
            rows.append(dict(variant=variant,draw=k,zero_rows_draw=empty,**cell(torch.cat(pcs))))
    return rows,group,profile

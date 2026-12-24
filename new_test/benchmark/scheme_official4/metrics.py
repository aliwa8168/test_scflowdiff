"""Five unsampled metrics on matched donor-by-state profiles."""
import numpy as np
import torch
from scipy import sparse
from scipy.stats import rankdata
from common import TRAIN, check, sha, obj, lock
from evaluation import translation as base
import aggregate
from aggregate import observed

def logged(a):
    return torch.log1p(1.e4*a)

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


def aggregate_truth(cache,m,d,s,nd,ns,width,device):
    truth = sparse.load_npz(cache/(m+".npz")).tocsr()
    check(truth.shape==(len(d),width),"Truth shape")
    return observed(truth,d,s,nd,ns,device)


def fit(m,dest,device="cuda"):
    # Only train284 donor-by-state means define the coordinates and kernel.
    dest.mkdir(parents=True,exist_ok=True)
    path = dest/(m+".npz")
    record = dest/(m+".json")
    meta = obj(TRAIN/"meta.json")
    identity = dict(train=sha(TRAIN/"meta.json"),code=sha(__file__),
                    grouping=sha(aggregate.__file__),target=m)
    if record.exists():
        r = obj(record)
        check(r["input"]==identity and sha(path)==r["sha256"],"Changed PCA reference")
    else:
        for f in ("d.npy","s.npy",m+".npz"):
            check(sha(TRAIN/f)==meta["files"][f],"Changed training matrix/index")
        d,s = [np.load(TRAIN/f) for f in ("d.npy","s.npy")]
        check(len(d)==len(s)==562648,"Train length")
        truth,n = aggregate_truth(TRAIN,m,d,s,len(meta["donors"]),len(meta["states"]),len(meta["axes"][m]),device)
        a = logged(torch.as_tensor(truth[n>=20],device=device))
        mu,v,bw = reference(a.T@a,a.sum(0),len(a))
        np.savez(path,mu=mu.cpu().numpy(),v=v.cpu().numpy(),bw=bw)
        lock(record,dict(input=identity,sha256=sha(path),groups=len(a)))
    with np.load(path) as f:
        return {k:torch.as_tensor(f[k],device=device) for k in f.files}

def distribution(x,y,bw):
    check(x.shape==y.shape and len(x)>0,"Unaligned PC arrays")
    return dict(mmd2=base.mmd(x,y,float(bw)),fd=base.frechet(x.cpu().numpy(),y.cpu().numpy()))

def score(m,folder,cache,info,ref,pcs):
    device = ref["mu"].device
    pred = np.load(folder/"relative.npy")

    def project(z,keep):
        x = logged(torch.as_tensor(z[keep],device=device)).float()
        return (x-ref["mu"])@ref["v"]

    # Each target's frozen reference belongs to this evaluation process only.
    key = (str(cache),m)
    if ref.get("cohort") != key:
        d,s = (np.load(cache/(k+".npy")) for k in ("d","s"))
        truth,n = aggregate_truth(cache,m,d,s,len(info["donors"]),len(info["states"]),
                                  len(ref["mu"]),device)
        ref.update(cohort=key,observed=(truth,n),real_pcs=project(truth,n>=20))
    truth,n = ref["observed"]
    check(pred.shape==truth.shape and np.isfinite(pred).all() and (pred>=0).all(),"Prediction shape or values")
    keep = n>=20
    donor,state = np.where(keep)
    a,b = ref["real_pcs"],project(pred,keep)
    check(bool(torch.isfinite(a).all() & torch.isfinite(b).all()),"Nonfinite PCA")
    np.savez_compressed(pcs,real=a.cpu().numpy(),pred=b.cpu().numpy(),
                        donor_index=donor,state_index=state,n=n[keep],states=np.asarray(info["states"]))
    return {**distribution(a,b,ref["bw"]),**profiles(pred,truth,n)}

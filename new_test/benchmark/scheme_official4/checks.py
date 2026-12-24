"""CPU checks only. Synthetic observations, no experiment directories, predictions or scores."""
from pathlib import Path
import os
import numpy as np
import pandas as pd
import torch
import tempfile
from common import check, obj, TRAIN, CASES, ARMS, other, sha
import clocks
import metrics
from aggregate import relative, GroupPanel
import retention
from scpopflow.utils import PAIRED, only_file, PANEL
from scpopflow import train, flow, autoencoder  # noqa: F401 -- import training stages on CPU

def test_prediction_batches():
    from scipy import sparse
    from worker import infer
    from common import ENVS
    from scpopflow.losses import readout
    # Batches of 512 with a singleton tail. Interleave sex/state strata across chunks.
    n = 1025
    meta = dict(cells=n,states=["A","B"],donors=[dict(sex="male"),dict(sex="female")],
                axes={"rna":["a","b"],"atac":["c","d"]})
    with tempfile.TemporaryDirectory(prefix="batch-test-") as tmp:
        import json
        path = Path(tmp)
        (path/"meta.json").write_text(json.dumps(meta))
        d,s = np.arange(n)%2,(np.arange(n)//2)%2
        np.save(path/"d.npy",d)
        np.save(path/"s.npy",s)
        x = np.arange(1,n+1,dtype=np.float32)
        ref = np.array([[3000.,3350.],[7900.,4321.]])
        def predict(i,block,depth):
            v = block.toarray()
            np.testing.assert_array_equal(depth,v[:,0]+n)
            return v/1e5
        for i,src in enumerate(("rna","atac")):
            data = sparse.csr_matrix(np.stack([x,1+x%67],axis=1))
            depth = x+n
            sparse.save_npz(path/(src+".npz"),data)
            np.save(path/(src+"_depth.npy"),depth)
            rates = torch.from_numpy(predict(i,data,depth))
            clock,profile = np.empty((2,2,2)),np.empty((2,2,2))
            for donor,state in np.ndindex(2,2):
                a = rates[(d==donor)&(s==state)]
                scale = ref[1-donor,state] if i else None
                clock[donor,state] = readout(a,[len(a)],"rate",scale,order=32)[0]
                profile[donor,state] = (a/a.sum(1,keepdim=True)).double().mean(0)
            for name in ENVS:
                for paired in (False,True):
                    infer(predict,meta,src,path,path,paired,42,name,ref)
                    np.testing.assert_allclose(np.load(path/"panel.npy"),clock,rtol=1e-6)
                    if paired:
                        np.testing.assert_allclose(np.load(path/"relative.npy"),profile,rtol=1e-6)
            # scPopFlow writes non-contiguous groups. The worker uses consecutive batches.
            from aggregate import Cohort
            sink = Cohort(path,src,meta).destination(True,ref,"cpu")
            for g in (2,0,3,1):
                ix = np.flatnonzero(2*d+s==g)[::-1].copy()
                sink[ix] = rates[ix].numpy()
            sink.save(path)
            np.testing.assert_allclose(np.load(path/"panel.npy"),clock,rtol=1e-6)
            np.testing.assert_allclose(np.load(path/"relative.npy"),profile,rtol=1e-6)
    print("Paired and source-only batches, disjoint readouts and sex/state references OK")

def test_metrics():
    a = torch.tensor([[1.,2.,7.],[0.,0.,0.]])
    p = relative(a)
    torch.testing.assert_close(p, relative(a*13))
    assert p[1].sum()==0
    rng = np.random.default_rng(349)
    x = torch.tensor(rng.normal(size=(110,8)),dtype=torch.double)
    mu,v,bw = metrics.reference(x.T@x,x.sum(0),len(x),dim=5)
    xy = (x.float()-mu)@v
    np.testing.assert_allclose(bw,torch.pdist(xy.double()).square().mean().item(),rtol=3e-6)
    y = xy.roll(1,0)
    d = metrics.distribution(xy,y,bw)
    assert 0<=d["mmd2"]<1e-10 and d["fd"]<1.e-7
    assert set(d)=={"mmd2","fd"}
    from evaluation.translation import mmd
    u,v = xy[:19].double(),xy[21:38].double()+0.5
    def kernel(a,b):
        d = torch.cdist(a,b).square()/bw
        return sum(torch.exp(-k*d).mean() for k in (.25,.5,1,2,4))
    np.testing.assert_allclose(mmd(u,v,bw,block=7),float(kernel(u,u)+kernel(v,v)-2*kernel(u,v)),
                               rtol=1e-10,atol=1e-12)
    shift = torch.ones_like(u)*0.75
    np.testing.assert_allclose(metrics.distribution(u,u+shift,bw)["fd"],float(shift[0].square().sum()),
                               rtol=1e-8,atol=1e-10)
    # Stream both slices (baseline) and unordered row sets (scPopFlow).
    v = np.array([[1,3],[6,2],[2,6],[0,0]],dtype="f")
    b = GroupPanel(np.array([0,1,0,1]),np.zeros(4,dtype=int),2,1,2)
    b[[1,3]]=v[[1,3]]
    b[[0,2]]=v[[0,2]]
    p = relative(torch.tensor(v)).numpy()
    np.testing.assert_allclose(b.result()[:,0],np.array([p[::2].mean(0),p[1::2].mean(0)]))
    assert b.zero_rows==1
    with np.testing.assert_raises(ValueError):
        GroupPanel(np.array([0]),np.array([2]),2,2,2)
    with np.testing.assert_raises(ValueError):
        b[[2]]=v[[2]]
    with np.testing.assert_raises(ValueError):
        b[[-1]]=v[[3]]
    n = np.full((30,2),25)
    t = rng.uniform(size=(30,2,8))
    assert np.isclose(metrics.profiles(t,t,n)["donor_spearman"],1.)
    assert metrics.donor_score(t*0,t,n)[0]==0
    n[:12,1] = 1
    assert metrics.donor_score(t,t,n)[1]==1
    print("Synthetic relative signal, training PCA, bandwidth, MMD, FD, PCC and donor ranks OK")

class MockClock:
    def __init__(self,*keys):
        self.cols = list(keys)
        self.median = pd.Series(0.,index=keys)

    def predict(self,x):
        return x[self.cols].sum(axis=1).to_numpy()

def test_clocks():
    # Each single clock intentionally uses a feature absent from the fusion clock.
    g = "male"
    fake = {(g,"Fusion"):MockClock("T__R","ATAC__T__A"),(g,"RNA"):MockClock("T__R2"),
            (g,"ATAC"):MockClock("ATAC__T__A2")}
    rows = []
    for case,src in CASES:
        test = case=="test78"
        n = ARMS[case,src]
        m = other(src)
        names = {"rna":["T__R","T__R2"],"atac":["ATAC__T__A","ATAC__T__A2"]}
        def frame(k,r):
            return pd.DataFrame(np.tile(r,(n,1)),columns=names[k])
        observed = frame(src,[10.,43.])
        predicted = frame(m,[28.,48.])
        real = frame(m,[30.,41.]) if test else None
        vals = clocks.readouts(fake,g,src,observed,predicted,real)
        assert np.all(vals["pred_target"]==48.) and np.all(vals["fusion"]==38.)
        assert ("real_target" in vals)==test
        if test:
            assert np.all(vals["real_target"]==41.) and np.all(vals["real_fusion"]==40.)
            real *= 3
            observed *= 7
            changed = clocks.readouts(fake,g,src,observed,predicted,real)
            assert np.array_equal(vals["pred_target"],changed["pred_target"])
        rows.append(pd.DataFrame(dict(cohort=case,source=src,sex=g,donor=np.arange(n),
                                      replicate=0,age=40.,**vals)))
    table = pd.concat(rows,ignore_index=True)
    out = clocks.compare(table)
    assert len(table)==190 and (out.mae_pred_target==8).all()
    assert (out[out.cohort=="test78"].delta_target_vs_real_target==7).all()
    assert out[out.cohort=="only"].mae_real_target.isna().all()
    print("Synthetic clock routing OK, both directions, 190 mock rows, external targets NA")
    from synthetic import test_exports
    test_exports(fake)

def test_frozen_readouts(meta,spec,models):
    """Probe real frozen coefficients with synthetic cells only, no ages or cohorts."""
    from unittest.mock import patch
    rng = np.random.default_rng(243)
    people = [dict(id=f"fixture{i}",sex=g) for i,g in enumerate(("female","male"))]
    info = dict(donors=people)
    n = np.full((2,len(meta["states"])),20)
    n[:,0] = 19
    def fixed_source(mode,names,*,sex,**kw):
        uni = models[sex,mode.upper()].cols
        cols = list(dict.fromkeys(uni+[c for c in models[sex,"Fusion"].cols if clocks.is_target(c,mode)]))
        return pd.DataFrame(0.25,index=names,columns=cols)
    for src in ("rna","atac"):
        target = other(src)
        x = rng.uniform(.1,.5,size=(*n.shape,len(meta["axes"][target])))
        x[:,0] = np.nan
        with patch.object(clocks.orig,"real_features",fixed_source):
            def probe(panel):
                return clocks.predict_case(spec,models,meta,"test78",src,info,n,panel)
            a = probe(x)
            b = probe(1.4*x)
            missing = x.copy()
            missing[:,0] = 999.
            c = probe(missing)
        pd.testing.assert_frame_equal(a,c)
        for key in ("pred_target","fusion"):
            assert (np.abs(a[key]-b[key]) > 1e-9).all(), (src,key)
        for key in ("real_source","real_target","real_fusion","median_fusion"):
            np.testing.assert_array_equal(a[key],b[key])
    print("Frozen XAge probes OK: both sexes and directions, generated-only, fusion and missing states")


def test_openproblem():
    from evaluation.openproblem import real_profiles, scores
    from scipy.sparse import csr_matrix
    d = np.repeat([0,1],50)
    s = np.tile(np.repeat([0,1],25),2)
    x = np.random.default_rng(7).uniform(size=(len(d),4)).astype("f")
    real,counts = real_profiles(csr_matrix(x),d,s,2,2)
    sink = GroupPanel(d,s,2,2,4,strict=True)
    sink[1::2] = x[1::2]
    try:
        sink.logged()
        raise AssertionError("Incomplete prediction accepted")
    except ValueError:
        pass
    sink[0::2] = x[0::2]
    vals = scores(real,sink.logged(),counts,(np.zeros(4),np.eye(4),1.0))
    np.testing.assert_allclose([vals["mmd2"],vals["bulk_pcc"],vals["groups"]],[0.,1.,4],atol=1.e-8)
    print("OpenProblems grouped profiles and projection OK")

def test_cleanup():
    with tempfile.TemporaryDirectory(prefix="scheme1-synthetic-") as tmp:
        root = Path(tmp)
        p = root/"test78"/"rep0"/"atac"/"rates.npy"
        p.parent.mkdir(parents=True)
        np.save(p,np.ones(5))
        keep = p.with_name("panel.npy")
        np.save(keep,np.ones(2))
        rel = p.relative_to(root).as_posix()
        proof = {"synthetic":"ok"}
        try:
            retention.expire(root,{rel:"incorrect"},proof)
            raise AssertionError("Accepted an incorrect digest")
        except ValueError:
            assert p.exists()
        rec = retention.expire(root,{rel:sha(p)},proof)
        assert rec["bytes_removed"]>0 and not p.exists() and keep.is_file()
    print("Synthetic retention guard and exact-path cleanup OK")

if __name__=="__main__":
    assert __debug__ and os.environ.get("CUDA_VISIBLE_DEVICES")==""
    test_prediction_batches()
    test_metrics()
    test_clocks()
    test_cleanup()
    test_openproblem()
    meta = obj(TRAIN/"meta.json")
    check(meta["axes"]==obj(PANEL) and len(meta["states"])==21,"Panel order")
    check(PAIRED.is_file() and all(only_file(m).is_file() for m in ("rna","atac")),"Raw input paths")
    spec,models = clocks.load_clocks(meta)
    test_frozen_readouts(meta,spec,models)
    print("Frozen server clock definitions, column coverage and panel order OK:",len(models))

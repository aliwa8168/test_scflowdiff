"""CPU checks only. Synthetic observations, no experiment directories, predictions or scores."""
from pathlib import Path
import os
import numpy as np
import pandas as pd
import torch
import tempfile
from common import check, obj, TRAIN, CASES, other, sha
import clocks
import metrics
from aggregate import relative, GroupPanel
import run
import retention
from scpopflow.utils import PAIRED, only_file, PANEL
from scpopflow import train, flow, autoencoder

def test_prediction_batches():
    from scipy import sparse
    from worker import infer
    from common import ENVS
    # 1,025 = 1024+1 (MultiVI), 512+512+1 (DGD and scPair), one short diffusion batch.
    n = 1025
    meta = dict(states=["S"],donors=[{}],axes={"rna":["a"],"atac":["b","c"]})
    with tempfile.TemporaryDirectory(prefix="batch-test-") as tmp:
        import json
        path = Path(tmp)
        (path/"meta.json").write_text(json.dumps(meta))
        for k in ("d","s"):
            np.save(path/(k+".npy"),np.zeros(n,dtype=int))
        x = np.arange(1,n+1,dtype=np.float32).reshape(-1,1)
        sparse.save_npz(path/"rna.npz",sparse.csr_matrix(x))
        def predict(i,block):
            assert i==0
            return np.repeat(block.toarray(),2,axis=1)
        for name in ENVS:
            infer(predict,meta,"rna",path,path,False,42,name)
            np.testing.assert_allclose(np.load(path/"panel.npy"),np.full((1,1,2),x.mean()))
    print("Incomplete final batches OK")

def test_metrics():
    a = torch.tensor([[1.,2.,7.],[0.,0.,0.]])
    p = relative(a)
    torch.testing.assert_close(p, relative(a*13))
    torch.testing.assert_close(p, relative(a*torch.arange(1,4),torch.arange(1,4)))
    assert p[1].sum()==0
    rng = np.random.default_rng(349)
    x = torch.tensor(rng.normal(size=(110,8)),dtype=torch.double)
    mu,v,bw = metrics.reference(x.T@x,x.sum(0),len(x),dim=5)
    xy = (x.float()-mu)@v
    np.testing.assert_allclose(bw,metrics.base.bandwidth(xy[:50],xy[50:]),rtol=3e-6)
    y = xy.roll(1,0)
    d = metrics.distribution(xy,y,bw)
    assert -1e-6<=d["mmd2"]<1e-6 and d["fd"]<1.e-7
    assert set(d)=={"mmd2","fd"}
    # Stream both slices (baseline) and unordered row sets (scPopFlow).
    v = np.array([[1,3],[6,2],[2,6],[0,0]],dtype="f")
    for idf in [None,torch.tensor([2.,3.])]:
        b = GroupPanel(np.array([0,1,0,1]),np.zeros(4,dtype=int),2,1,2,idf=idf)
        b[[1,3]]=v[[1,3]]
        b[[0,2]]=v[[0,2]]
        p = relative(torch.tensor(v),idf).numpy()
        np.testing.assert_allclose(b.result()[:,0],np.array([p[::2].mean(0),p[1::2].mean(0)]))
        assert b.zero_rows==1
    n = np.full((30,2),25)
    t = rng.uniform(size=(30,2,8))
    assert np.isclose(metrics.profiles(t,t,n)["donor_spearman"],1.)
    assert metrics.donor_score(t*0,t,n)[0]==0
    n[:12,1] = 1
    assert metrics.donor_score(t,t,n)[1]==1
    print("Synthetic relative signal, IDF, training PCA, bandwidth, MMD, FD, PCC and donor ranks OK")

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
        n = 78 if test else (27 if src=="rna" else 7)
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
    meta = obj(TRAIN/"meta.json")
    check(meta["axes"]==obj(PANEL) and len(meta["states"])==21,"Panel order")
    check(PAIRED.is_file() and all(only_file(m).is_file() for m in ("rna","atac")),"Raw input paths")
    spec,models = clocks.load_clocks(meta)
    print("Frozen server clock definitions, column coverage and panel order OK:",len(models))

"""Test the export, clock, locking and recovery path with miniature artificial inputs."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import numpy as np
import pandas as pd
import torch
from scipy import sparse
from common import other, CASES, sha
import metrics
import clocks
import run


def test_exports(fake):
    rng = np.random.default_rng(18)
    states = ["T","S"]
    axes = {"rna":["R","R2","R3"], "atac":["A","A2","A3"]}
    meta = dict(states=states,axes=axes)
    ref = {"mu":torch.zeros(3),"v":torch.eye(3),"bw":10.}
    refs = {"rna":ref,"atac":ref}
    truth,fixtures = [],{}
    with TemporaryDirectory(prefix="scheme1-fake-") as tmp:
        root = Path(tmp)
        weight = root/"mock.txt"
        weight.write_text("dummy")
        for case,src in CASES:
            nd = 78 if case=="test78" else (27 if src=="rna" else 7)
            donors = [dict(id=f"subject-{d:03d}",sex="male") for d in range(nd)]
            truth.extend((case,src,"male",d["id"],40.) for d in donors)
            fixtures[case,src] = (dict(donors=donors,states=states,cells=nd*40),np.full((nd,2),20))
        cache = root/"test78"
        cache.mkdir()
        np.save(cache/"d.npy",np.repeat(np.arange(78),40))
        np.save(cache/"s.npy",np.tile(np.repeat([0,1],20),78))
        for m in axes:
            sparse.save_npz(cache/(m+".npz"), sparse.csr_matrix(rng.poisson(3,(3120,3))))
        def infer(out,name,case,src,rep,*args):
            m = other(src)
            info,n = fixtures[case,src]
            path = out/case/f"rep{rep}"/m
            path.mkdir(parents=True)
            np.save(path/"panel.npy",rng.random((*n.shape,3)))
            if case=="test78":
                np.save(path/"relative.npy",rng.dirichlet(np.ones(3),size=n.shape))
            return (info,n,path/"panel.npy"),{p.relative_to(out).as_posix():sha(p) for p in path.iterdir()}
        def predict(spec,models,meta,case,src,info,n,panel):
            names = [x["id"] for x in info["donors"]]
            m = other(src)
            cols = list(dict.fromkeys(fake["male",m.upper()].cols+
                      [c for c in fake["male","Fusion"].cols if clocks.is_target(c,m)]))
            gen = clocks.orig.translate_block(meta,n,"male",m,cols,np.arange(len(n)),names,
                                             pd.DataFrame(),set(),panel)
            def real(key):
                cols = fake["male",key.upper()].cols + [
                    c for c in fake["male","Fusion"].cols if clocks.is_target(c,key)]
                return pd.DataFrame(30.,index=names,columns=cols)
            vals = clocks.readouts(models,"male",src,real(src),gen,real(m) if case=="test78" else None)
            return pd.DataFrame(dict(donor=names,sex="male",source=src,target=m,cohort=case,**vals))
        labels = pd.DataFrame(truth,columns=clocks.KEYS+["age"])
        with patch.multiple(run,ROOT=root,bundle=lambda _:weight,infer_case=infer,cache_dir=lambda *_:cache), \
             patch.multiple(clocks,load_clocks=lambda _:({},fake),predict_case=predict,labels=lambda _:labels):
            args = ("scDiffusion-X","mock",meta,refs,{})
            work = root/"output"/args[0]/"scheme1"/args[1]
            # An interrupted age stage must not clean or overwrite any registered predictions.
            with patch.object(clocks,"labels",side_effect=InterruptedError("synthetic stop")):
                try:
                    run.run_model(*args)
                    raise AssertionError("No mock interruption")
                except InterruptedError:
                    assert (work/"translation.lock.json").exists() and not (work/"rates_cleanup.json").exists()
                    assert len(list(work.glob("test78/rep*/*/relative.npy")))==6
            # Reopen the same artificial predictions for the resumption check.
            def reuse(out,name,case,src,rep,*_):
                path = out/case/f"rep{rep}"/other(src)
                return (*fixtures[case,src],path/"panel.npy"),{
                    p.relative_to(out).as_posix():sha(p) for p in path.iterdir()}
            with patch.object(run,"infer_case",reuse):
                assert run.run_model(*args)==work
                assert run.run_model(*args)==work
            assert not list(work.glob("test78/rep*/*/rates.npy"))
            assert len(list(work.glob("translation/*_pca.npz")))==6
            t = pd.read_csv(work/"translation/summary.tsv",sep="\t")
            assert len(t)==2 and set(run.DIST+run.PROFILES)<=set(t) and "ilisi" not in t
            assert (t.groups==156).all() and (t.replicates==3).all()
            assert len(list(work.glob("*/rep*/*/panel.npy")))==12
            df = pd.read_csv(work/"immune_age/individual.tsv",sep="\t")
            assert len(df)==570 and df[df.cohort=="only"].real_target.isna().all()
    print("Mock 3-repeat export, age interruption, resume, MAE checks, streaming profiles and replay OK")

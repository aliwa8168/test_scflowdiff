"""Artificial CSR tests for non-full last batches and invalid predictions."""
import tempfile,json,numpy as np
from pathlib import Path
from scipy import sparse
from worker import infer
meta={"states":["a"],"donors":[{}],"axes":{"rna":["x","y"],"atac":["p","q","r"]}}
with tempfile.TemporaryDirectory() as data:
    folder=Path(data)
    (folder/"meta.json").write_text(json.dumps(meta))
    for model,b in [("MultiVI",1024),("scPair",512),("multiDGD",512)]:
        for n in [1,b,b+1,b+min(609,b-1)]:
            np.save(folder/"d.npy",np.zeros(n,int))
            np.save(folder/"s.npy",np.zeros(n,int))
            sparse.save_npz(folder/"rna.npz",sparse.csr_matrix(np.ones((n,2),np.float32)))
            calls=[]
            def predict(i,x):
                calls.append(x.shape[0])
                return np.ones((x.shape[0],3),np.float32)
            infer(predict,meta,'rna',folder,folder,False,42,model)
            assert sum(calls)==n and calls[-1]==(n%b or b)
            assert np.all(np.load(folder/'panel.npy')==1)
        for f in (lambda i,x: np.ones((b,3)),lambda i,x: np.full((x.shape[0],3),np.nan),lambda i,x: -np.ones((x.shape[0],3))):
            try:infer(f,meta,'rna',folder,folder,False,42,model)
            except ValueError as e:assert "Bad native values" in str(e)
            else:raise AssertionError("Invalid output passed")
    print("PASS: correct final batch sizes; rejected wrong shape, NaN and negatives.")
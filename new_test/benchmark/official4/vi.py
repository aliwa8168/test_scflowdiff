"""Use scvi-tools' high-level training, external donor split and masked getters."""
import numpy as np
import pandas as pd
from scipy import sparse
import mudata
from anndata import AnnData
import scvi
from scvi.model import MULTIVI
import torch
from main import MODS, BASE, sha

def data(mats, axes):
    return mudata.MuData({m:AnnData(a, var=pd.DataFrame(index=axes[m]))
                          for m,a in zip(MODS,mats)})

def fit(train, val, axes, path, smoke):
    assert scvi.__version__ == "1.5.3"
    for src in ["model/_multivi.py","module/_multivae.py","train/_trainingplans.py"]:
        assert sha(BASE/"model/MultiVI/src/scvi"/src) == sha(type(path)(scvi.__file__).parent/src)
    scvi.settings.seed = 42
    mats = [sparse.vstack([a,b],format="csr") for a,b in zip(train,val)]
    m = data(mats,axes)
    n = train[0].shape[0]
    ids = [np.arange(n),np.arange(n,m.n_obs),np.array([],dtype=np.int64)]
    MULTIVI.setup_mudata(m,modalities={"rna_layer":"rna","atac_layer":"atac"})
    net = MULTIVI(m,n_genes=len(axes["rna"]),n_regions=len(axes["atac"]))
    assert (net.module.n_hidden,net.module.n_latent)==(94,9)
    param = next(p for p in net.module.parameters() if p.numel()>1000)
    before = param.detach().cpu().clone()
    net.train(max_epochs=1 if smoke else 500,accelerator="gpu",devices=1,
              batch_size=128,check_val_every_n_epoch=1,early_stopping=True,
              datasplitter_kwargs={"external_indexing":ids}, enable_progress_bar=False,
              default_root_dir=str(path))
    np.testing.assert_array_equal(np.sort(net.train_indices),ids[0])
    np.testing.assert_array_equal(np.sort(net.validation_indices),ids[1])
    assert not torch.equal(before,param.detach().cpu())
    assert all(torch.isfinite(p).all() for p in net.module.parameters())
    history = net.history["reconstruction_loss_validation"]
    assert len(history) and np.isfinite(np.asarray(history,dtype=float)).all()
    net.save(str(path/"multivi"),save_anndata=False)
    return {"epochs":len(history),"batch":128,"monitor":"reconstruction_loss_validation",
            "patience":50,"external_indexing":True,"scvi":scvi.__version__}

def load(path,axes):
    model = None
    def predict(i,x):
        nonlocal model
        mats = [x if k==i else sparse.csr_matrix((x.shape[0],len(axes[m])),dtype=np.float32)
                for k,m in enumerate(MODS)]
        # scvi-tools 1.5.3 interprets a sparse all-zero first modality as minified.
        # ATAC-only queries still have exactly zero RNA, stored densely for MuData.
        if i == 1:
            mats[0] = mats[0].toarray()
        q = data(mats,axes)
        # setup_mudata creates this on the first query only, transfer_fields expects it.
        q.obs["_indices"] = np.arange(q.n_obs)
        if model is None:
            model = MULTIVI.load(str(path/"multivi"),adata=q,accelerator="gpu",device="auto")
        fn = model.get_normalized_accessibility if i==0 else model.get_normalized_expression
        return fn(adata=q, use_z_mean=True, return_numpy=True, batch_size=128)
    return predict

"""Run DGD.train and DGD.predict_new with the official unimodal data path."""
import sys
from types import SimpleNamespace
import torch
import numpy as np
import pandas as pd
from scipy import sparse
from anndata import AnnData
from main import BASE, MODS, DIMS

sys.path.insert(0,str(BASE/"model/multiDGD/src"))
from multiDGD import DGD
from multiDGD.nn._decoder import Decoder
from multiDGD.latent import GaussianMixture

def dataset(matrices, axes, splits, mods, depths):
    index = [x for m in mods for x in axes[m]]
    var = pd.DataFrame(dict(modality=[m for m in mods for _ in axes[m]]),index=index)
    obs = pd.DataFrame({"train_val_test":splits},index=np.arange(len(splits)).astype(str))
    for m,depth in zip(mods,depths):
        obs[m+"_depth"] = depth
    return AnnData(sparse.hstack(matrices,format="csr"),obs=obs,var=var)

# Only the quantitative DGD entry changes upstream defaults.
RATE_INIT = "empirical"
DGD_PARAMS = {"n_components":21, "sd_mean":0.2, "decoder_l1":0.001}
TRAIN_Z_SD = 0.05

@torch.no_grad()
def initialize_rates(decoder, train, mode):
    """Initialize from the training split only, in full-library rate units."""
    for i, head in enumerate(decoder.out_modules):
        b = train.bias(i)
        if mode == "uniform":
            b = b.sigmoid().mean().logit().expand_as(b)
        elif mode != "empirical":
            raise ValueError("Unknown rate initialization: " + mode)
        head.fc[-1].bias.copy_(b)


@torch.no_grad()
def initialize_training(net, train):
    initialize_rates(net.decoder, train, RATE_INIT)
    # DGD takes one embedding step per epoch. At z=0 the first decoder
    # weight would receive only shrinkage for the entire first epoch.
    net.representation.z.normal_(0, TRAIN_Z_SD)


def source_variation(predict, val):
    """Catch constant decoders after reloading. No target or labels used."""
    ids = np.linspace(0,val[0].shape[0]-1,min(512,val[0].shape[0]),dtype=int)
    variation = {}
    for i in range(2):
        y = predict(i,val[i][ids],val.depth[i][ids])
        avg = np.linalg.norm(y.mean(0,dtype=np.float64))
        rel = np.linalg.norm(y.std(0,dtype=np.float64))/avg if avg>0 else 0.
        target = MODS[1-i]
        variation[target] = float(rel)
        if not np.isfinite(rel) or rel < 1e-3:
            raise RuntimeError(f"multiDGD {target} predictions collapsed on Dev32 (relative SD={rel:.4g})")
    return variation


def fit(train,val,axes,path,smoke):
    x = dataset([sparse.vstack([a,b],format="csr") for a,b in zip(train,val)],axes,
                ["train"]*train[0].shape[0]+["validation"]*val[0].shape[0],MODS,[np.concatenate(pair) for pair in zip(train.depth,val.depth)])
    # Only use the number of annotated states, never donor-level labels as input.
    net = DGD(x,parameter_dictionary=DGD_PARAMS.copy(),random_seed=42,
              save_dir=str(path)+"/",model_name="dgd")
    assert net.train_set.modalities == MODS and all(net.param_dict[k]==v for k,v in DGD_PARAMS.items())
    assert net.train_set.n_sample==train[0].shape[0] and net.val_set.n_sample==val[0].shape[0]
    initialize_training(net, train)
    w = next(net.decoder.parameters())
    before = w.detach().clone()
    net.train(n_epochs=1 if smoke else 500,stop_with="loss",stop_after=10,train_minimum=50)
    for data,split in ((net.train_set,train),(net.val_set,val)):
        np.testing.assert_array_equal(data.library.cpu().numpy(),np.column_stack(split.depth))
    assert not torch.equal(w,before) and all(torch.isfinite(t).all() for t in net.parameters())
    assert np.isfinite(net.history["reconstruction_loss"]).all()
    net.save()
    net.history.to_csv(path/"training_history.tsv",sep="\t",index=False)
    # Save a compact copy so inference does not require loading 562648 training embeddings.
    torch.save(dict(decoder=net.decoder.state_dict(),gmm=net.gmm.state_dict(),
                    settings={k:net.param_dict[k] for k in
                              ["n_hidden","n_units","n_hidden_modality","n_features_per_modality",
                               "modalities","decoder_width","latent_dimension","n_components",
                               "softball_scale","softball_hardness","sd_mean","sd_sd","dirichlet_a"]}),
               path/"inference.pt")
    return {"epochs":int(net.history["epoch"].nunique()),"batch":128,"gmm":DGD_PARAMS["n_components"],
            "patience":10,"minimum":50,"source_optimization":20,
            "decoder_l1":DGD_PARAMS["decoder_l1"],"rate_init":RATE_INIT,
            "sd_mean":DGD_PARAMS["sd_mean"],"train_z_sd":TRAIN_Z_SD,
            "dev_source_relative_sd":None if smoke else source_variation(load(path,axes),val)}

class Predictor(DGD):
    """DGD requires the training modalities but not the individual training embeddings."""
    def __init__(self,ckpt):
        torch.nn.Module.__init__(self)
        p = self.param_dict = ckpt["settings"]
        self.train_set = SimpleNamespace(modalities=p["modalities"])
        self._scaling = "sum"
        self.correction_gmm = None
        self.decoder = Decoder(p["latent_dimension"],p)
        self.gmm = GaussianMixture(p["n_components"],p["latent_dimension"],
            mean_init=(p["softball_scale"],p["softball_hardness"]),sd_init=(p["sd_mean"],p["sd_sd"]),
            weight_alpha=p["dirichlet_a"])
        for key in ["decoder","gmm"]:
            module = getattr(self,key)
            module.load_state_dict(ckpt[key],strict=True)
            module.cuda().eval().requires_grad_(False)

    def save(self,*args,**kwargs):
        # Upstream predict_new unconditionally saves the test embedding over the model.
        # The trained checkpoint must stay read-only.
        pass

def load(path,axes):
    net = Predictor(torch.load(path/"inference.pt",map_location="cpu",weights_only=True))
    def predict(i,x,source_depth):
        source = dataset([x],axes,["test"]*x.shape[0],[MODS[i]],[source_depth])
        with torch.enable_grad():
            net.predict_new(testdata=source,n_epochs=20)
        assert net.test_modality_translator==[i]
        np.testing.assert_array_equal(net.test_set.library.cpu().numpy(),source_depth[:,None])
        with torch.no_grad():
            return net.decoder(net.test_rep.z)[1-i].cpu().numpy()
    return predict

"""Canonical scPair predictive networks. The embedding mapping task is unused."""
import sys
import numpy as np
import pandas as pd
import torch
from main import BASE,DIMS
sys.path.insert(0,str(BASE/"model/scPair"))
from scpair.model import scPair_object

NAMES = ("Gene Expression","Peaks")
def setup(smoke):
    return scPair_object(scobj=None,modalities=dict(zip(NAMES,("zinb","ber"))),cov=None,
        SEED=42,device=torch.device("cuda"),max_epochs=1 if smoke else 1000,
        hidden_layer=[900,40],batch_size=130,add_linear_layer=True,
        zero_inflated=True,dispersion="feature-cell",infer_library_size_rna=False,
        infer_library_size_atac=True,sample_factor_rna=True,sample_factor_atac=False,
        early_stopping_patience=25,save_model=False)

def pack(xs,split):
    # Reproduce data_loader_builder's tensor names without densifying the joint AnnData twice.
    out = {}
    for i, (m,x) in enumerate(zip(NAMES,xs)):
        k = m+"_"+split
        v = torch.from_numpy(x.toarray()).float()
        if i:
            v = v.gt(0).float()
        out[k+"_mtx"] = v
        out[k+"_lib"] = v.sum(1,keepdim=True)
        out[k+"_cov"] = None
    return out

def fit(train,val,axes,path,smoke):
    net = setup(smoke)
    enc,dec = net.train_predicting_networks(pack(train,"train"),pack(val,"val"),None)
    assert all(m.add_linear_layer for m in enc.values())
    assert all(torch.isfinite(p).all() for m in [*enc.values(),*dec.values()] for p in m.parameters())
    torch.save({key:{k:m.state_dict() for k,m in group.items()}
                for key,group in [("encoder",enc),("decoder",dec)]},path/"predictors.pt")
    return {"epoch_limit_per_direction":net.max_epochs,"batch":net.batch_size,"patience":25,
            "distributions":net.modalities,"linear_layer":True,"dispersion":net.dispersion}

def load(path,axes):
    net = setup(False)
    weights = torch.load(path/"predictors.pt",map_location="cpu",weights_only=True)
    net.encoder_dict, net.decoder_dict = {},{}
    for i,m in enumerate(NAMES):
        target = NAMES[1-i]
        key = m+" to "+target
        enc = net.input_module(DIMS[i],0,net.hidden_layer,activation=net.activation,
              layernorm=net.layernorm,batchnorm=net.batchnorm,dropout_rate=net.dropout_rate,
              add_linear_layer=net.add_linear_layer,infer_library_size=i==0)
        extra = {} if i==0 else dict(dispersion=net.dispersion,zero_inflated=net.zero_inflated)
        dec = net.output_module[net.modalities[target]](DIMS[1-i],0,net.hidden_layer,
              infer_library_size=i==0,sample_factor=i==1,feature_factor=False,**extra)
        enc.load_state_dict(weights["encoder"][key],strict=True)
        dec.load_state_dict(weights["decoder"][key],strict=True)
        net.encoder_dict[key],net.decoder_dict[key] = enc.cuda().eval(),dec.cuda().eval()

    @torch.no_grad()
    def predict(i,x):
        # predict() loops over both directions. The other direction sees only zero placeholders.
        n = x.shape[0]
        net.test_metadata = pd.DataFrame(index=np.arange(n))
        net.data_loader_dict_test = {}
        for j,m in enumerate(NAMES):
            v = torch.from_numpy(x.toarray()).float() if i==j else torch.zeros(n,DIMS[j])
            net.data_loader_dict_test[m+"_test_mtx"] = v.gt(0).float() if j else v
        net.reference_embeddings()
        return net.predict()[NAMES[1-i]+"_test"]
    return predict

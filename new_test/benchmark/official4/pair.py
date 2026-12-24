"""Canonical scPair predictive networks. The embedding mapping task is unused."""
import sys
import numpy as np
import torch
from main import BASE,DIMS
sys.path.insert(0,str(BASE/"model/scPair"))
from scpair.model import scPair_object

NAMES = ("Gene Expression","Peaks")
def setup(smoke):
    return scPair_object(scobj=None,modalities=dict(zip(NAMES,("nb","nb"))),cov=None,
        SEED=42,device=torch.device("cuda"),max_epochs=1 if smoke else 1000,
        hidden_layer=[900,40],batch_size=130,add_linear_layer=True,
        zero_inflated=False,dispersion="feature",infer_library_size_rna=False,
        infer_library_size_atac=False,sample_factor_rna=True,sample_factor_atac=True,
        early_stopping_patience=25,save_model=False)

def pack(xs,split):
    # Reproduce data_loader_builder's tensor names without densifying the joint AnnData twice.
    out = {}
    for i, (m,x) in enumerate(zip(NAMES,xs)):
        k = m+"_"+split
        v = torch.from_numpy(x.toarray()).float()
        out[k+"_mtx"] = v
        out[k+"_lib"] = torch.from_numpy(xs.depth[i][:,None])
        out[k+"_cov"] = None
    return out

def fit(train,val,axes,path,smoke):
    net = setup(smoke)
    enc,dec = net.train_predicting_networks(pack(train,"train"),pack(val,"val"),None)
    for i,m in enumerate(NAMES):
        head = dec[NAMES[1-i]+" to "+m].output_mean[0]
        assert not torch.equal(head.bias.detach().cpu(),train.bias(i))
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
              add_linear_layer=net.add_linear_layer,infer_library_size=False)
        extra = dict(dispersion=net.dispersion,zero_inflated=net.zero_inflated)
        dec = net.output_module[net.modalities[target]](DIMS[1-i],0,net.hidden_layer,
              infer_library_size=False,sample_factor=True,feature_factor=False,**extra)
        enc.load_state_dict(weights["encoder"][key],strict=True)
        dec.load_state_dict(weights["decoder"][key],strict=True)
        net.encoder_dict[key],net.decoder_dict[key] = enc.cuda().eval(),dec.cuda().eval()

    @torch.no_grad()
    def predict(i,x,source_depth):
        key = NAMES[i]+" to "+NAMES[1-i]
        cells = torch.from_numpy(x.toarray()).float().cuda()
        z,_ = net.encoder_dict[key](cells,None)
        rate,_,_,_ = net.decoder_dict[key](z,None,cells.new_ones((len(cells),1)),None)
        return rate.cpu().numpy()
    return predict

import types,sys
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

def package(name,location):
    # Load the native module files without eager plotting/training CLI imports.
    mod=types.ModuleType(name)
    mod.__path__=[str(Path(location).resolve())]
    mod.__package__=name
    sys.modules[name]=mod

def build(name,axes,pool):
    sizes=[len(axes[m]) for m in ('rna','atac')]
    if name=='scDAU':
        from dau import ScDAU
        return ScDAU(axes,pool)
    if name=='scDiffusion-X':
        from diffx import DiffX
        return DiffX(sizes,pool)
    return globals()[name](sizes,pool)

class Adapter(nn.Module):
    stages=('paired',)
    scales=('RNA proportion','ATAC proportion')

class MultiVI(Adapter):
    scales=('RNA px_scale','ATAC accessibility p')
    def __init__(self,sizes,pool):
        super().__init__()
        from scvi.module._multivae import MULTIVAE
        self.sizes=sizes
        self.net=MULTIVAE(n_input_genes=sizes[0],n_input_regions=sizes[1],n_batch=1,
                          n_obs=pool[0].shape[0],n_hidden=96,n_latent=16)
    def inputs(self,x):
        from scvi import REGISTRY_KEYS as K
        n=len(x[0])
        zero=torch.zeros((n,1),device=x[0].device,dtype=torch.long)
        return {K.X_KEY:x[0],K.ATAC_X_KEY:x[1],K.BATCH_KEY:zero,K.LABELS_KEY:zero,
                K.INDICES_KEY:torch.arange(n,device=zero.device)}
    def objective(self,stage,x,idx,step):
        return self.net(self.inputs(x))[2].loss
    def translate(self,src,v):
        x=[v.new_zeros(len(v),w) for w in self.sizes]
        x[src]=v
        g=self.net(self.inputs(x),compute_loss=False,generative_kwargs={'use_z_mean':True})[1]
        return g['p' if src==0 else 'px_scale']

class JAMIE(Adapter):
    scales=('RNA inverse PCA counts clipped at zero','ATAC inverse PCA counts clipped at zero')
    def __init__(self,sizes,pool):
        super().__init__()
        package('jamie','model/JAMIE/jamie')
        from jamie.model import edModelVar
        from sklearn.decomposition import PCA
        for i,x in enumerate(pool):
            p=PCA(32,svd_solver='arpack',random_state=42).fit(x.astype('float32'))
            self.register_buffer('basis'+str(i),torch.tensor(p.components_.copy()))
            self.register_buffer('center'+str(i),torch.tensor(p.mean_))
        self.net=edModelVar([32,32],16)
    def project(self,i,x):
        return (x-getattr(self,'center'+str(i)))@getattr(self,'basis'+str(i)).T
    def objective(self,stage,x,idx,step):
        y=[self.project(i,z) for i,z in enumerate(x)]
        e,c,r,mu,lv=self.net(*y,corr=torch.eye(len(idx),device=idx.device))
        loss=(c[0]-c[1]).square().mean()
        for i in range(2):
            kl=-.5*(1+lv[i]-mu[i].square()-lv[i].exp()).mean()
            cos=(1-F.cosine_similarity(e[i],c[i])).square().mean()
            loss=loss+(r[i]-y[i]).square().mean()+32*cos/e[i].shape[-1]+.032*kl/(1+np.exp(5-5*step))
        return loss
    def translate(self,src,v):
        j=1-src
        z=self.net.impute(self.project(src,v),[src,j])
        return (z@getattr(self,'basis'+str(j))+getattr(self,'center'+str(j))).clamp_min(0)


class multiDGD(Adapter):
    def __init__(self,sizes,pool):
        super().__init__()
        package('multiDGD','model/multiDGD/src/multiDGD')
        from multiDGD.nn._decoder import Decoder
        from multiDGD.latent import GaussianMixture,RepresentationLayer
        self.net=Decoder(16,dict(n_hidden=2,n_units=96,n_hidden_modality=1,
            n_features_per_modality=sizes,modalities=['rna','atac'],decoder_width=1))
        self.gmm=GaussianMixture(4,16,mean_init=(2.,5.))
        self.reps=RepresentationLayer(16,pool[0].shape[0])
    def objective(self,stage,x,idx,step):
        z=self.reps(idx)
        return (self.net.loss(self.net(z),x,[t.sum(1,keepdim=True) for t in x])+self.gmm(z).sum())/len(idx)
    def translate(self,src,v):
        assert not self.training and not any(p.requires_grad for p in self.parameters())
        lib=v.sum(1,keepdim=True)
        means=self.gmm.mean
        initial=torch.stack([self.net.loss(self.net(m.expand(len(v),-1))[src],v,lib,
                             mod_id=src,reduction='sample') for m in means])
        with torch.enable_grad():
            z=nn.Parameter(means[initial.argmin(0)].detach().clone())
            opt=torch.optim.Adam([z],lr=0.01)
            for _ in range(3):  # short latent inference for smoke
                opt.zero_grad()
                loss=self.net.loss(self.net(z)[src],v,lib,mod_id=src)+self.gmm(z).sum()
                loss.backward()
                opt.step()
        return self.net(z)[1-src]

class scPair(Adapter):
    def __init__(self,sizes,pool):
        super().__init__()
        package('scpair','model/scPair/scpair')
        from scpair.model import Input_Module,Output_Module_Raw
        self.enc=nn.ModuleList(Input_Module(w,0,[128,32],infer_library_size=False) for w in sizes)
        self.dec=nn.ModuleList(Output_Module_Raw(w,0,[128,32],infer_library_size=False,
                sample_factor=True,zero_inflated=False,dispersion='feature') for w in sizes)
    def cross(self,i,v,lib):
        z,_=self.enc[i](v,None)
        return self.dec[1-i](z,None,lib,None)
    def objective(self,stage,x,idx,step):
        from scpair.loss import raw_loss
        loss=0
        for i in (0,1):
            y=x[1-i]
            scale,theta,mu,pi=self.cross(i,x[i],y.sum(1,keepdim=True))
            loss=loss+raw_loss(y,mu,theta,scale,pi,likelihood='nb')
        return loss
    def translate(self,src,v):
        return self.cross(src,v,v.new_ones(1))[0]


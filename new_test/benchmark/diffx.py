import sys
import torch
from adapters import Adapter
sys.path.insert(0,'model/scDiffusion-X/scdiffusionX/src')
from scdiffusionX.Autoencoder.models.base.encoder_model import EncoderModel
from scdiffusionX.DiffusionBackbone.multimodal_script_util import (
    create_model_and_diffusion, model_and_diffusion_defaults, create_gaussian_diffusion)

class DiffX(Adapter):
    stages=('ae','diffusion')
    names=('rna','atac')
    keys=('video','audio')
    def __init__(self,sizes,pool):
        super().__init__()
        ae={m:dict(dims=[256,64],norm=True,dropout=True,dropout_p=.1) for m in self.names}
        self.ae=EncoderModel(dict(zip(self.names,sizes)),ae,0.001,0.,False,'learnt_autoencoder',
                             'dummy',multimodal=True,is_binarized=False)
        options=model_and_diffusion_defaults()
        options.update(rna_dim=[1,64],atac_dim=[1,64],num_channels=64,
                       num_res_blocks=1,resblock_updown=True,class_cond=False)
        self.net,self.diff=create_model_and_diffusion(**options)
        self.sample=create_gaussian_diffusion(steps=1000,timestep_respacing='4')
        self.register_buffer('std',torch.ones(2))
        self.pool=pool
    def norm(self,i,v):
        return v if i==0 else v.log1p()
    @torch.no_grad()
    def fit_scale(self):
        for i,key in enumerate(self.names):
            z=[]
            for start in range(0,self.pool[i].shape[0],256):
                x=torch.as_tensor(self.pool[i][start:start+256].toarray(),dtype=torch.float32,device=self.std.device)
                z.append(self.ae.encoder[key](self.norm(i,x)))
            self.std[i]=torch.cat(z).std(0).mean()*10
        assert (self.std>0).all()
        self.pool=None
    def objective(self,stage,x,idx,step):
        if self.ae.device!=idx.device: self.ae.to(idx.device)  # Lightning tracks device separately
        batch=dict(X=dict(zip(self.names,x)),X_norm={k:self.norm(i,x[i]) for i,k in enumerate(self.names)},
                   y={'dummy':torch.zeros_like(idx)})
        if stage=='ae':return self.ae(batch)[0]
        self.ae.eval()
        if step==0:self.fit_scale()
        with torch.no_grad():
            z=self.ae.encode(batch)
            pair={k:(z[self.names[i]]/self.std[i]).unsqueeze(1) for i,k in enumerate(self.keys)}
        t=torch.randint(self.diff.num_timesteps,(len(idx),),device=idx.device)
        return self.diff.multimodal_training_losses(self.net,pair,t)['loss'].mean()
    def translate(self,src,v):
        j=1-src
        z=self.ae.encoder[self.names[src]](self.norm(src,v))/self.std[src]
        shape={key:(len(v),1,64) for key in self.keys}
        pred=self.sample.conditional_p_sample_loop(self.net,shape,use_fp16=False,device=v.device,
            model_kwargs={self.keys[src]:z.unsqueeze(1)},progress=False,class_scale=0.)
        code=pred[self.keys[j]].squeeze(1)*self.std[j]
        return self.ae.decoder[self.names[j]](code).softmax(1)


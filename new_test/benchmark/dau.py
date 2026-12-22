import sys,itertools
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.feature_extraction.text import TfidfTransformer
from adapters import Adapter
sys.path.insert(0,'model/scDAU')
from models.ed import AE_RNA,AE_ATAC
from models.cross_cond_unet import CrossConditionedUNet
from utils.script_util import create_diffusion,create_dae,diffusion_defaults

class ScDAU(Adapter):
    stages=('ae','diffusion','cross')
    scales=('RNA expm1 normalized','ATAC sigmoid TF-IDF score')
    def __init__(self,axes,pool):
        super().__init__()
        chrom=[p.split(':')[0] for p in axes['atac']]
        blocks=[len(list(group)) for _,group in itertools.groupby(chrom)]
        assert len(blocks)==len(set(chrom))
        tf=TfidfTransformer()
        a=tf.fit_transform((pool[1]>0).astype('float32'))
        self.register_buffer('idf',torch.tensor(tf.idf_,dtype=torch.float32))
        self.register_buffer('maxval',torch.tensor(float(a.max())))
        self.register_buffer('median',torch.tensor(float(np.median(pool[0].sum(axis=1).A1))))
        self.ae=nn.ModuleList([AE_RNA(len(axes['rna']),256),AE_ATAC(len(chrom),blocks,256)])
        self.dae=create_dae(256,64,[512,512,256,128])
        self.diff=create_diffusion(**diffusion_defaults())
        self.cross=nn.ModuleList(CrossConditionedUNet(source_features=64,target_features=256,
            cond_features=0,enc_dims=[256,128,64,32],dec_dims=[64,128,256,512]) for _ in range(2))
    def transform(self,i,v):
        if i==0:return (self.median*v/v.sum(1,keepdim=True).clamp_min(1)).log1p()
        return (F.normalize((v>0).float()*self.idf,dim=1)/self.maxval).clamp(0,1)
    def objective(self,stage,x,idx,step):
        data=[self.transform(i,v) for i,v in enumerate(x)]
        if stage=='ae':
            return F.mse_loss(self.ae[0](data[0])[1],data[0])+F.binary_cross_entropy(self.ae[1](data[1])[1],data[1])
        self.ae.eval()
        with torch.no_grad():z=[net.encoder(v) for net,v in zip(self.ae,data)]
        if stage=='diffusion':
            a,b,c,d=self.dae(*z)
            loss=a.abs().mean()+b.abs().mean()
            for v,cond in zip(z,[c,d]):
                t=torch.randint(self.diff.num_timesteps,(len(v),),device=v.device)
                # Both modalities use unet_x in upstream utils/training.py lines 188,193.
                loss=loss+.5*self.diff.training_losses(self.dae.unet_x,v,t,{'y':cond})['loss'].mean()
            return loss
        self.dae.eval()
        with torch.no_grad(): h=[self.dae.encoder.shared_encoder(v) for v in z]
        return sum(F.mse_loss(self.cross[1-i](h[i],None),z[1-i]) for i in (0,1))
    def translate(self,src,v):
        z=self.ae[src].encoder(self.transform(src,v))
        c=self.dae.encoder.shared_encoder(z)
        out=self.ae[1-src].decoder(self.cross[1-src](c,None))
        return out if src==0 else out.clamp_min(0).expm1()


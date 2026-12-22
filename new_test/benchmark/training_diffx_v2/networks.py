"""Models for the full panel. Source-only translate(i, x) accepts no target or target depth."""
import sys,math,itertools
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import adapters as base

def make(name,axes,pool,n):
    dims=[len(axes[k]) for k in ('rna','atac')]
    if name=='scDAU':return DAU(axes,pool)
    if name=='scDiffusion-X':return DiffX(dims)
    return globals()[name](dims,pool,n)

class MultiVI(base.MultiVI):
    def __init__(self,dims,pool,n):
        nn.Module.__init__(self)
        from scvi.module._multivae import MULTIVAE
        self.sizes=dims
        self.net=MULTIVAE(n_input_genes=dims[0],n_input_regions=dims[1],
            n_batch=1,n_obs=n,n_hidden=94,n_latent=9,dropout_rate=.1,gene_likelihood='zinb')
    def parts(self,k):return [self.net]
    def loss(self,k,x,idx,epoch):
        # Single batch, no adversarial classification of a constant batch label.
        from scvi import REGISTRY_KEYS
        data=self.inputs(x)
        data[REGISTRY_KEYS.INDICES_KEY]=idx
        return self.net(data,loss_kwargs={'kl_weight':min(1.,max(1e-6,epoch/50.))})[2].loss

class scPair(base.scPair):
    def __init__(self,dims,pool,n):
        nn.Module.__init__(self)
        base.package('scpair','model/scPair/scpair')
        from scpair.model import Input_Module, Output_Module_Raw
        from scpair.utils import init_weights
        self.enc=nn.ModuleList(Input_Module(w,0,[900,40],infer_library_size=False,
            activation=nn.LeakyReLU(),dropout_rate=.1,layernorm=True,batchnorm=False) for w in dims)
        self.dec=nn.ModuleList(Output_Module_Raw(w,0,[900,40],infer_library_size=False,
            sample_factor=True,zero_inflated=False,dispersion='feature') for w in dims)
        self.apply(init_weights)
    def parts(self,k):
        i=int(k=='a2r')
        return [self.enc[i],self.dec[1-i]]
    def loss(self,k,x,idx,epoch):
        from scpair.loss import raw_loss
        i=int(k=='a2r')
        y=x[1-i]
        p,t,mu,pi=self.cross(i,x[i],y.sum(1,keepdim=True))
        return raw_loss(y,mu,t,p,pi,likelihood='nb')

class JAMIE(base.Adapter):
    scales=base.JAMIE.scales
    def __init__(self,dims,pool,n):
        super().__init__()
        base.package('jamie','model/JAMIE/jamie')
        from jamie.model import edModelVar
        self.net=edModelVar([512,512],32,dropout=.6)
        for i,w in enumerate(dims):
            # Exact covariance PCA fit on train only; no dense N x N correspondence.
            if pool is not None:
                x=pool[i]
                mean=sum(block.double().sum(0) for block in x.split(8192))/len(x)
                gram=torch.zeros(w,w,dtype=torch.float64,device=x.device)
                for a in x.split(8192):
                    z=a.double()-mean
                    gram.addmm_(z.T,z)
                eig,u=torch.linalg.eigh(gram)
                basis=u[:,-512:].flip(1).float().contiguous()
                std=(eig[-512:].sum()/(len(x)*512)).sqrt().float()
                mean=mean.float()
                del gram,u,z
            else:
                mean,basis,std=torch.zeros(w),torch.zeros(w,512),torch.ones(())
            self.register_buffer('center'+str(i),mean)
            self.register_buffer('basis'+str(i),basis)
            self.register_buffer('scale'+str(i),std)
    def parts(self,k):return [self.net]
    def project(self,i,v):
        return ((v-getattr(self,'center'+str(i)))@getattr(self,'basis'+str(i)))/getattr(self,'scale'+str(i))
    def loss(self,k,x,idx,epoch):
        # x is projected once for training. Use both log variances: upstream
        # refactor returns only the final modality's logvar in this revision.
        h=self.net.encode(x)
        z,mu,_=self.net.refactor(h)
        c=self.net.combine(z,torch.eye(len(idx),device=idx.device))
        r=self.net.decode(c)
        loss=(c[0]-c[1]).square().mean()
        for i in (0,1):
            lv=self.net.fc_vars[i](h[i])
            kl=-.5*(1+lv-mu[i].square()-lv.exp()).mean()
            # Diagonal Euclidean correspondence loss, no pairwise distance matrix.
            loss=loss+(r[i]-x[i]).square().mean()+32*(z[i]-c[i]).square().mean()+.032*kl/(1+math.exp(5-.5*epoch))
        return loss
    def translate(self,i,v):
        j=str(1-i)
        code=self.net.impute(self.project(i,v),[i,1-i])
        return ((code*getattr(self,'scale'+j))@getattr(self,'basis'+j).T+getattr(self,'center'+j)).clamp_min(0)

class multiDGD(base.Adapter):
    def __init__(self,dims,pool,n):
        super().__init__()
        base.package('multiDGD','model/multiDGD/src/multiDGD')
        from multiDGD.nn._decoder import Decoder
        from multiDGD.latent import GaussianMixture, RepresentationLayer
        self.net=Decoder(20,dict(n_hidden=2,n_units=100,n_hidden_modality=3,
            n_features_per_modality=dims,modalities=['rna','atac'],decoder_width=1))
        self.gmm=GaussianMixture(21,20,mean_init=(2.,5.),sd_init=(.02,1.))
        self.reps=RepresentationLayer(20,n)
    def parts(self,k):return [self.net,self.gmm,self.reps]
    def loss(self,k,x,idx,epoch):
        z=self.reps(idx)
        l1=sum(p.abs().sum() for key,p in self.net.named_parameters() if 'weight' in key)
        return self.net.loss(self.net(z),x,[v.sum(1,keepdim=True) for v in x])+self.gmm(z).sum()+l1
    def translate(self,i,v):
        assert not self.training and not any(p.requires_grad for p in self.parameters())
        lib=v.sum(1,keepdim=True)
        starts=self.net(self.gmm.mean)[i]
        init=torch.stack([self.net.loss(p.expand(len(v),-1),v,lib,mod_id=i,reduction='sample') for p in starts])
        with torch.enable_grad():
            z=nn.Parameter(self.gmm.mean[init.argmin(0)].detach().clone())
            opt=torch.optim.Adam([z],lr=.01,betas=(.5,.7),weight_decay=1e-4)
            for _ in range(20):
                opt.zero_grad(set_to_none=True)
                obj=self.net.loss(self.net(z)[i],v,lib,mod_id=i)+self.gmm(z).sum()
                obj.backward()
                opt.step()
        return self.net(z)[1-i]


class DAU(base.Adapter):
    scales=('RNA expm1 normalized','ATAC sigmoid TF-IDF')
    def __init__(self,axes,pool):
        super().__init__()
        from dau import AE_RNA,AE_ATAC,create_diffusion,diffusion_defaults,create_dae,CrossConditionedUNet
        chrom=[p.split(':')[0] for p in axes['atac']]
        blocks=[len(list(group)) for _,group in itertools.groupby(chrom)]
        assert len(blocks)==len(set(chrom))
        if pool is None:
            idf,top,med=torch.zeros(len(chrom)),torch.ones(()),torch.ones(())
        else:
            df=sum((v>0).sum(0) for v in pool[1].split(4096))
            idf=torch.log((1+len(pool[1]))/(1+df.double())).float()+1
            top=torch.stack([F.normalize((v>0).float()*idf,dim=1).max() for v in pool[1].split(4096)]).max()
            med=pool[0].sum(1).median().float()
        for k,v in zip(['idf','maxval','median'],[idf,top,med]):self.register_buffer(k,v)
        self.ae=nn.ModuleList([AE_RNA(len(axes['rna']),256),AE_ATAC(len(chrom),blocks,256)])
        self.dae=create_dae(256,64,[512,512,256,128])
        self.diff=create_diffusion(**diffusion_defaults())
        self.cross=nn.ModuleList(CrossConditionedUNet(source_features=64,target_features=256,
              cond_features=0,enc_dims=[256,128,64,32],dec_dims=[64,128,256,512]) for _ in range(2))
    def transform(self,i,v):
        if not i:return (self.median*v/v.sum(1,keepdim=True).clamp_min(1)).log1p()
        return (F.normalize((v>0).float()*self.idf,dim=1)/self.maxval).clamp(0,1)
    def parts(self,k):
        return [dict(rna=self.ae[0],atac=self.ae[1],dae=self.dae,r2a=self.cross[1],a2r=self.cross[0])[k]]
    def loss(self,k,x,idx,epoch):
        if k in ('rna','atac'):
            i=int(k=='atac')
            y=self.transform(i,x[i])
            out=self.ae[i](y)[1]
            return F.binary_cross_entropy(out,y) if i else F.mse_loss(out,y)
        if k=='dae':
            a,b,c,d=self.dae(*x)
            loss=a.abs().mean()+b.abs().mean()
            for v,cond in zip(x,[c,d]):
                t=torch.randint(self.diff.num_timesteps,(len(v),),device=v.device)
                # Upstream utils/training.py uses unet_x for both losses.
                loss=loss+.5*self.diff.training_losses(self.dae.unet_x,v,t,{'y':cond})['loss'].mean()
            return loss
        i=int(k=='a2r')
        return F.mse_loss(self.cross[1-i](x[i],None),x[1-i])
    def translate(self,i,v):
        z=self.ae[i].encoder(self.transform(i,v))
        c=self.dae.encoder.shared_encoder(z)
        y=self.ae[1-i].decoder(self.cross[1-i](c,None))
        return y if not i else y.clamp_min(0).expm1()

def logspace_poisson_nll(logits, counts):
    """Per-cell Poisson NLL, including lgamma. sum_j rate_ij = depth_i."""
    depth = counts.sum(dim=1, keepdim=True)
    # The product with log(depth) is zero for all-zero integer counts.
    log_rate = F.log_softmax(logits, dim=1) + depth.clamp_min(1).log()
    return (depth.squeeze(1) - (counts * log_rate).sum(1)
            + (counts + 1).lgamma().sum(1)).mean()


class DiffX(base.Adapter):
    names=('rna','atac')
    keys=('video','audio')
    def __init__(self,dims):
        super().__init__()
        from diffx import EncoderModel,create_model_and_diffusion,model_and_diffusion_defaults
        cfg={k:dict(dims=v,norm=True,norm_type='layernorm',dropout=False,dropout_p=0.)
             for k,v in zip(self.names,[[1024,512,150],[2048,1024,200]])}
        self.ae=EncoderModel(dict(zip(self.names,dims)),cfg,.001,.0001,False,'learnt_autoencoder',
            'dummy',multimodal=True,is_binarized=False)
        opts=model_and_diffusion_defaults()
        opts.update(rna_dim=[1,150],atac_dim=[1,200],num_channels=160,num_res_blocks=1,
            resblock_updown=True,class_cond=False,num_heads=4,diffusion_steps=1000,noise_schedule='linear')
        self.net,self.diff=create_model_and_diffusion(**opts)
        self.register_buffer('std',torch.ones(2))
    def parts(self,k):return [self.ae if k=='ae' else self.net]
    def norm(self,i,x):return x.log1p() if i else x
    def loss(self,k,x,idx,epoch):
        if k=='ae':
            if self.ae.device!=idx.device:self.ae.to(idx.device)
            from scvi.distributions import NegativeBinomial
            assert not (self.ae.is_binarized or self.ae.covariate_specific_theta
                        or self.ae.encoder_multimodal_joint_layers)
            z = self.ae.encode(dict(X_norm={m:self.norm(i,x[i]) for i,m in enumerate(self.names)}))
            rna, atac = x
            mu = F.softmax(self.ae.decoder['rna'](z['rna']),dim=1) * rna.sum(1,keepdim=True)
            nb = NegativeBinomial(mu=mu,theta=self.ae.theta.exp())
            rna_nll = -nb.log_prob(rna).sum(1).mean()
            return rna_nll + logspace_poisson_nll(self.ae.decoder['atac'](z['atac']),atac)
        t=torch.randint(self.diff.num_timesteps,(len(idx),),device=idx.device)
        pair={key:u.unsqueeze(1) for key,u in zip(self.keys,x)}
        return self.diff.multimodal_training_losses(self.net,pair,t)['loss'].mean()
    def translate(self,i,v):
        z=self.ae.encoder[self.names[i]](self.norm(i,v))/self.std[i]
        shape={k:(len(v),1,w) for k,w in zip(self.keys,(150,200))}
        pred=self.diff.conditional_p_sample_loop(self.net,shape,use_fp16=False,device=v.device,
             model_kwargs={self.keys[i]:z.unsqueeze(1)},progress=False,class_scale=0.)
        code=pred[self.keys[1-i]].squeeze(1)*self.std[1-i]
        return self.ae.decoder[self.names[1-i]](code).softmax(1)

@torch.no_grad()
def cache(net,key,pool,fit):
    """Cache features from frozen upstream stages, always in exact pair order."""
    net.eval()
    def mapped(i,fn):
        return torch.cat([fn(x.float()) for x in pool[i].split(1024)])
    if isinstance(net,JAMIE):
        return [mapped(i,lambda v:net.project(i,v)) for i in (0,1)]
    if isinstance(net,DAU) and key not in ('rna','atac'):
        result=[mapped(i,lambda v:net.ae[i].encoder(net.transform(i,v))) for i in (0,1)]
        if key!='dae':
            i=int(key=='a2r')
            result[i]=torch.cat([net.dae.encoder.shared_encoder(x) for x in result[i].split(1024)])
        return result
    if isinstance(net,DiffX) and key=='diffusion':
        z=[mapped(i,lambda v:net.ae.encoder[net.names[i]](net.norm(i,v))) for i in (0,1)]
        for i,u in enumerate(z):
            if fit:net.std[i]=u.std(0).mean()*10
            assert torch.isfinite(net.std[i]) and net.std[i]>0
            u.div_(net.std[i])
        return z
    return pool


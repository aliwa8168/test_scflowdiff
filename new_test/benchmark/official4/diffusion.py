"""scDiffusion-X small AE with native count heads and gradient-guided translation."""
import sys
import torch
from torch import distributed as dist
from torch.utils.data import DataLoader
import torch.nn.functional as F
import numpy as np
import yaml
from main import BASE, DIMS, MODS
from diffusion_schedule import LR, DDPM_STEPS as STEPS, GUIDANCE, stages, verify_training
ROOT = BASE/"model/scDiffusion-X"
sys.path.insert(0,str(ROOT/"scdiffusionX/src"))
import pytorch_lightning as pl
from scvi.distributions import NegativeBinomial
from scdiffusionX.Autoencoder.models.base.encoder_model import EncoderModel
from scdiffusionX.DiffusionBackbone.multimodal_script_util import (
    create_model_and_diffusion,model_and_diffusion_defaults)
from scdiffusionX.DiffusionBackbone.multimodal_train_util import TrainLoop
from scdiffusionX.DiffusionBackbone import logger

KEYS = ("video","audio")
LATENT = 64

def normalized(i,x):
    return x.log1p() if i else x

def loader(xs,shuffle):
    def batch(rows):
        counts = {m:torch.from_numpy(a[rows].toarray()) for m,a in zip(MODS,xs)}
        return dict(X=counts,X_norm={m:normalized(i,counts[m]) for i,m in enumerate(MODS)})
    return DataLoader(range(xs[0].shape[0]),batch_size=256,shuffle=shuffle,
                      collate_fn=batch,pin_memory=True,num_workers=0)

class CountAE(EncoderModel):
    # Keep the official training_step, validation_step, encoder, decoder and optimizer.
    # Evaluate the same Poisson likelihood via log_softmax to avoid underflow in log(rate).
    def _step(self,batch,dataset_type):
        z = self.encode(batch)
        r,a = batch["X"]["rna"],batch["X"]["atac"]
        mu = F.softmax(self.decoder["rna"](z["rna"]),dim=1) * r.sum(1,keepdim=True)
        nb = -NegativeBinomial(mu=mu,theta=self.theta.exp()).log_prob(r).sum(1)
        depth = a.sum(1,keepdim=True)
        log_rate = F.log_softmax(self.decoder["atac"](z["atac"]),1)+depth.clamp_min(1).log()
        pois = depth[:,0]-(a*log_rate).sum(1)+(a+1).lgamma().sum(1)
        loss = nb.mean()+pois.mean()
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite AE loss")
        self.log(dataset_type+"/loss",loss,on_epoch=True,batch_size=len(r))
        return loss

def new_ae():
    cfg = yaml.safe_load((ROOT/"script/training_autoencoder/configs/encoder/encoder_multimodal_small.yaml").read_text())
    assert all(cfg["encoder_kwargs"][m]["dims"][-1]==LATENT for m in MODS)
    assert cfg["encoder_multimodal_joint_layers"] is None and not cfg["covariate_specific_theta"]
    cfg["is_binarized"] = False
    return CountAE(in_dim=dict(zip(MODS,DIMS)),encoder_type="learnt_autoencoder",
                   conditioning_covariate="unused",**cfg)

def new_backbone():
    cfg = model_and_diffusion_defaults()
    cfg.update(rna_dim=[1,LATENT],atac_dim=[1,LATENT],num_channels=160,num_res_blocks=1,
               num_heads=4,resblock_updown=True,class_cond=False,num_class=None,
               diffusion_steps=STEPS,noise_schedule="linear",use_fp16=False)
    net,diff = create_model_and_diffusion(**cfg)
    assert diff.num_timesteps==STEPS
    return net.cuda(),diff

class SelectAE(pl.Callback):
    """Keep the best validation state on CPU, independent of the final epoch."""

    def __init__(self, stage):
        self.stage = stage
        self.state = None

    def on_validation_end(self, trainer, pl_module):
        if trainer.sanity_checking:
            return
        epoch = trainer.current_epoch + 1
        loss = float(trainer.callback_metrics["valid/loss"])
        if self.stage.observe(epoch, loss):
            self.state = {k:v.detach().cpu().clone() for k,v in pl_module.state_dict().items()}
        print("AE", epoch, "valid/loss", loss, "best", self.stage.best, flush=True)
        if self.stage.reason:
            trainer.should_stop = True


@torch.no_grad()
def latents(ae, xs, scales=None):
    ae.cuda().eval().requires_grad_(False)
    z = {m:[] for m in MODS}
    for batch in loader(xs,False):
        codes = ae.encode(batch)
        for m in MODS:
            z[m].append(codes[m])
    z = {m:torch.cat(values) for m,values in z.items()}
    if scales is None:
        scales = {m:u.std(0).mean()*10 for m,u in z.items()}
        if not all(torch.isfinite(v) and v>0 for v in scales.values()):
            raise FloatingPointError("Invalid training latent scale")
    return {k:(z[m]/scales[m]).unsqueeze(1) for k,m in zip(KEYS,MODS)}, scales


@torch.no_grad()
def validation_loss(net, diff, dev):
    # Reuse exactly the same times and noise on Dev32. Never advance the training RNG.
    n = len(dev[KEYS[0]])
    gen = torch.Generator(device=dev[KEYS[0]].device).manual_seed(42)
    total = dev[KEYS[0]].new_zeros((),dtype=torch.float64)
    training = net.training
    net.eval()
    try:
        for i in range(0,n,256):
            batch = {k:v[i:i+256] for k,v in dev.items()}
            t = torch.randint(diff.num_timesteps,(len(batch[KEYS[0]]),),
                              device=total.device,generator=gen)
            noise = {k:torch.randn(v.shape,dtype=v.dtype,device=v.device,generator=gen)
                     for k,v in batch.items()}
            values = diff.multimodal_training_losses(net,batch,t,model_kwargs={},noise=noise)
            total += values["loss"].sum(dtype=torch.float64)
    finally:
        net.train(training)
    return float(total/n)


def fit(train,val,axes,path,smoke):
    pl.seed_everything(42)
    ae_stage,df_stage = stages(smoke)
    ae = new_ae()
    selection = SelectAE(ae_stage)
    before = next(ae.encoder["rna"].parameters()).detach().clone()
    runner = pl.Trainer(accelerator="gpu",devices=1,max_epochs=ae_stage.limit,
                        callbacks=[selection],check_val_every_n_epoch=1,
                        logger=False,enable_checkpointing=False,enable_progress_bar=False,
                        default_root_dir=str(path),gradient_clip_val=1.0,log_every_n_steps=1,
                        num_sanity_val_steps=0)
    runner.fit(ae,loader(train,True),loader(val,False))
    ae_trace = ae_stage.summary()
    ae.load_state_dict(selection.state,strict=True)
    assert runner.global_step>0 and not torch.equal(before,next(ae.encoder["rna"].parameters()).detach().cpu())
    assert all(torch.isfinite(p).all() for p in ae.parameters())
    data,scales = latents(ae,train)
    dev,_ = latents(ae,val,scales)
    torch.save(dict(ae=selection.state,scales=scales,epoch=ae_stage.best),path/"encoder.pt")
    logger.configure(dir=str(path/"backbone"),format_strs=["stdout","log"])
    dist.init_process_group("nccl",rank=0,world_size=1,init_method=(path/"dist.init").as_uri())
    try:
        net,diff = new_backbone()
        loop = TrainLoop(model=net,diffusion=diff,data=None,batch_size=64,microbatch=64,
                         ema_rate="0.9999",log_interval=100,save_interval=df_stage.interval,
                         resume_checkpoint="",lr=LR,lr_anneal_steps=df_stage.limit,weight_decay=1e-4,
                         class_cond=False,use_fp16=False,use_db=False)
        assert loop.resume_step==0
        first = next(p for p in net.parameters() if p.requires_grad and p.numel()>100)
        before = first.detach().clone()
        n = train[0].shape[0]
        epoch_size = n//64
        for step in range(1,df_stage.limit+1):
            loop.step = step
            j = (step-1)%epoch_size
            if j==0:
                order = torch.randperm(n,device="cuda")
            idx = order[j*64:(j+1)*64]
            losses = loop.run_step({k:v[idx] for k,v in data.items()}, {})
            if not torch.isfinite(losses["loss"]).all():
                raise FloatingPointError("Nonfinite diffusion loss")
            if step%100==0 or step==df_stage.limit:
                logger.dumpkvs()
            if step%df_stage.interval:
                continue
            score = validation_loss(net,diff,dev)
            next_lr = loop.opt.param_groups[0]["lr"]
            if df_stage.observe(step,score):
                assert all(torch.isfinite(p).all() for p in net.parameters())
                # Match the official translation script: select and infer with raw weights.
                tmp = path/"backbone/best.partial"
                torch.save(dict(step=step,model=net.state_dict(),ema=loop.ema_params[0]),tmp)
                tmp.replace(path/"backbone/best.pt")
            print("Diffusion",step,"dev_loss",score,"best",df_stage.best,
                  "next_lr",next_lr,flush=True)
            if df_stage.reason:
                break
        assert not torch.equal(before,first)
    finally:
        dist.destroy_process_group()
    stats = dict(ae_epochs=ae_stage.run,ae_batch=256,latent=LATENT,ae_validation=ae_trace,
                 training_steps=df_stage.run,diffusion_batch=64,diffusion_validation=df_stage.summary(),
                 lr=LR,lr_anneal_steps=loop.lr_anneal_steps,next_lr=next_lr,
                 guidance=GUIDANCE,ddpm_steps=STEPS,likelihood=["nb","poisson"],
                 checkpoint="raw",sampling="gradient")
    paths = [f.relative_to(path).as_posix() for f in path.rglob("*.pt")]
    verify_training(stats,paths,smoke=smoke)
    selected = torch.load(path/"backbone/best.pt",map_location="cpu",weights_only=True)
    assert selected["step"] == df_stage.best
    return stats

def load(path,axes):
    ck = torch.load(path/"encoder.pt",map_location="cpu",weights_only=True)
    ae = new_ae()
    ae.load_state_dict(ck["ae"],strict=True)
    ae.cuda().eval().requires_grad_(False)
    scales = {m:x.cuda() for m,x in ck["scales"].items()}
    net,diff = new_backbone()
    best = torch.load(path/"backbone/best.pt",map_location="cpu",weights_only=True)
    net.load_state_dict(best["model"],strict=True)
    # The upstream checkpoint backward differentiates its inputs AND parameters.
    # Match multimodal_translation.py: eval(), no optimizer, do not disable autograd.
    net.eval()
    @torch.no_grad()
    def predict(i,x):
        v = torch.from_numpy(x.toarray()).float().cuda()
        src,tgt = MODS[i],MODS[1-i]
        z = ae.encoder[src](normalized(i,v))/scales[src]
        shape = {k:(len(v),1,LATENT) for k in KEYS}
        # This sampler internally re-enables gradients on the target latent only.
        pred = diff.conditional_p_sample_loop(net,shape,use_fp16=False,device=v.device,
                    model_kwargs={KEYS[i]:z.unsqueeze(1)},progress=False,class_scale=GUIDANCE)
        code = pred[KEYS[1-i]].squeeze(1)*scales[tgt]
        # size factor 1 gives the native relative profile, without count sampling.
        assert all(p.grad is None for p in net.parameters())
        return ae.decoder[tgt](code).softmax(1).cpu().numpy()
    return predict

"""Internal selection uses no age labels, held-out target depths, or test records."""
import contextlib,torch
from networks import cache

@contextlib.contextmanager
def evaluation(engine):
    model=engine.inference()
    with torch.random.fork_rng(devices=[0]),torch.no_grad():
        torch.manual_seed(4242)
        if engine.ema is not None:
            from diffx import create_gaussian_diffusion
            original=model.net,model.diff
            model.net=engine.ema
            # Only for internal monitoring. Training and final sampler use 1000 steps.
            model.diff=create_gaussian_diffusion(steps=1000,timestep_respacing='50')
        try:yield model
        finally:
            if engine.ema is not None:model.net,model.diff=original
            engine.train()

def grouped_score(pred,truth,n):
    # Both panels: per-cell nonnegative relative profiles, then donor x state means.
    # Equal donors; states within a donor contribute equally.
    good=n>=20
    w=good.double()/good.sum(1,keepdim=True).clamp_min(1)
    w=w/w.sum()
    a,b=[v.double().reshape(*n.shape,-1)/n.clamp_min(1)[:,:,None] for v in (pred,truth)]
    def center(x):
        return x-((w[:,:,None]*x).sum(0)/w.sum(0).clamp_min(1.e-15)[:,None])
    def dot(x,y):return ((x*y).sum(2)*w).sum()
    def ct(x):
        p=(good[:,:,None]*x).sum(0)/good.sum(0).clamp_min(1)[:,None]
        return p-p.mean(1,keepdim=True)
    ct_pcc=torch.nn.functional.cosine_similarity(ct(a),ct(b),dim=1,eps=1.e-14)[good.any(0)].mean()
    ac,bc=center(a),center(b)
    donor=dot(ac,bc)/(dot(ac,ac)*dot(bc,bc)).sqrt().clamp_min(1.e-24)
    err=dot(a-b,a-b)/dot(b,b).clamp_min(1.e-24)
    return ((1-ct_pcc)+(1-donor)+torch.log1p(err))/3

def validation(engine,pool,ds,prepared=None):
    stage=engine.s
    n=len(pool[0])
    with evaluation(engine) as net:
        if stage.mode=='native':
            data=prepared if prepared is not None else cache(net,stage.key,pool,False)
            total=torch.zeros((),device='cuda')
            for i in range(0,n,512):
                idx=torch.arange(i,min(i+512,n),device='cuda')
                x=[v[i:i+512].float() for v in data]
                total+=net.loss(stage.key,x,idx,0)*len(idx)
            return (total/n).item()
        d,s=ds
        _,inv=torch.unique(d,return_inverse=True)
        ng=int(inv.max()+1)*21
        group=inv*21+s
        counts=torch.bincount(group,minlength=ng).view(-1,21)
        assert (counts>=20).any()
        scores=[]
        for src in {'r2a':[0],'a2r':[1]}.get(stage.key,[0,1]):
            target=1-src
            sums=[torch.zeros((ng,pool[target].shape[1]),device='cuda') for _ in range(2)]
            bs=512
            for i in range(0,n,bs):
                sl=slice(i,i+bs)
                y=net.translate(src,pool[src][sl].float())
                assert y.shape==pool[target][sl].shape
                for a,b in zip(sums,[y,pool[target][sl].float()]):
                    a.index_add_(0,group[sl],b/b.sum(1,keepdim=True).clamp_min(1.e-12))
            scores.append(grouped_score(*sums,counts))
        return torch.stack(scores).mean().item()

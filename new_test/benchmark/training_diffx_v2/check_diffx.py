"""Synthetic tests. No CIMA data or checkpoints are read."""
import torch
from engine import Engine,PLANS,device
from networks import DiffX,logspace_poisson_nll
device()
for y in ([2.,0.,1.],[2.,1.,0.],[0.,0.,0.]):
    x=torch.tensor([[0.,-105.03,-5.]],device='cuda',requires_grad=True)
    c=x.new_tensor([y])
    got=logspace_poisson_nll(x,c)
    gx=torch.autograd.grad(got,x)[0]
    if sum(y):
        q=x.detach().double().requires_grad_()
        ref=-torch.distributions.Poisson(q.softmax(1)*c.double().sum()).log_prob(c.double()).sum()
        gq=torch.autograd.grad(ref,q)[0]
        torch.testing.assert_close(gx,gq.float(),rtol=2e-5,atol=1e-6)
        torch.testing.assert_close(got,ref.float(),rtol=2e-5,atol=1e-6)
    else: assert got.item()==0 and not gx.any()
print('PASS underflow, zero and positive targets, empty depth')
net=DiffX([48,96]).cuda()
x=[torch.randint(0,4,(16,w),device='cuda').float() for w in (48,96)]
idx=torch.arange(16,device='cuda')
net.ae.to(idx.device)
batch=dict(X=dict(zip(net.names,x)),X_norm={'rna':x[0],'atac':x[1].log1p()},y={'dummy':torch.zeros_like(idx)})
ref=net.ae(batch)[0]
got=net.loss('ae',x,idx,0)
torch.testing.assert_close(got,ref,rtol=1e-5,atol=1e-5)
a,b=[torch.autograd.grad(loss,list(net.ae.parameters())) for loss in (got,ref)]
for u,v in zip(a,b):torch.testing.assert_close(u,v,rtol=1e-3,atol=2e-5)
print('PASS native value and gradients',float(got),float(ref),len(a))
for s in PLANS['scDiffusion-X']:
    eng=Engine('scDiffusion-X',net,s,[v.repeat(4,1) for v in x])
    eng.start(0)
    par=eng.params[0]
    before=par.detach().clone()
    hook=par.register_hook(lambda g:torch.full_like(g,float('nan')))
    try:eng.update(0)
    except FloatingPointError as e:assert 'before optimizer' in str(e)
    else:raise AssertionError('bad gradient accepted')
    assert torch.equal(par,before) and not eng.opt.state
    hook.remove()
    assert torch.isfinite(eng.update(0))
    print('PASS',s.key,'bad gradient rejected, finite step accepted')
print('ALL PASS')

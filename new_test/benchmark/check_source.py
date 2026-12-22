"""Reload in a new process, perturb the sole input under the same noise."""
import random,sys,json,os
from pathlib import Path
import torch,numpy as np
from scipy import sparse
from smoke import sha,build
name=sys.argv[1]
out=Path(sys.argv[2])
info=json.loads((out/'passed.json').read_text())
assert info['model']==name and info['gpu']==os.environ['CUDA_VISIBLE_DEVICES']
assert torch.cuda.device_count()==1
torch.cuda.set_per_process_memory_fraction(0.05,0)
base=Path('data/smoke42')
assert sha(base/'meta.json')==info['inputs']
meta=json.loads((base/'meta.json').read_text())
assert all(sha(base/k)==v for k,v in meta['files'].items())
fit=np.array([d['fit'] for d in meta['donors']])[np.load(base/'d.npy')]
q=np.flatnonzero(~fit)[:64]
mat=[sparse.load_npz(base/(m+'.npz')) for m in ('rna','atac')]
assert sha(out/'smoke.pt')==info['checkpoint']
net=build(name,meta['axes'],[x[fit] for x in mat]).cuda()
net.load_state_dict(torch.load(out/'smoke.pt',map_location='cpu',weights_only=True))
net.requires_grad_(False).eval()
@torch.no_grad()
def pred(i,v):
    torch.manual_seed(642)
    random.seed(642)
    np.random.seed(642)
    return net.translate(i,v).detach()
result={}
for i,m in enumerate(('rna','atac')):
    x=torch.tensor(mat[i][q].toarray(),device='cuda',dtype=torch.float32)
    p=pred(i,x)
    delta=(p-pred(i,x.flip(0))).abs()
    repeat=(p-pred(i,x)).abs()
    result[m]=dict(max_change=delta.max().item(),mean_change=delta.mean().item(),replay_max=repeat.max().item())
    print(m,result[m])
    assert torch.isfinite(delta).all() and delta.mean()>repeat.mean()*10 and delta.max()>repeat.max()
(out/'source_check.json').write_text(json.dumps(result,indent=2))


import copy,hashlib,json,math,time,os,random,subprocess
from pathlib import Path
import numpy as np
from scipy import sparse
import torch
from networks import make,cache
from plan import PLANS

GPU='GPU-a03c9722-3bc7-c1ed-1d99-b492d649caf7'
ROOT=Path(__file__).resolve().parent
def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(8*1024**2),b''):h.update(b)
    return h.hexdigest()
def now():
    torch.cuda.synchronize()
    return time.perf_counter()
def write_json(dst,info):
    tmp=dst.with_suffix('.json.tmp')
    tmp.write_text(json.dumps(info,indent=2,allow_nan=False))
    tmp.replace(dst)
def device():
    assert os.environ['CUDA_VISIBLE_DEVICES']==GPU and torch.cuda.device_count()==1
    assert subprocess.check_output(['nvidia-smi','-i','1','--query-gpu=uuid','--format=csv,noheader'],text=True).strip()==GPU
    torch.cuda.set_per_process_memory_fraction(.46,0)
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32=False
    print('GPU 1',GPU,torch.cuda.get_device_name(0),torch.__version__,flush=True)
def load(split):
    root=Path('data')/dict(train='train284',validation='dev32')[split]
    meta=json.loads((root/'meta.json').read_text())
    assert meta['split']==split and meta['n_cells']==(562648 if split=='train' else 63807)
    assert len(meta['donors'])==(284 if split=='train' else 32)
    assert all(sha(root/k)==v for k,v in meta['files'].items())
    arrays=[]
    for m,w in [('rna',2283),('atac',8979)]:
        a=sparse.load_npz(root/(m+'.npz'))
        assert a.shape==(meta['n_cells'],w) and a.data.min()>=0
        assert hashlib.sha256(chr(10).join(meta['axes'][m]).encode()).hexdigest()==meta[m]['axis_sha256']
        dtype=torch.int16 if a.data.max()<32768 else torch.int32
        x=torch.empty(a.shape,device='cuda',dtype=dtype)
        for i in range(0,len(x),8192):
            block=a[i:i+8192].toarray()
            x[i:i+len(block)].copy_(torch.from_numpy(block))
        arrays.append(x)
        del a
    ds=[torch.from_numpy(np.load(root/(k+'.npy'))).long().cuda() for k in ('d','s')]
    return meta,arrays,ds

def model(name,meta,pool):
    return make(name,meta['axes'],pool,meta['n_cells']).cuda()
def activate(net,parts):
    net.eval().requires_grad_(False)
    for p in parts:p.train().requires_grad_(True)
def optimizer(name,s,parts):
    if name=='scPair':
        from scpair.utils import add_weight_decay
        groups=[]
        for j,p in enumerate(parts):
            a,b,*_=add_weight_decay(p,output_layer=['output'] if j else [])
            groups.extend([dict(params=a,weight_decay=1e-9),dict(params=b,weight_decay=0.)])
        return torch.optim.AdamW(groups,lr=s.lr),None
    if name=='multiDGD':
        args=dict(betas=(.5,.7),weight_decay=1e-4)
        main=torch.optim.Adam([dict(params=parts[0].parameters(),lr=1e-4),dict(params=parts[1].parameters(),lr=.01)],**args)
        return main,torch.optim.Adam(parts[2].parameters(),lr=.01,**args)
    params=[p for part in parts for p in part.parameters()]
    if name in ('MultiVI','scDiffusion-X'):
        return torch.optim.AdamW(params,lr=s.lr,weight_decay=1e-3 if name=='MultiVI' else 1e-4),None
    return torch.optim.Adam(params,lr=s.lr,weight_decay=1e-5 if s.key in ('r2a','a2r') else 0.),None

class Engine:
    def __init__(self,name,net,s,pool):
        self.name,self.net,self.s=name,net,s
        self.n=len(pool[0])
        self.it=s.interval(self.n)
        self.parts=net.parts(s.key)
        self.x=cache(net,s.key,pool,True)
        self.train()
        self.opt,self.rep=optimizer(name,s,self.parts)
        self.params=[p for part in self.parts for p in part.parameters()]
        self.ema=copy.deepcopy(net.net).eval().requires_grad_(False) if s.key=='diffusion' else None
        self.order=None
    def train(self):
        activate(self.net,self.parts)
    def indices(self,step):
        s=self.s
        if self.name=='JAMIE':
            # JAMIE resamples independent diagonal paired batches.
            return torch.as_tensor(self.rng.choice(self.n,s.batch,replace=False),device='cuda')
        batches=self.n//s.batch if s.drop else math.ceil(self.n/s.batch)
        epoch,pos=divmod(step,batches)
        if self.order is None or pos==0:
            g=torch.Generator(device='cuda').manual_seed(42+epoch)
            self.order=torch.randperm(self.n,generator=g,device='cuda')
        return self.order[pos*s.batch:(pos+1)*s.batch]
    def start(self,step):
        self.rng=np.random.default_rng(42+step//self.it)
        if self.rep:self.rep.zero_grad(set_to_none=True)
    def update(self,step):
        s=self.s
        idx=self.indices(step)
        if self.ema is not None:
            self.opt.param_groups[0]['lr']=s.lr*(1-step/300000.)
        if self.name=='scDAU' and s.key in ('rna','atac'):
            i=int(s.key=='atac')
            x=[None,None]
            x[i]=self.x[i].index_select(0,idx).float()
        else:
            x=[u.index_select(0,idx).float() for u in self.x]
        self.opt.zero_grad(set_to_none=True)
        loss=self.net.loss(s.key,x,idx,step//self.it)
        if not torch.isfinite(loss).item():
            raise FloatingPointError(f'{self.name} {s.key} step {step+1}: nonfinite loss')
        loss.backward()
        try:
            if s.key=='ae':
                torch.nn.utils.clip_grad_norm_(self.params,1.,error_if_nonfinite=True)
            elif s.key=='diffusion':
                # Check all gradients without clipping the diffusion model.
                norms=torch._foreach_norm([p.grad for p in self.params if p.grad is not None])
                if not torch.isfinite(torch.stack(norms)).all().item():
                    raise FloatingPointError('nonfinite diffusion gradient')
        except (RuntimeError,FloatingPointError) as exc:
            raise FloatingPointError(f'{self.name} {s.key} step {step+1} before optimizer: {exc}') from exc
        self.opt.step()
        if self.ema is not None:
            with torch.no_grad():
                torch._foreach_lerp_(list(self.ema.parameters()),[p.detach() for p in self.params],.0001)
        if self.rep is not None and (step+1)%self.it==0:
            self.rep.step()
        return loss.detach()
    def validate_params(self):
        assert all(torch.stack([p.isfinite().all() for p in part.parameters()]).all().item() for part in self.parts)
    def inference(self):
        self.net.eval().requires_grad_(False)
        return self.net

def clocktime(stage,actual,elapsed):
    print(stage,actual,'steps in',round(elapsed,3),'s',flush=True)


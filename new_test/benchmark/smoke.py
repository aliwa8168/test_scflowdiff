"""Only tiny optimization steps on train donors. No official evaluation."""
import os,sys,random,hashlib,time,json,subprocess
from pathlib import Path
import torch,numpy as np
from scipy import sparse
from adapters import build

def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for chunk in iter(lambda:f.read(1048576),b''): h.update(chunk)
    return h.hexdigest()

def main(name,out):
    t=time.time()
    assert torch.cuda.device_count()==1 and os.environ['CUDA_VISIBLE_DEVICES'].startswith('GPU-a03c9722-')
    torch.cuda.set_per_process_memory_fraction(0.05,0)
    print(torch.__version__,torch.cuda.get_device_properties(0))
    random.seed(42); np.random.seed(42); torch.manual_seed(42)
    base=Path('data/smoke42')
    meta=json.loads((base/'meta.json').read_text())
    assert meta['split']=='train' and len(meta['donors'])==12
    assert all(sha(base/f)==val for f,val in meta['files'].items())
    d,s,rows=[np.load(base/(k+'.npy')) for k in ('d','s','rows')]
    fit=np.array([v['fit'] for v in meta['donors']])[d]
    train=np.flatnonzero(fit); query=np.flatnonzero(~fit)
    assert len(train)<=16000 and len(query)<=8000 and not set(d[train])&set(d[query])
    modes=('rna','atac')
    mat=[sparse.load_npz(base/(m+'.npz')) for m in modes]
    assert [x.shape[1] for x in mat]==[2283,8979]
    rng=np.random.default_rng(42)
    def batch(x,i): return torch.tensor(x[i].toarray(),device='cuda',dtype=torch.float32)
    model=build(name,meta['axes'],[x[train] for x in mat]).cuda()
    trace=[]
    for stage in model.stages:
        model.train()
        opt=torch.optim.Adam(model.parameters(),lr=0.0005)
        for step in range(2):
            idx=rng.choice(len(train),32,replace=False)
            x=[batch(v,train[idx]) for v in mat]
            opt.zero_grad(set_to_none=True)
            loss=model.objective(stage,x,torch.as_tensor(idx,device='cuda'),step)
            assert torch.isfinite(loss)
            loss.backward()
            norm=torch.nn.utils.clip_grad_norm_(model.parameters(),100.,error_if_nonfinite=True)
            assert norm.item()>0
            k,p=next((k,p) for k,p in model.named_parameters() if p.grad is not None and p.grad.abs().max()>0)
            before=p.detach().clone()
            opt.step()
            assert not torch.equal(p,before)
            trace.append(dict(stage=stage,loss=loss.item(),grad=norm.item(),changed=k))
            print(trace[-1])
        del opt,loss
    model.eval().requires_grad_(False)
    assert all(torch.isfinite(p).all() for p in model.parameters())
    def predict(src,ids):
        torch.manual_seed(123)
        with torch.no_grad(): return model.translate(src,batch(mat[src],ids)).detach().cpu()
    probes=[predict(i,query[:32]) for i in range(2)]
    ck=out/'smoke.pt'
    torch.save(model.state_dict(),ck)
    with torch.no_grad():
        for p in model.parameters(): p.zero_()
    model.load_state_dict(torch.load(ck,weights_only=True,map_location='cpu'))
    for i,v in enumerate(probes):
        torch.testing.assert_close(predict(i,query[:32]),v,rtol=1e-4,atol=1e-6)
    print('checkpoint roundtrip OK')
    groups=d[query]*21+s[query]
    count=np.bincount(groups,minlength=252)
    result=dict(model=name,split='train',gpu=os.environ['CUDA_VISIBLE_DEVICES'],seed=42,
                git=subprocess.check_output(['git','-C','model/'+name,'rev-parse','HEAD'],text=True).strip(),
                torch=str(torch.__version__),checkpoint=sha(ck),trace=trace,inputs=sha(base/'meta.json'),
                train_pool=len(train),query=len(query),query_order=hashlib.sha256(rows[query].tobytes()).hexdigest(),
                translation={},clock='feature interface only',formal=False)
    torch.manual_seed(4321)
    for src in (0,1):
        m=modes[1-src]; width=len(meta['axes'][m])
        sums=np.zeros((252,width),dtype=np.float64)
        low=np.inf;high=-np.inf;var=0
        with torch.no_grad():
            for start in range(0,len(query),128):
                ids=query[start:start+128]
                y=model.translate(src,batch(mat[src],ids)).detach().cpu().numpy()
                assert y.shape==(len(ids),width) and np.isfinite(y).all()
                low=min(low,float(y.min())); high=max(high,float(y.max()))
                var+=float(y.var(axis=0).mean())
                for g in np.unique(groups[start:start+len(ids)]):
                    sums[g]+=y[groups[start:start+len(ids)]==g].sum(0,dtype=np.float64)
        assert var>0 and high>0 and low>=0
        qd=np.unique(d[query]); use=(qd[:,None]*21+np.arange(21)).ravel()
        file=out/(m+'_groups.npz')
        np.savez_compressed(file,groups=use,n=count[use],mean=sums[use]/count[use,None].clip(1))
        result['translation'][m]=dict(width=width,scale=model.scales[1-src],minimum=low,maximum=high,groups_ge20=int((count>=20).sum()),sha256=sha(file))
        print(m,result['translation'][m])
    result.update(peak_MiB=round(torch.cuda.max_memory_allocated()/2**20,1),seconds=round(time.time()-t,2))
    (out/'passed.json').write_text(json.dumps(result,indent=2))
    print('PASS',result['seconds'])
if __name__=='__main__':main(sys.argv[1],Path(sys.argv[2]))

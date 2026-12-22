"""500 training batches in total. Never persist optimizer state or trained weights."""
import sys,os,json,time,math,subprocess,statistics,gc
from pathlib import Path
import torch
from dataclasses import asdict
from engine import device,now,sha,load,model,Engine,PLANS,GPU,write_json,ROOT
from validation import validation

def gpu():
    def query(key,spec):
        return subprocess.check_output(['nvidia-smi','-i','1','--query-'+key+'='+spec,'--format=csv,noheader,nounits'],text=True).strip()
    apps=query('compute-apps','pid,used_memory')
    return dict(gpu_util_free=query('gpu','utilization.gpu,memory.free'),others=[s for s in apps.splitlines() if s.split(',')[0]!=str(os.getpid())])

def run(name,out):
    before=gpu()
    device()
    start=now()
    meta,x,ds=load('train')
    loadtime=now()-start
    print('Loaded',meta['n_cells'],loadtime,before)
    m=model(name,meta,x)
    info=dict(model=name,source='train284',gpu=GPU,torch=str(torch.__version__),device=torch.cuda.get_device_name(0),
              git=subprocess.check_output(['git','-C','model/'+name,'rev-parse','HEAD'],text=True).strip(),
              n=meta['n_cells'],data=sha(Path('data/train284/meta.json')),stages=[],load_s=loadtime,prepare_model_s=now()-start-loadtime,
              sources={f.name:sha(f) for f in ROOT.glob('*.py') if f.name not in ('formal.py','report.py')},before=before)
    print('Model prepared',info['prepare_model_s'])
    for s in PLANS[name]:
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        t=now()
        eng=Engine(name,m,s,x)
        eng.start(0)
        prep=now()-t
        pre=gpu()
        print('stage',s,'prep',prep,'gpu',pre)
        snap=[p.detach().clone() for p in eng.params]
        losses=[]
        times=[]
        warm=min(25,s.bench//5)
        start=now()
        for step in range(s.bench):
            loss=eng.update(step)
            losses.append(loss)
            if step+1==warm:
                warm_s=now()-start
                t=now()
            if step+1>warm and ((step+1-warm)%25==0 or step+1==s.bench):
                end=now()
                times.append((step+1-warm-sum(a for a,b in times),end-t))
                t=now()
        post=gpu()
        peak=torch.cuda.max_memory_allocated()
        a=torch.stack(losses)
        assert a.isfinite().all()
        eng.validate_params()
        changed=sum(not torch.equal(p,b) for p,b in zip(eng.params,snap))
        assert changed>0
        del snap
        secs=sum(t for _,t in times)
        ms=1000*secs/(s.bench-warm)
        print('completed',s.key,s.bench,'warmup',warm,'ms/step',ms,'loss',a[0].item(),a[-1].item(),'peak',peak)
        # Time a small train-only proxy for the formal validation pass. No Dev32 data.
        size=2048 if s.key=='diffusion' else 8192
        t=now()
        score=validation(eng,[v[:size] for v in x],[v[:size] for v in ds])
        probe=now()-t
        assert math.isfinite(score)
        entry=dict(**asdict(s),prep_s=prep,steps=s.bench,warmup=warm,warm_s=warm_s,timed=s.bench-warm,
            seconds=secs,ms=ms,blocks=times,median_ms=statistics.median(1000*d/c for c,d in times),
            min_loss=float(a.min()),max_loss=float(a.max()),params_changed=changed,
            peak_mib=peak/2**20,pre=pre,post=post,validation_proxy_n=size,validation_proxy_s=probe,
            validation_estimate_s=probe*math.ceil(63807/512)/(size//512),
            full_steps=s.limit(len(x[0])),interval=eng.it)
        info['stages'].append(entry)
        print('proxy time',probe)
        write_json(out/'progress.json',info)
        del eng
    assert sum(j['steps'] for j in info['stages'])==500
    info['end']=gpu()
    write_json(out/'timing.json',info)
    print('PASS',name,'500')
if __name__=='__main__':run(sys.argv[1],Path(sys.argv[2]))

"""Build only the requested donor block. Never materialize Test78 here."""
import argparse,sys,json,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import prepare_smoke as p
import numpy as np
import pandas as pd
import h5py
from scipy import sparse

def prepare(split):
    start=time.perf_counter()
    dest=Path('data')/('train284' if split=='train' else 'dev32')
    lock=dest/'meta.json'
    if lock.exists():
        old=json.loads(lock.read_text())
        p.require(old['split']==split and all(p.sha(dest/k)==v for k,v in old['files'].items()),'existing pack')
        print('Verified',dest)
        return
    axes=p.panel()
    donors=[]
    seen=set()
    paths=[]
    for sex,counts in [('female',(160,18,46)),('male',(124,14,32))]:
        path=p.BASE/'splits'/f'{sex}_split.csv'
        paths.extend([path,p.BASE/sex/'feature_contract.json'])
        t=pd.read_csv(path,usecols=['sample_id','benchmark_split'])
        p.require(t.sample_id.is_unique and not seen.intersection(t.sample_id),'donor overlap')
        seen.update(t.sample_id)
        p.require(t.benchmark_split.value_counts().to_dict()==dict(zip(['train','validation','sealed_test'],counts)),'split')
        donors.extend(dict(id=name,sex=sex) for name in sorted(t.sample_id[t.benchmark_split==split]))
    dest.mkdir(exist_ok=True)
    p.OUT=dest
    info=dict(split=split,axes=axes,donors=donors,source=str(p.PAIRED.resolve()),seed=42,
        inputs={str(path):p.sha(path) for path in paths},program=p.sha(Path(__file__)))
    with h5py.File(p.PAIRED,'r') as f:
        r,a=[f['mod/'+m+'/obs'] for m in axes]
        sample=p.text_field(r,'sample_id')
        donor=pd.Index([v['id'] for v in donors]).get_indexer(sample)
        rows=np.flatnonzero(donor>=0)
        d=donor[rows]
        state=p.text_field(r,'cell_type')[rows]
        states=sorted(set(state))
        s=pd.Index(states).get_indexer(state)
        p.require(len(rows)==(562648 if split=='train' else 63807) and len(set(d))==len(donors),'records')
        p.require(len(states)==21 and np.array_equal(sample[rows],p.text_field(a,'sample_id')[rows]),'paired donors')
        p.require(np.array_equal(state,p.text_field(a,'cell_type')[rows]),'paired states')
        for block in np.split(rows,np.flatnonzero(np.diff(rows)>1)+1):
            sl=slice(block[0],block[-1]+1)
            p.require(np.array_equal(r['pair_id'][sl],a['pair_id'][sl]),'pair ID order')
        info.update(n_cells=len(rows),states=states)
        for k,v in dict(rows=rows,d=d,s=s).items():np.save(dest/(k+'.npy'),v)
        print('aligned',split,len(rows),len(donors),time.perf_counter()-start)
        for m in axes:
            info[m]=p.take_panel(f['mod/'+m],m,rows,axes[m])
            print(m,info[m],time.perf_counter()-start)
    if split=='train':
        smoke=Path('data/smoke42')
        idx=np.searchsorted(rows,np.load(smoke/'rows.npy'))
        p.require(np.array_equal(rows[idx],np.load(smoke/'rows.npy')),'smoke row alignment')
        for m in axes:
            p.require((sparse.load_npz(dest/(m+'.npz'))[idx]!=sparse.load_npz(smoke/(m+'.npz'))).nnz==0,'smoke counts')
    files=['rows.npy','d.npy','s.npy','rna.npz','atac.npz','atac_depth.npy','rna_depth.npy']
    info['files']={k:p.sha(dest/k) for k in files}
    info['prepare_s']=time.perf_counter()-start
    tmp=dest/'meta.partial'
    tmp.write_text(json.dumps(info,ensure_ascii=False))
    tmp.replace(lock)
    print('complete',dest,info['prepare_s'])
if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('split',choices=['train','validation'])
    prepare(cli.parse_args().split)

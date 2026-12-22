from pathlib import Path
import hashlib
import json
import os
import time
import h5py
import numpy as np
import pandas as pd
from scipy import sparse


SOURCE = Path('../scFlowDiff/data/cima')
PAIRED = SOURCE/'cima_paired_max2000_per_donor_seed42.h5mu'
BASE = SOURCE/'downstream/immune_age/seed42'
OUT = Path('data/smoke42')
def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def require(ok, field):
    if not ok:
        raise ValueError('Invalid CIMA input: '+field)


def text_field(obs, name):
    col = obs[name]
    if isinstance(col,h5py.Dataset):
        return col.asstr()[:]
    codes = col['codes'][:]
    require((codes>=0).all(), 'missing '+name)
    labels = col['categories'].asstr()[:]
    if name=='cell_type':
        labels = np.array([k.replace(' ','_') for k in labels],dtype=object)
    return labels[codes]


def take_panel(mod, key, rows, axis):
    var = mod['var']
    names = pd.Index(var[var.attrs['_index']].asstr()[:])
    x = mod['X']
    width, panel = (14534,2283) if key=='rna' else (338036,8979)
    require(len(axis)==panel and len(names)==width and x.attrs['encoding-type']=='csr_matrix','vocabulary')
    require(tuple(x.attrs['shape'])==(781688,width),'matrix shape')
    cols = names.get_indexer(axis)
    require(np.min(cols)>=0 and np.unique(cols).size==panel,'axis map')
    depth = np.empty(len(rows), dtype='int64')
    ranges = np.r_[0,np.flatnonzero(np.diff(rows)!=1)+1,len(rows)]
    parts = []
    max_deviation = 0.
    for start,stop in zip(ranges[:-1],ranges[1:]):
        for i in range(start,stop,2048):
            end = min(i+2048,stop)
            ptr = x['indptr'][rows[i]:rows[end-1]+2].astype('int64')
            sl = slice(ptr[0],ptr[-1])
            ptr -= ptr[0]
            lens = np.diff(ptr)
            require((lens>0).all(), 'empty row')
            values = x['data'][sl]
            if key=='rna':
                # X=log1p(10000*UMI/D). The minimum positive count is one.
                # Check the integer grid and depth independently for every cell.
                values = np.expm1(values.astype('float64'))
                unit = np.minimum.reduceat(values,ptr[:-1])
                require((unit>0).all(),'positive RNA unit')
                values /= np.repeat(unit,lens)
                rounded = np.rint(values)
                max_deviation = max(max_deviation,float(np.max(abs(values-rounded))))
                # Float32 log1p can give ~.002 UMI absolute error on counts above 6000.
                require(max_deviation<.01 and np.isfinite(values).all(),'RNA count recovery')
                require(np.max(np.abs(values-rounded)/rounded)<2.e-6,'RNA relative count error')
                counts = rounded.astype('int32')
            else:
                require(values.dtype.kind in 'ui' and values.max()<2**31,'ATAC counts')
                counts = values.astype('int32')
            depth[i:end] = np.add.reduceat(counts,ptr[:-1],dtype=np.int64)
            if key=='rna':
                require(np.array_equal(depth[i:end],np.rint(10000/unit)), 'RNA depth recovery')
            block = sparse.csr_matrix((counts,x['indices'][sl],ptr),shape=(end-i,width))
            parts.append(block[:,cols])
    mat = sparse.vstack(parts,format='csr')
    mat.sum_duplicates()
    mat.sort_indices()
    require(mat.shape==(len(rows),panel) and mat.dtype==np.int32,'test panel')
    require(mat.data.min()>=0 and np.all(np.asarray(mat.sum(1)).ravel()<=depth),'count mass')
    tmp = OUT/(key+'.partial.npz')
    sparse.save_npz(tmp,mat,compressed=False)
    os.replace(tmp,OUT/(key+'.npz'))
    np.save(OUT/(key+'_depth.npy'),depth.astype('float32'),allow_pickle=False)
    return dict(shape=list(mat.shape),nnz=int(mat.nnz),depth_axis=width,
                depth_min=int(depth.min()),depth_max=int(depth.max()),
                max_count_deviation=max_deviation,
                axis_sha256=hashlib.sha256('\n'.join(axis).encode()).hexdigest())



def panel():
    contracts=[json.loads((BASE/sex/'feature_contract.json').read_text()) for sex in ('female','male')]
    axes={m:sorted(set().union(*(c[m+'_feature_names'] for c in contracts))) for m in ('rna','atac')}
    require(list(map(len,axes.values()))==[2283,8979],'panel')
    return axes

def main():
    rng=np.random.default_rng(42)
    OUT.mkdir(exist_ok=True)
    donors=[]
    for sex,n in [('female',160),('male',124)]:
        tab=pd.read_csv(BASE/'splits'/f'{sex}_split.csv',usecols=['sample_id','benchmark_split'])
        train=sorted(tab.sample_id[tab.benchmark_split=='train'])
        require(len(set(train))==n,'split')
        for i,d in enumerate(rng.choice(train,6,replace=False)):
            donors.append(dict(id=d,sex=sex,fit=i<4))
    axes=panel()
    report=dict(donors=donors,axes=axes,source=str(PAIRED.resolve()),split='train',seed=42)
    with h5py.File(PAIRED,'r') as f:
        r,a=[f['mod/'+m+'/obs'] for m in axes]
        sample=text_field(r,'sample_id')
        d=pd.Index([v['id'] for v in donors]).get_indexer(sample)
        rows=np.flatnonzero(d>=0)
        d=d[rows]
        state=text_field(r,'cell_type')[rows]
        states=sorted(set(state))
        s=pd.Index(states).get_indexer(state)
        require(len(states)==21 and len(set(d))==12,'smoke donors and states')
        require(np.array_equal(sample[rows],text_field(a,'sample_id')[rows]),'donors')
        require(np.array_equal(state,text_field(a,'cell_type')[rows]),'states')
        for block in np.split(rows,np.flatnonzero(np.diff(rows)>1)+1):
            sl=slice(block[0],block[-1]+1)
            require(np.array_equal(r['pair_id'][sl],a['pair_id'][sl]),'paired')
        report.update(states=states,n_cells=len(rows))
        for k,v in dict(rows=rows,d=d,s=s).items(): np.save(OUT/(k+'.npy'),v)
        for m in axes:
            report[m]=take_panel(f['mod/'+m],m,rows,axes[m])
            print(m,report[m],flush=True)
    report['files']={p.name:sha(p) for p in OUT.iterdir() if p.suffix in ('.npy','.npz')}
    (OUT/'meta.json').write_text(json.dumps(report,ensure_ascii=False))
if __name__=='__main__': main()


"""Streaming source reader for paired rows or one-modality CIMA h5ad files. No split is opened on import."""
import h5py
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from prepare_smoke import SOURCE,BASE,text_field,require

def read_source(mod,key,axis,rows,batch=128):
    var=mod['var']
    names=pd.Index(var[var.attrs['_index']].asstr()[:])
    idx=names.get_indexer(axis)
    require(idx.min()>=0 and len(set(idx))==len(axis),'source panel')
    x=mod['X']
    require(x.attrs['encoding-type']=='csr_matrix','source format')
    require(key in ('rna','atac') and len(rows)>0 and np.all(np.diff(rows)>0),'sorted source rows')
    require(rows[0]>=0 and rows[-1]<x.attrs['shape'][0],'bounds')
    for block in np.split(rows,np.where(np.diff(rows)!=1)[0]+1):
        for start in range(0,len(block),batch):
            ids=block[start:start+batch]
            ptr=x['indptr'][ids[0]:ids[-1]+2].astype('int64')
            sl=slice(ptr[0],ptr[-1])
            ptr-=ptr[0]
            require(np.diff(ptr).min()>0,'source depths')
            values=x['data'][sl]
            if key=='rna':
                values=np.expm1(values.astype('float64'))
                unit=np.minimum.reduceat(values,ptr[:-1])
                require(unit.min()>0,'positive UMI')
                values/=np.repeat(unit,np.diff(ptr))
                counts=values.round()
                err=abs(values-counts)
                require(err.max()<.02 and (err/counts).max()<3.e-6,'UMI grid')
            else:
                require(values.dtype.kind in 'iu' and values.min()>=0,'integer ATAC')
                counts=values
            require(counts.max()<2**31,'integer bounds')
            depth=np.add.reduceat(counts,ptr[:-1],dtype='int64')
            if key=='rna':require(np.array_equal(depth,np.rint(1e4/unit)),'RNA depth')
            mat=csr_matrix((counts.astype('int32'),x['indices'][sl],ptr),shape=(len(ids),len(names)))[:,idx]
            mat.sum_duplicates()
            mat.sort_indices()
            yield ids,mat,depth

def external_batches(key,meta,batch=128):
    """Called only in a later evaluation. No target file or labels needed."""
    n,ctype,sexcol={'rna':(27,'cell_type_L3','sex_standardized'),'atac':(7,'transfer_L3','sex')}[key]
    path=SOURCE.parent/(key+'_only')/f'cima_{key}_only_{n}_donors.h5ad'
    excluded=set().union(*(set(pd.read_csv(BASE/'splits'/f'{sex}_split.csv',usecols=['sample_id']).sample_id)
                           for sex in ('female','male')))
    with h5py.File(path,'r') as f:
        obs=f['obs']
        donor=text_field(obs,'sample_id')
        state=np.char.replace(text_field(obs,ctype).astype(str),' ','_')
        sex=np.char.lower(text_field(obs,sexcol).astype(str))
        s=pd.Index(meta['states']).get_indexer(state)
        rows=np.flatnonzero(s>=0)
        require(len(set(donor))==len(set(donor[rows]))==n and not set(donor)&excluded,'external donors')
        require(set(sex)=={'female','male'},'external sex')
        for ids,x,depth in read_source(f,key,meta['axes'][key],rows,batch):
            yield dict(rows=ids,donor=donor[ids],sex=sex[ids],state=s[ids],counts=x,source_depth=depth)


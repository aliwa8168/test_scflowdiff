"""Check grouped outputs and frozen Fusion input layout, never run the age regressor."""
from pathlib import Path
import json,csv,importlib.util,subprocess
import numpy as np
import pandas as pd
from scipy import sparse
from prepare_smoke import BASE,OUT,sha
ROOT=Path('../scFlowDiff')
CLOCKS=ROOT/'pretrained/downstream/immune_age/seed42/clocks'
spec=importlib.util.spec_from_file_location('prediction',ROOT/'src/scflowdiff/downstream/immune_age/clocks/prediction.py')
clock=importlib.util.module_from_spec(spec)
spec.loader.exec_module(clock)
NAMES=['MultiVI','JAMIE','multiDGD','scPair','scDAU','scDiffusion-X']
MODES=['rna','atac']

def measured(m,ids,group,counts):
    # Only source cells for the corresponding direction. No target depth in translation.
    x=sparse.load_npz(OUT/(m+'.npz'))[ids].astype('float64')
    depth=np.load(OUT/(m+'_depth.npy'))[ids].astype('float64')
    W=sparse.csr_matrix((np.ones(len(group)),(group,np.arange(len(group)))),shape=(len(counts),len(group)))
    if m=='rna':
        x.data=np.log1p(x.data*np.repeat(1e4/depth,np.diff(x.indptr)))
        return (W@x).toarray()/counts.clip(1)[:,None]
    return np.log1p(1.e6*(W@x).toarray()/(W@depth).clip(1)[:,None])

def fusion_layout(sex,source,panels,counts,meta,donors):
    folder=CLOCKS/sex/'Fusion'
    table=folder/'selected_features_500.csv'
    median=folder/'selected_feature_medians.parquet'
    columns=pd.read_csv(table,usecols=['feature']).feature.tolist()
    fixed=pd.read_csv(BASE/sex/'targets/target_rna_feature_order.csv',usecols=['feature','required_from_model'])
    frozen=set(fixed.feature[~fixed.required_from_model])
    assert frozen==({'γδT2__SH3RF2'} if sex=='male' else set())
    ids=[d for d in donors if meta['donors'][d]['sex']==sex]
    frames={m:{} for m in MODES}
    for c in columns:
        fields=c.split('__')
        m='atac' if 'ATAC' in fields[:2] else 'rna'
        state=fields[-1] if fields[0]=='Missing' else fields[-2]
        groups=np.asarray(ids)*21+meta['states'].index(state)
        missing=counts[groups]<20
        if fields[0]=='Missing':
            values=missing.astype(float)
        else:
            j=meta['axes'][m].index(fields[-1])
            values=panels[m][groups,j].copy()
            assert np.isfinite(values).all()
            values[missing]=np.nan
            if m!=source and c in frozen: values[:]=np.nan
        frames[m][c]=values
    combined=clock.make_fusion_frame(*(pd.DataFrame(frames[m],index=ids) for m in MODES))
    assert set(combined.columns)==set(columns)
    matrix=clock.prepare_clock_input(combined,table,median)
    assert list(matrix.columns)==columns and matrix.shape==(2,500) and np.isfinite(matrix.to_numpy()).all()
    return matrix.shape[0]

def verify():
    meta=json.loads((OUT/'meta.json').read_text())
    assert all(sha(OUT/k)==v for k,v in meta['files'].items())
    d,s=[np.load(OUT/(k+'.npy')) for k in ('d','s')]
    names=[v['id'] for v in meta['donors']]
    assert len(names)==len(set(names))==12
    for sex in ['female','male']:
        df=pd.read_csv(BASE/'splits'/f'{sex}_split.csv',usecols=['sample_id','benchmark_split'])
        assert set(v['id'] for v in meta['donors'] if v['sex']==sex)<=set(df.sample_id[df.benchmark_split=='train'])
    query=np.flatnonzero(~np.array([v['fit'] for v in meta['donors']])[d])
    donors=np.unique(d[query])
    g=d[query]*21+s[query]
    counts=np.bincount(g,minlength=252)
    groups=(donors[:,None]*21+np.arange(21)).ravel()
    src={m:measured(m,query,g,counts) for m in MODES}
    records=[]
    for name in NAMES:
        out=sorted((Path('output')/name/'smoke').iterdir())[-1]
        info=json.loads((out/'passed.json').read_text())
        changes=json.loads((out/'source_check.json').read_text())
        assert info['git']==subprocess.check_output(['git','-C','model/'+name,'rev-parse','HEAD'],text=True).strip()
        assert info['model']==name and info['inputs']==sha(OUT/'meta.json')
        assert info['checkpoint']==sha(out/'smoke.pt') and info['query']==len(query)==8000
        assert not info['formal'] and info['gpu']=='GPU-a03c9722-3bc7-c1ed-1d99-b492d649caf7'
        for m,source in [('atac','rna'),('rna','atac')]:
            assert changes[source]['max_change']>changes[source]['replay_max']
            file=out/(m+'_groups.npz')
            assert info['translation'][m]['sha256']==sha(file)
            with np.load(file) as block:
                assert np.array_equal(block['groups'],groups)
                assert np.array_equal(block['n'],counts[groups])
                y=block['mean']
            assert y.shape==(84,len(meta['axes'][m])) and np.isfinite(y).all() and y.min()>=0
            vals=np.zeros_like(src[m])
            vals[groups]=y
            # Smoke only. Native prediction scores verify schema, not biological comparability.
            assert sum(fusion_layout(sex,source,{source:src[source],m:vals},counts,meta,donors)
                       for sex in ('female','male'))==4
        records.append(dict(model=name,git=info['git'][:10],gpu=1,steps=len(info['trace']),
            cells_per_direction=info['query'],rna_to_atac='PASS',atac_to_rna='PASS',fusion_layout='PASS',
            source_check='PASS',peak_allocated_MiB=info['peak_MiB'],seconds=info['seconds'],
            atac_scale=info['translation']['atac']['scale'],rna_scale=info['translation']['rna']['scale'],run=str(out)))
        print(name,'verified')
    p=Path('output/summary/smoke.tsv')
    pd.DataFrame(records).to_csv(p,sep='\t',index=False)
    manifest={str(f):sha(f) for f in [p,OUT/'meta.json',*Path('model/benchmark').glob('*.py'),
        *Path('model/benchmark').glob('*.sh'),*Path('output/setup').glob('*.freeze.txt'),
        *(Path(r['run'])/k for r in records for k in ['passed.json','source_check.json','run.log','verify.log'])]}
    p.with_suffix('.sha256.json').write_text(json.dumps(manifest,indent=2))
if __name__=='__main__':verify()


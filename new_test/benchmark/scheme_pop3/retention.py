"""Expire only declared per-cell exports once all requested evaluations have been locked."""
from datetime import datetime
from pathlib import Path
import hashlib
import json
import os
import stat

def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))

def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()

def require(ok,reason):
    if not ok:
        raise ValueError(reason)

def verify(path,expected):
    require(path.is_file() and digest(path)==expected,f"Missing or changed artifact: {path}")

def safe_path(root,relative):
    rel=Path(relative)
    require(not rel.anchor and '..' not in rel.parts and rel.parts, 'Invalid relative path')
    current=root
    for part in rel.parts:
        current=current/part
        if os.path.lexists(current):
            info=current.lstat()
            require(not stat.S_ISLNK(info.st_mode) and
                    not (getattr(info,'st_file_attributes',0)&stat.FILE_ATTRIBUTE_REPARSE_POINT),
                    f"Link or junction refused: {current}")
    require(current.resolve().is_relative_to(root),'Path outside run')
    return current

def expire(root,files,proof):
    """Call only after validation of the run's result bundle. Never scan other runs."""
    root=Path(root).absolute()
    require(root.is_dir() and root.resolve()==root,'Invalid or redirected experiment root')
    require(files and proof,'Missing exports or evaluation evidence')
    receipt=safe_path(root,'rates_cleanup.json')
    fingerprint={'evidence':proof,'expected':files}
    if receipt.exists():
        old=read(receipt)
        require(all(old[k]==v for k,v in fingerprint.items()),'Changed run after cleanup')
        if old['state']=='complete':
            return old
    items=[]
    for name,h in files.items():
        p=safe_path(root,name)
        require(p.name=='rates.npy' and p.parent.name in ('rna','atac'),'Unexpected filename')
        if p.exists():
            info=p.stat()
            require(stat.S_ISREG(info.st_mode) and info.st_nlink==1,'Not a single regular file')
            verify(p,h)
            items.append((p,info))
    def persist(value):
        pending=receipt.with_suffix('.json.tmp')
        with pending.open('x',encoding='utf8') as f:
            json.dump(value,f,indent=2,allow_nan=False)
            f.flush()
            os.fsync(f.fileno())
        os.replace(pending,receipt)
    result=dict(**fingerprint,state='verified',bytes_removed=0,
                present=[p.relative_to(root).as_posix() for p,_ in items],
                time=datetime.now().astimezone().isoformat())
    if receipt.exists():
        result['present']=old['present']
        result['bytes_removed']=old['bytes_removed']
    persist(result)
    for p,info in items:
        now=safe_path(root,p.relative_to(root)).stat()
        require(os.path.samestat(info,now) and info.st_size==now.st_size and
                info.st_mtime_ns==now.st_mtime_ns and now.st_nlink==1,'Matrix changed during cleanup')
        p.unlink()
        result['bytes_removed']+=info.st_size
        persist(result)
    result['state']='complete'
    persist(result)
    return result

def development(out):
    out=Path(out).absolute()
    ev=out/'evaluation'
    audit=ev/'downstream/audit.json'
    lock=ev/'evaluation.lock.json'
    a=read(audit)
    verify(lock,a['lock'])
    evaluation=read(lock)
    require(evaluation['eligibility']['Main']['passed'] and evaluation['split']==[284,32],
            'Translation evaluation incomplete')
    require({'success.tsv','clock.tsv','comparison.tsv','predictions.parquet'}<=set(a['files']),
            'Missing downstream evaluation')
    for name,h in a['files'].items():
        verify(safe_path(audit.parent,name),h)
    locked=evaluation['files']
    def expected(name):
        return locked[(out/name).relative_to(out.parents[1]).as_posix()]
    for name in ['Main/locked.json','Main/best.pt','protocol.json','evaluation/comparison.tsv',
                 'evaluation/distribution.tsv','evaluation/molecules.tsv','evaluation/tables.md']:
        verify(out/name,expected(name))
    model=read(out/'Main/locked.json')
    require(model['passed'] and model['sha256']==expected('Main/best.pt') and
            model['protocol_sha256']==expected('protocol.json'),'Model identity changed')
    files={}
    for mode in ('rna','atac'):
        key=f'{mode}/rates.npy'
        require(model['files'][key]==expected('Main/'+key),'Different rate lock')
        files['Main/'+key]=model['files'][key]
        verify(out/'Main'/mode/'panel.npy',model['files'][mode+'/panel.npy'])
    return expire(out,files,dict(audit=digest(audit),evaluation=a['lock'],model=model['sha256']))

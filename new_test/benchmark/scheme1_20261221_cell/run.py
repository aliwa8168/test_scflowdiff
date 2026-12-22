"""Unified Scheme 1 evaluator. Only entered from the explicitly gated command."""
import os
import sys
import subprocess
import gc
import json
from pathlib import Path
import h5py
import numpy as np
import pandas as pd
import torch
from scipy.sparse import load_npz
from common import (ROOT, HERE, POP, SOURCE, TRAIN, ENVS, MODELS, MODES, CASES, SEEDS,
                    DIRECTION, check, obj, sha, other, bundle, lock, ident)
from scpopflow.utils import CACHE, WEIGHTS, PACK, PROJECT, verify_release
from scpopflow.inference import Translator
from scpopflow import prepare
from evaluation import evaluate
import metrics
import clocks
import retention

def write_tsv(frame,path):
    frame.to_csv(path,sep="\t",index=False,na_rep="NA")

def cache_dir(case,src):
    return CACHE/"test78" if case=="test78" else CACHE/"only"/src

def import_case(case,src,meta):
    folder = cache_dir(case,src)
    info = obj(folder/"meta.json")
    expect = 78 if case=="test78" else (27 if src=="rna" else 7)
    check(len(info["donors"])==expect and info["states"]==meta["states"],"Cohort")
    d,s = [np.load(folder/f).astype(np.int64) for f in ("d.npy","s.npy")]
    check(len(d)==len(s)==info["cells"],"Cohort rows")
    if case=="test78":
        check(len(d)==155233,"Unexpected Test78 cell count")
    _,n = metrics.groups(d,s,expect,len(info["states"]))
    check((n.sum(1)>0).all(),"No source for donor")
    return folder,info,n,d,s

def infer_case(out,name,case,src,rep,meta,translator,protocol):
    cache,info,n,d,s = import_case(case,src,meta)
    m = other(src)
    paired = case=="test78"
    rel = f"{case}/rep{rep}/{m}"
    folder = out/rel
    folder.mkdir(exist_ok=True,parents=True)
    receipt = folder/"prediction.json"
    files = ["panel.npy"] + (["rates.npy"] if paired else [])
    if name=="scDAU" and paired and m=="atac":
        files.append("idf.npy")
    if not receipt.exists():
        check(not (folder/"rates.npy").exists(),"Unregistered final prediction")
        if name==POP:
            check(translator.db.states.tolist()==meta["states"] and
                  all(getattr(translator.db,k).tolist()==meta["axes"][k] for k in MODES),
                  "scPopFlow checkpoint feature order")
            dest = None
            if paired:
                dest = np.lib.format.open_memmap(folder/"rates.part.npy",mode="w+",dtype="f",
                                               shape=(len(d),len(meta["axes"][m])))
            sex = np.array([int(x["sex"]=="male") for x in info["donors"]])
            panel,_ = translator.predict(src,load_npz(cache/(src+".npz")),np.load(cache/(src+"_depth.npy")),
                                       d,s,sex,features=meta["axes"][src],destination=dest)
            if paired:
                dest.flush()
                del dest
            np.save(folder/"panel.npy",panel)
        else:
            exe = ROOT/"envs"/("xage-"+ENVS[name])/"bin/python"
            clean = os.environ.copy()
            clean.pop("PYTHONPATH",None)
            subprocess.run([str(exe),"-Bu",str(HERE/"worker.py"),name,"--predict",src,str(cache),
                            str(folder),str(int(paired)),str(SEEDS[rep])],check=True,env=clean,cwd=ROOT)
        if paired:
            rates = np.load(folder/"rates.part.npy",mmap_mode="r")
            check(rates.shape==(len(d),len(meta["axes"][m])),"Output dimensions")
            for i in range(0,len(d),2048):
                x = rates[i:i+2048]
                check(np.isfinite(x).all() and (x>=0).all(),"Non-finite or negative rates")
            del rates,x
        panel = np.load(folder/"panel.npy",mmap_mode="r")
        check(panel.shape==(*n.shape,len(meta["axes"][m])) and np.isfinite(panel[n>0]).all(),
              "Panel coverage")
        # Register the exact file/hash before committing the final path. Crash-safe resume.
        hashes = {f:sha(folder/("rates.part.npy" if f=="rates.npy" else f)) for f in files}
        lock(receipt,dict(protocol=protocol,files=hashes))
    rec = obj(receipt)
    check(rec["protocol"]==protocol and set(rec["files"])==set(files),"Changed inference record")
    if paired and not (folder/"rates.npy").exists():
        check(sha(folder/"rates.part.npy")==rec["files"]["rates.npy"],"Partial rates")
        os.replace(folder/"rates.part.npy",folder/"rates.npy")
    for f,h in rec["files"].items():
        check(sha(folder/f)==h,"Changed prediction")
    return (info,n,folder/"panel.npy"),{rel+"/"+k:v for k,v in rec["files"].items()}

DIST = ["mmd2","fd","ilisi"]
PROFILES = ["bulk_pcc","ct_pcc","donor_spearman"]

def stats(frame,cols):
    check(np.isfinite(frame[cols].to_numpy()).all(),"Non-finite metrics")
    return {k:float(frame[k].mean()) for k in cols} | {
        k+"_sd":(float(frame[k].std()) if len(frame)>1 else np.nan) for k in cols}

def translation(out,name,reps,panels,ablate,refs):
    trans = out/"translation"
    trans.mkdir(exist_ok=True)
    cells,profiles,groups,summaries = [],[],[],[]
    for src in MODES:
        m = other(src)
        common = dict(model=name,direction=DIRECTION[src],target=m)
        for rep in range(reps):
            info,_,path = panels[rep,"test78",src]
            entry = dict(**common,replicate=rep,seed=SEEDS[rep])
            block,group,prof = metrics.score(name,m,path.parent,cache_dir("test78",src),
                                             info,refs[m],ablate)
            cells.extend([{**entry,**row} for row in block])
            profiles.append(dict(**entry,**prof))
            groups.append(dict(**entry,**group))
        a = pd.DataFrame([r for r in cells if r["target"]==m and r["variant"]=="native"])
        b = pd.DataFrame([r for r in profiles if r["target"]==m])
        check(len(a)==(3 if name==POP else reps) and len(b)==reps,"Missing repeat")
        summaries.append(dict(**common,cell_repeats=len(a),profile_repeats=len(b),
                              **stats(a,DIST),**stats(b,PROFILES)))
    for rows,cols,stem in ((cells,DIST,"distribution"),(profiles,PROFILES,"profiles"),
                           (groups,DIST,"group_distribution"),(summaries,DIST+PROFILES,"summary")):
        frame = pd.DataFrame(rows)
        check(np.isfinite(frame[cols].to_numpy()).all(),"Invalid "+stem)
        write_tsv(frame,trans/(stem+".tsv"))
    return {str(p.relative_to(out)):sha(p) for p in sorted(trans.glob("*.tsv"))}

def validate(out,reps,files):
    for key,h in files.items():
        check(sha(retention.safe_path(out,key))==h,"Verification failed: "+key)
    def table(rel):
        return pd.read_csv(out/rel,sep="\t",dtype={"donor":str})
    tr = table("translation/summary.tsv")
    check(set(tr.target)==set(MODES) and len(tr)==2 and np.isfinite(tr[DIST+PROFILES]).all().all(),
          "Incomplete translation")
    individual = table("immune_age/individual.tsv")
    check(len(individual)==190*reps and not individual.duplicated(clocks.KEYS+["replicate"]).any(),
          "Invalid per-donor outputs")
    paired = individual[individual.cohort=="test78"]
    rna,atac = [paired[paired.source==s].set_index(["donor","sex","replicate"]).sort_index()
                for s in MODES]
    check(rna.index.equals(atac.index) and
          np.allclose(rna.real_target,atac.real_source,atol=1e-8,rtol=0) and
          np.allclose(atac.real_target,rna.real_source,atol=1e-8,rtol=0) and
          np.allclose(rna.real_fusion,atac.real_fusion,atol=1e-8,rtol=0),
          "Opposite directions disagree on the measured clock controls")
    a = table("immune_age/summary.tsv")
    check(len(a[a.sex=="all"])==4,"Missing age arms")
    for case,src in CASES:
        n = 78 if case=="test78" else (27 if src=="rna" else 7)
        sub = individual[(individual.cohort==case)&(individual.source==src)]
        k = a[(a.cohort==case)&(a.source==src)&(a.sex=="all")]
        check(len(k)==1 and len(sub)==n*reps and sub.donor.nunique()==n,"Cohort count")
        if case=="test78":
            row = k.iloc[0]
            check(np.isclose(row.mae_pred_target-row.mae_real_target,row.delta_target_vs_real_target),
                  "Wrong generated-only vs real-only MAE difference")
        for method in clocks.BASE+clocks.PAIRED:
            reported = k.iloc[0]["mae_"+method]
            if case=="only" and method in clocks.PAIRED:
                check(pd.isna(reported) and sub[method].isna().all(),"Spurious observed target")
            else:
                check(np.isfinite(sub[method]).all() and
                      np.isclose((sub[method]-sub.age).abs().mean(),reported),"Clock MAE mismatch")

def run_model(name,run_id,meta,refs,pins,ablate):
    reps = 3 if name=="scDiffusion-X" else 1
    out = ROOT/"output"/name/"scheme1"/run_id
    out.mkdir(parents=True,exist_ok=True)
    check(out.resolve()==out,"Redirected output")
    if name==POP:
        verify_release()
        ck = sha(WEIGHTS/"manifest.json")
    else:
        ck = sha(bundle(name))
    ablate = ablate and name==POP
    lock(out/"protocol.json",dict(**pins,model=name,weights=ck,reps=reps,ablation=ablate,
         inference_seeds=list(SEEDS[:reps]),source_only=True))
    protocol = sha(out/"protocol.json")
    final = out/"verified.json"
    if not final.exists():
        translator = Translator() if name==POP else None
        panels,inventory = {},{}
        for rep in range(reps):
            for case,src in CASES:
                print(name,case,src,rep,flush=True)
                triple,rec = infer_case(out,name,case,src,rep,meta,translator,protocol)
                panels[rep,case,src] = triple
                inventory.update(rec)
        del translator
        gc.collect()
        torch.cuda.empty_cache()
        lock(out/"predictions.json",dict(protocol=protocol,files=inventory))
        matrices = {k:h for k,h in inventory.items() if k.endswith("/rates.npy")}
        check(len(matrices)==2*reps,"Registered matrix count")
        frozen = out/"translation.lock.json"
        if not frozen.exists():
            tables = translation(out,name,reps,panels,ablate,refs)
            lock(frozen,dict(predictions=sha(out/"predictions.json"),files=tables))
        record = obj(frozen)
        check(record["predictions"]==sha(out/"predictions.json"),"Prediction lock")
        for k,h in record["files"].items():
            check(sha(out/k)==h,"Translation table changed")
        clocks.score(out/"immune_age",meta,panels,reps,sha(frozen))
        files = {k:h for k,h in inventory.items() if k not in matrices}
        files.update(record["files"])
        for k in ["protocol.json","predictions.json","translation.lock.json",
                  "immune_age/predictions.lock.json","immune_age/predictions.tsv",
                  "immune_age/individual.tsv","immune_age/replicates.tsv","immune_age/summary.tsv"]:
            files[k] = sha(out/k)
        validate(out,reps,files)
        lock(final,dict(files=files,matrices=matrices))
    rec = obj(final)
    validate(out,reps,rec["files"])
    check(rec["files"]["protocol.json"]==protocol,"Different run")
    recorded = {k:h for k,h in obj(out/"predictions.json")["files"].items() if k.endswith("/rates.npy")}
    check(rec["matrices"]==recorded and len(recorded)==2*reps,"Invalid cleanup list")
    proof = dict(verified=sha(final),clocks=sha(out/"immune_age/summary.tsv"))
    receipt = retention.expire(out,recorded,proof)
    check(receipt["state"]=="complete" and all(not (out/k).exists() for k in recorded),"Cleanup")
    print("Verified",name,"cleanup receipt bytes",receipt["bytes_removed"],flush=True)
    return out

def main(train_id,run_id,names,ablate):
    check(PROJECT==ROOT/"output"/POP/"formal"/train_id,"Incorrect scPopFlow snapshot")
    if POP in names:
        verify_release()
    torch.set_num_threads(3)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    prepare.main()
    evaluate.inputs()
    with h5py.File(PACK) as f:
        meta = json.loads(f.attrs["manifest"])
    tr = obj(TRAIN/"meta.json")
    check(meta["axes"]==tr["axes"] and meta["states"]==tr["states"],"Feature/state mismatch")
    check({x["id"] for x in meta["donors"] if x["split"]=="train"}==
          {x["id"] for x in tr["donors"]},"Different training subjects")
    refdir = CACHE/"scheme1"/run_id
    refs = {m:metrics.fit(m,refdir) for m in MODES}
    pins = dict(train_id=train_id,scpopflow=sha(PROJECT/"SERVER.sha256"),suite=sha(HERE/"SHA256SUMS"),
                development=sha(CACHE/"development.json"),train=sha(TRAIN/"meta.json"),
                reference={m:sha(refdir/(m+".npz")) for m in MODES},
                inputs={case+src:sha(cache_dir(case,src)/"meta.json") for case,src in CASES})
    outputs = {m:run_model(m,run_id,meta,refs,pins,ablate) for m in names}
    if len(names)==len(MODELS):
        base = ROOT/"output/summary/scheme1"/run_id
        base.mkdir(parents=True,exist_ok=True)
        for title in ["translation","immune_age"]:
            frames = []
            for name,out in outputs.items():
                a = pd.read_csv(out/title/"summary.tsv",sep="\t")
                frames.append(a.assign(model=name))
            write_tsv(pd.concat(frames,ignore_index=True),base/(title+".tsv"))
        lock(base/"sources.json",{m:sha(o/"verified.json") for m,o in outputs.items()})

if __name__=="__main__":
    import argparse
    cli = argparse.ArgumentParser()
    cli.add_argument("--start-evaluation",action="store_true",required=True)
    cli.add_argument("train_id",type=ident)
    cli.add_argument("run_id",type=ident)
    cli.add_argument("model",choices=MODELS+["all"])
    cli.add_argument("--ablations",action="store_true")
    args = cli.parse_args()
    main(args.train_id,args.run_id,MODELS if args.model=="all" else [args.model],args.ablations)

"""Unified Scheme 1 evaluator. Only entered from the explicitly gated command."""
import os
import subprocess
import gc
import json
import h5py
import numpy as np
import pandas as pd
import torch
from common import (ARMS, METRICS, ROOT, HERE, POP, TRAIN, ENVS, MODELS, MODES, CASES, SEEDS,
                    DIRECTION, check, obj, sha, other, bundle, lock, ident)
from scpopflow.utils import CACHE, WEIGHTS, PACK, PROJECT, verify_release
from scpopflow.inference import Translator
from scpopflow import prepare
from evaluation.cohorts import inputs
from aggregate import Cohort
import metrics
import clocks
import retention

def write_tsv(frame,path):
    frame.to_csv(path,sep="\t",index=False,na_rep="NA")

def cache_dir(case,src):
    return CACHE/"test78" if case=="test78" else CACHE/"only"/src

def infer_case(out,name,case,src,rep,meta,translator,protocol):
    cache = cache_dir(case,src)
    data = Cohort(cache,src,meta)
    info,n = data.info,data.n
    check(len(info["donors"])==ARMS[case,src],"Cohort size")
    if case=="test78":
        check(info["cells"]==155233,"Test78 cell count")
    m = other(src)
    paired = case=="test78"
    rel = f"{case}/rep{rep}/{m}"
    folder = out/rel
    folder.mkdir(exist_ok=True,parents=True)
    receipt = folder/"prediction.json"
    files = ["panel.npy"] + (["relative.npy"] if paired else [])
    if not receipt.exists():
        if name==POP:
            check(translator.db.states.tolist()==meta["states"] and
                  all(getattr(translator.db,k).tolist()==meta["axes"][k] for k in MODES),
                  "scPopFlow checkpoint feature order")
            dest = data.destination(paired,translator.db.ref,"cuda")
            x,depth = data.source()
            translator.predict(src,x,depth,data.d,data.s,data.sex,features=data.features,
                               destination=dest,return_panel=False)
            dest.save(folder)
        else:
            exe = ROOT/"envs"/("xage-"+ENVS[name])/"bin/python"
            clean = os.environ.copy()
            clean["PYTHONPATH"] = str(PROJECT/"src")
            clean["LD_LIBRARY_PATH"]=str(exe.parent.parent/"lib")+":"+clean.get("LD_LIBRARY_PATH","")
            clean["WANDB_MODE"]="disabled"
            clean["WANDB_DISABLED"]="true"
            subprocess.run([str(exe),"-Bu",str(HERE/"worker.py"),name,"--predict",src,str(cache),
                            str(folder),str(int(paired)),str(SEEDS[rep])],check=True,env=clean,cwd=ROOT)
        for f in files:
            panel = np.load(folder/f,mmap_mode="r")
            check(panel.shape==(*n.shape,len(meta["axes"][m])) and np.isfinite(panel[n>0]).all(),
                  "Panel coverage")
        lock(receipt,dict(protocol=protocol,files={f:sha(folder/f) for f in files}))
    rec = obj(receipt)
    check(rec["protocol"]==protocol and set(rec["files"])==set(files),"Changed inference record")
    for f,h in rec["files"].items():
        check(sha(folder/f)==h,"Changed prediction")
    return (info,n,folder/"panel.npy"),{rel+"/"+k:v for k,v in rec["files"].items()}

def stats(frame,cols):
    check(np.isfinite(frame[cols].to_numpy()).all(),"Non-finite metrics")
    return {k:float(frame[k].mean()) for k in cols} | {
        k+"_sd":(float(frame[k].std()) if len(frame)>1 else np.nan) for k in cols}

def translation(out,name,reps,panels,refs):
    trans = out/"translation"
    trans.mkdir(exist_ok=True)
    rows,summaries,files = [],[],[]
    cols = list(METRICS)
    for src in MODES:
        m = other(src)
        common = dict(model=name,direction=DIRECTION[src],target=m)
        for rep in range(reps):
            info,n,path = panels[rep,"test78",src]
            pcs = trans/f"{m}_rep{rep}_pca.npz"
            values = metrics.score(m,path.parent,cache_dir("test78",src),info,refs[m],pcs)
            check(values["groups"]==int((n>=20).sum()),"Group count")
            if info["cells"]==155233:
                check(values["groups"]==1142 and values["states"]==17,"Unexpected CIMA coverage")
            rows.append(dict(**common,replicate=rep,seed=SEEDS[rep],**values))
            files.append(pcs)
        frame = pd.DataFrame(rows[-reps:])
        summaries.append(dict(**common,replicates=reps,groups=values["groups"],
                              donor_states=values["states"],**stats(frame,cols)))
    for data,stem in ((rows,"replicates"),(summaries,"summary")):
        frame = pd.DataFrame(data)
        check(np.isfinite(frame[cols].to_numpy()).all(),"Invalid "+stem)
        p = trans/(stem+".tsv")
        write_tsv(frame,p)
        files.append(p)
    return {str(p.relative_to(out)):sha(p) for p in files}

def validate(out,reps,files):
    for key,h in files.items():
        check(sha(retention.safe_path(out,key))==h,"Verification failed: "+key)
    def table(rel):
        return pd.read_csv(out/rel,sep="\t",dtype={"donor":str})
    tr = table("translation/summary.tsv")
    check(set(tr.target)==set(MODES) and len(tr)==2 and np.isfinite(tr[list(METRICS)]).all().all(),
          "Incomplete translation")
    individual = table("immune_age/individual.tsv")
    check(len(individual)==sum(ARMS.values())*reps and not individual.duplicated(clocks.KEYS+["replicate"]).any(),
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
        n = ARMS[case,src]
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

def run_model(name,run_id,meta,refs,pins,diffx_repeats=1,clock_set=None):
    reps = diffx_repeats if name=="scDiffusion-X" else 1
    out = ROOT/"output"/name/"scheme1"/run_id
    out.mkdir(parents=True,exist_ok=True)
    check(out.resolve()==out,"Redirected output")
    if name==POP:
        verify_release()
        ck = sha(WEIGHTS/"manifest.json")
    else:
        ck = sha(bundle(name))
    lock(out/"protocol.json",dict(**pins,model=name,weights=ck,reps=reps,metric_scope="unsampled_donor_state",
         inference_seeds=list(SEEDS[:reps]),source_only=True))
    protocol = sha(out/"protocol.json")
    final = out/"verified.json"
    if not final.exists():
        translator = Translator() if name==POP else None
        if translator is not None:
            with h5py.File(PACK) as f:
                check(np.array_equal(translator.db.ref.astype("f"),f["rna_reference_depth"][:].astype("f")),
                      "Training reference depths differ between clock readouts")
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
        check(not matrices,"Aggregate-only run cannot register per-cell files")
        frozen = out/"translation.lock.json"
        if not frozen.exists():
            tables = translation(out,name,reps,panels,refs)
            lock(frozen,dict(predictions=sha(out/"predictions.json"),files=tables))
        record = obj(frozen)
        check(record["predictions"]==sha(out/"predictions.json"),"Prediction lock")
        for k,h in record["files"].items():
            check(sha(out/k)==h,"Translation table changed")
        clocks.score(out/"immune_age",meta,panels,reps,sha(frozen),clock_set)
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
    check(rec["matrices"]==recorded,"Invalid cleanup list")
    # This version never creates cell matrices. Keep the exact-path guard for legacy exporters.
    if recorded:
        proof = dict(verified=sha(final),clocks=sha(out/"immune_age/summary.tsv"))
        receipt = retention.expire(out,recorded,proof)
        check(receipt["state"]=="complete" and all(not (out/k).exists() for k in recorded),"Cleanup")
    print("Verified",name,"translation and XAge",flush=True)
    return out

def summarize(outputs,run_id):
    base = ROOT/"output/summary/scheme1"/run_id
    base.mkdir(parents=True,exist_ok=True)
    ready = base/"sources.json"
    if ready.exists():
        previous = obj(ready)
        check(all(previous.get(m)==sha(out/"verified.json") for m,out in outputs.items()),
              "Existing summary uses different verified results")
        if len(outputs) != len(MODELS):
            return  # Do not truncate a completed comparison while resuming one model.
    for title in ["translation","immune_age"]:
        frames = []
        for name,out in outputs.items():
            a = pd.read_csv(out/title/"summary.tsv",sep="\t",float_precision="round_trip")
            check("model" not in a or a.model.eq(name).all(), "Model label mismatch")
            frames.append(a.assign(model=name))
        dest = base/(title+".tsv")
        temp = dest.with_suffix(".pending")
        write_tsv(pd.concat(frames,ignore_index=True),temp)
        os.replace(temp,dest)
    if len(outputs)==len(MODELS):
        lock(base/"sources.json",{m:sha(o/"verified.json") for m,o in outputs.items()})

def main(train_id,run_id,names,diffx_repeats):
    check(PROJECT==ROOT/"output"/POP/"formal"/train_id,"Incorrect scPopFlow snapshot")
    if POP in names:
        verify_release()
    for key in names:
        if key!=POP:
            bundle(key)
    torch.set_num_threads(3)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    prepare.main()
    inputs()
    with h5py.File(PACK) as f:
        meta = json.loads(f.attrs["manifest"])
    tr = obj(TRAIN/"meta.json")
    check(meta["axes"]==tr["axes"] and meta["states"]==tr["states"],"Feature/state mismatch")
    check({x["id"] for x in meta["donors"] if x["split"]=="train"}==
          {x["id"] for x in tr["donors"]},"Different training subjects")
    refdir = CACHE/"scheme1"/run_id
    # A separate evaluation ID must use the same frozen coordinates when available.
    original = CACHE/"scheme1"/train_id
    if run_id != train_id and not refdir.exists() and all((original/(m+".json")).is_file() for m in MODES):
        refdir = original
    refs = {m:metrics.fit(m,refdir) for m in MODES}
    pins = dict(train_id=train_id,scpopflow=sha(PROJECT/"SERVER.sha256"),suite=sha(HERE/"SHA256SUMS"),
                development=sha(CACHE/"development.json"),train=sha(TRAIN/"meta.json"),
                reference={m:sha(refdir/(m+".npz")) for m in MODES},
                inputs={case+src:sha(cache_dir(case,src)/"meta.json") for case,src in CASES})
    clock_set = clocks.load_clocks(meta)
    outputs = {}
    for m in names:
        outputs[m] = run_model(m,run_id,meta,refs,pins,diffx_repeats,clock_set)
        if len(names)>1:
            summarize(outputs,run_id)

if __name__=="__main__":
    import argparse
    cli = argparse.ArgumentParser()
    cli.add_argument("--start-evaluation",action="store_true",required=True)
    cli.add_argument("train_id",type=ident)
    cli.add_argument("run_id",type=ident)
    cli.add_argument("model",choices=MODELS+["all","baselines"])
    cli.add_argument("--diffx-repeats",type=int,choices=[1,3],default=1)
    args = cli.parse_args()
    names = {"all":MODELS, "baselines":MODELS[1:]}.get(args.model,[args.model])
    main(args.train_id,args.run_id,names,args.diffx_repeats)

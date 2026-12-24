"""Locked server XAge. Make all predictions before opening age labels."""
from functools import lru_cache
import joblib
import numpy as np
import pandas as pd
import h5py
from common import ARMS, MODES, CASES, DIRECTION, other, check, sha, lock, obj
from evaluation import immune_age as orig
from scpopflow.prepare import text_field, normalize_sex
from scpopflow.utils import RAW, CLOCK_DATA, RESOURCES, only_file

RELEASE = RAW.parent/"pretrained/downstream/immune_age/seed42"
SPEC = RESOURCES/"xage/source.json"
KEYS = ["cohort","source","sex","donor"]
BASE = ["real_source","pred_target","fusion","median_fusion"]
PAIRED = ["real_target","real_fusion"]

class Frozen(orig.Clock):
    """Use the same affine readout as the local NPZ version, from verified server files."""
    def __init__(self,sex,kind,spec):
        path = RELEASE/"clocks"/sex/kind
        def file(name):
            x = path/name
            return orig.verify_blob(x,spec["original_blobs"][x.relative_to(RELEASE).as_posix()])
        model = joblib.load(file("model.joblib"))
        scale = model.named_steps["scale"]
        reg = model.named_steps["model"]
        self.cols = pd.read_csv(file("selected_features_500.csv"),usecols=["feature"]).feature.tolist()
        med = pd.read_parquet(file("selected_feature_medians.parquet")).development_median
        check(len(self.cols)==len(set(self.cols))==500 and med.index.is_unique
              and set(self.cols)==set(med.index),"Clock feature identity")
        if hasattr(scale,"feature_names_in_"):
            check(list(scale.feature_names_in_)==self.cols,"Clock column order")
        self.median = med.loc[self.cols]
        self.z = dict(mean=scale.mean_, scale=scale.scale_, coef=reg.coef_, intercept=reg.intercept_)
        check(all(self.z[k].shape==(500,) for k in ("mean","scale","coef"))
              and (self.z["scale"]>0).all(),"Clock parameters")

def load_clocks(meta):
    spec = obj(SPEC)
    check(spec["commit"]==orig.COMMIT,"XAge revision")
    for k,h in spec["data"].items():
        if not k.startswith("splits/"):
            orig.verify_blob(CLOCK_DATA/k,h)
    clocks = {(g,k):Frozen(g,k,spec) for g in ("female","male") for k in ("RNA","ATAC","Fusion")}
    for (g,k),clock in clocks.items():
        for col in clock.cols:
            mod = "atac" if col.startswith(("ATAC__","Missing__ATAC__")) else "rna"
            check(k=="Fusion" or k.lower()==mod,"Mixed single modality")
            tag = col.split("__")
            missing = col.startswith("Missing__")
            check(tag[-1 if missing else -2] in meta["states"],"State missing "+col)
            if not missing:
                check(tag[-1] in meta["axes"][mod],"Panel missing "+col)
    return spec,clocks

def is_target(c,m):
    return c.startswith(("ATAC__","Missing__ATAC__")) == (m=="atac")

def readouts(clocks,g,src,observed,generated,real=None):
    """The target-only clock receives ONLY generated target columns, never the real source."""
    m = other(src)
    uni = clocks[g,m.upper()]
    fusion = clocks[g,"Fusion"]
    target = [c for c in fusion.cols if is_target(c,m)]
    source = [c for c in fusion.cols if not is_target(c,m)]
    known = observed[source]
    check(generated.index.equals(known.index),"Unpaired predictions")
    mid = pd.DataFrame(np.broadcast_to(fusion.median[target].values,(len(known),len(target))),
                       columns=target,index=known.index)
    def combine(y):
        return fusion.predict(pd.concat([known,y[target]],axis=1))
    preds = dict(real_source=clocks[g,src.upper()].predict(observed),
                 pred_target=uni.predict(generated[uni.cols]),
                 fusion=combine(generated),median_fusion=combine(mid))
    if real is not None:
        check(real.index.equals(known.index),"Unpaired target")
        preds.update(real_target=uni.predict(real[uni.cols]),real_fusion=combine(real))
    return preds

@lru_cache(maxsize=4)
def target_spec(g,m):
    dev = pd.read_parquet(CLOCK_DATA/g/"candidates"/f"{m}_candidates_development.parquet")
    order = pd.read_csv(CLOCK_DATA/g/"targets"/f"target_{m}_feature_order.csv",
                        usecols=lambda k:k in ("feature","required_from_model"))
    fixed = set(order.loc[~order.required_from_model,"feature"]) if "required_from_model" in order else set()
    return dev,fixed


def predict_case(spec,clocks,meta,case,src,info,n,panel):
    test = case=="test78"
    m = other(src)
    frames = []
    for g in ("female","male"):
        rows = np.array([i for i,r in enumerate(info["donors"]) if r["sex"]==g],dtype=int)
        if len(rows)==0:
            continue
        names = [info["donors"][i]["id"] for i in rows]
        args = dict(sex=g,test=test,git=spec)
        observed = orig.real_features(src,names,**args)
        real = orig.real_features(m,names,**args) if test else None
        dev,fixed = target_spec(g,m)
        # Fusion and the target-only clock often use very different lists of features.
        cols = list(dict.fromkeys(clocks[g,m.upper()].cols+
                    [c for c in clocks[g,"Fusion"].cols if is_target(c,m)]))
        gen = orig.translate_block(meta,n,g,m,cols,rows,names,dev,fixed,panel)
        preds = readouts(clocks,g,src,observed,gen,real)
        check(np.isfinite(np.stack(list(preds.values()))).all(),"Invalid clock reading")
        frames.append(pd.DataFrame(dict(cohort=case,source=src,target=m,sex=g,donor=names,**preds)))
    return pd.concat(frames,ignore_index=True)

def labels(spec):
    records = []
    for g in ("female","male"):
        key = f"splits/{g}_split.csv"
        frame = pd.read_csv(orig.verify_blob(CLOCK_DATA/key,spec["data"][key]),
                            usecols=["sample_id","age_numeric","benchmark_split"],dtype={"sample_id":str})
        for r in frame[frame.benchmark_split=="sealed_test"].itertuples():
            for src in MODES:
                records.append(("test78",src,g,r.sample_id,float(r.age_numeric)))
    for src in MODES:
        with h5py.File(only_file(src)) as f:
            o = f["obs"]
            ids = text_field(o,"sample_id")
            sexes = normalize_sex(text_field(o,"sex_standardized" if src=="rna" else "sex"))
            ages = o["age_numeric" if src=="rna" else "age"][:]
            for donor in np.unique(ids):
                (age,) = np.unique(ages[ids==donor])
                (g,) = np.unique(sexes[ids==donor])
                records.append(("only",src,str(g),str(donor),float(age)))
    return pd.DataFrame(records,columns=KEYS+["age"])

def compare(x):
    # Negative deltas favor the prediction. Disagreement is not error against chronological age.
    for method in BASE+PAIRED:
        x["ae_"+method] = (x[method]-x.age).abs()
    x["target_minus_real_target"] = x.ae_pred_target-x.ae_real_target
    x["target_minus_real_source"] = x.ae_pred_target-x.ae_real_source
    x["fusion_minus_real_source"] = x.ae_fusion-x.ae_real_source
    x["target_clock_disagreement"] = (x.pred_target-x.real_target).abs()
    out = []
    for (case,src,rep),part in x.groupby(["cohort","source","replicate"]):
        test = case=="test78"
        check(not part[PAIRED].notna().any().any() if not test else part[PAIRED].notna().all().all(),
              "Real target available only on Test78")
        for sex in ("all","female","male"):
            y = part if sex=="all" else part[part.sex==sex]
            if not len(y):
                continue
            cols = BASE + (PAIRED if test else [])
            check(np.isfinite(y[cols+["age"]]).all().all(),"Missing age or clock result")
            out.append(dict(cohort=case,source=src,direction=DIRECTION[src],sex=sex,n=len(y),
                        replicate=rep,**{"mae_"+k:float(y["ae_"+k].mean()) for k in BASE+PAIRED},
                        delta_target_vs_real_target=y.target_minus_real_target.mean(),
                        delta_target_vs_source=y.target_minus_real_source.mean(),
                        delta_fusion_vs_source=y.fusion_minus_real_source.mean(),
                        target_clock_disagreement=y.target_clock_disagreement.mean()))
    return pd.DataFrame(out)

def score(out,meta,panels,reps,translation_hash,frozen=None):
    out.mkdir(exist_ok=True)
    spec,clocks = frozen if frozen is not None else load_clocks(meta)
    path = out/"predictions.tsv"
    stamp = out/"predictions.lock.json"
    if not stamp.exists():
        parts = []
        for rep in range(reps):
            for case,src in CASES:
                info,n,filename = panels[rep,case,src]
                panel = np.load(filename,mmap_mode="r")
                frame = predict_case(spec,clocks,meta,case,src,info,n,panel)
                parts.append(frame.assign(replicate=rep))
        pd.concat(parts,ignore_index=True).to_csv(path,sep="\t",index=False,na_rep="NA")
    lock(stamp,dict(predictions=sha(path),translation=translation_hash,release=sha(SPEC),script=sha(__file__)))
    x = pd.read_csv(path,sep="\t",dtype={"donor":str})
    y = labels(spec)
    check(len(y)==sum(ARMS.values()) and len(x)==len(y)*reps and not y.duplicated(KEYS).any() and
          not x.duplicated(KEYS+["replicate"]).any(),"Donor keys")
    check(set(x.replicate)==set(range(reps)) and
          x.groupby(KEYS,dropna=False).size().eq(reps).all(),"Incomplete donor replicates")
    x = x.merge(y,on=KEYS,how="left",validate="many_to_one")
    check(x.age.notna().all(),"Unmatched age labels")
    result = compare(x)
    check(len(result[result.sex=="all"])==4*reps,"Missing clock cohort")
    x.to_csv(out/"individual.tsv",sep="\t",index=False,na_rep="NA")
    result.to_csv(out/"replicates.tsv",sep="\t",index=False,na_rep="NA")
    keys = ["cohort","source","direction","sex","n"]
    g = result.drop(columns="replicate").groupby(keys,sort=False)
    summary = g.mean().join(g.std().add_suffix("_sd")).reset_index()
    summary["replicates"] = reps
    summary.to_csv(out/"summary.tsv",sep="\t",index=False,na_rep="NA")

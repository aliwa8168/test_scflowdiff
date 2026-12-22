"""Cross-check the committed four-model exports before writing the comparison."""
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import fmean

MODELS = ("scPopFlow", "MultiVI", "multiDGD", "scPair")
DIRECTIONS = {"rna":"RNA_to_ATAC", "atac":"ATAC_to_RNA"}
ARMS = {("test78","rna"):78, ("test78","atac"):78, ("only","rna"):27, ("only","atac"):7}
METRICS = ("mmd2","fd","bulk_pcc","ct_pcc","donor_spearman")
CLOCKS = ("real_source","pred_target","fusion","real_target","real_fusion")

def check(ok,msg):
    if not ok:
        raise RuntimeError(msg)

def sha(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda:f.read(4<<20),b""):
            h.update(chunk)
    return h.hexdigest()

def obj(p):
    return json.loads(p.read_text())

def rows(p):
    with p.open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f,delimiter="\t"))

def index(data,keys,expected):
    out = {tuple(row[k] for k in keys):row for row in data}
    check(len(data)==len(out) and set(out)==set(expected),f"Incomplete or duplicate {keys}")
    return out

def close(a,b):
    return math.isclose(float(a),float(b),abs_tol=1e-7,rel_tol=1e-8)

def missing(x):
    return x in ("","NA","NaN","nan")

def build(root,run):
    training=run.removesuffix("_tail1")
    dest = root/"output/summary/scheme1"/run
    sources = obj(dest/"sources.json")
    check(set(sources)==set(MODELS),"Missing verified models")
    tr = index(rows(dest/"translation.tsv"),("model","direction"),
               [(m,d) for m in MODELS for d in DIRECTIONS.values()])
    ag = index([r for r in rows(dest/"immune_age.tsv") if r["sex"]=="all"],
               ("model","cohort","source"),[(m,*k) for m in MODELS for k in ARMS])
    truth = {}
    for model in MODELS:
        out = root/"output"/model/"scheme1"/(training if model=="scPopFlow" else run)
        check(sha(out/"verified.json")==sources[model],"Model verification digest differs")
        receipt = obj(out/"verified.json")
        check(receipt["matrices"]=={},"Unexpected cell output")
        for item in ("protocol.json","translation/summary.tsv","immune_age/summary.tsv","immune_age/individual.tsv"):
            check(sha(out/item)==receipt["files"][item],"Changed file "+item)
        prot = obj(out/"protocol.json")
        check(prot["model"]==model and prot["train_id"]==training and prot["inference_seeds"]==[42],
              "Unexpected training ID or seed")
        individuals = rows(out/"immune_age/individual.tsv")
        check(len(individuals)==190,"Expected 190 evaluations per model")
        for (case,src),n in ARMS.items():
            r = ag[model,case,src]
            check(int(r["n"])==n and int(r["replicates"])==1 and r["direction"]==DIRECTIONS[src],
                  "Wrong age cohort or replicate count")
            people = [v for v in individuals if (v["cohort"],v["source"])==(case,src)]
            check(len(people)==n and len({v["donor"] for v in people})==n,"Donor count mismatch")
            measured = ("age","real_source")+(("real_target","real_fusion") if case=="test78" else ())
            ref = {v["donor"]:(v["sex"],*(float(v[k]) for k in measured)) for v in people}
            old = truth.setdefault((case,src),ref)
            check(set(old)==set(ref) and all(old[d][0]==v[0] and
                  all(close(a,b) for a,b in zip(old[d][1:],v[1:])) for d,v in ref.items()),
                  "Models do not share donors or measured clock controls")
            for key in CLOCKS:
                if case=="only" and key in ("real_target","real_fusion"):
                    check(missing(r["mae_"+key]) and all(missing(v[key]) for v in people),"Unobserved target")
                    continue
                mae = fmean(abs(float(v[key])-float(v["age"])) for v in people)
                check(math.isfinite(mae) and close(mae,r["mae_"+key]),"MAE mismatch "+key)
        for direction in DIRECTIONS.values():
            r = tr[model,direction]
            check(int(r["groups"])==1142 and int(r["donor_states"])==17 and int(r["replicates"])==1
                  and all(math.isfinite(float(r[k])) for k in METRICS),"Unexpected translation coverage")
    lines = ["# CIMA 四模型对比", "", "批次 \x60"+run+"\x60。每个模型训练一次，每个方向推理一次。", "",
             "## 78 人测试集翻译", "",
             "逐细胞在目标面板内归一化，按供体和细胞状态取均值，保留至少 20 个细胞的 1,142 组。"
             "距离使用真实训练集拟合的 50 维 PCA 和固定核带宽。供体相关性覆盖 17 个满足供体数要求的状态。",
             "这些指标衡量相对谱的恢复，不能解释为单细胞计数精度。",""]
    for src,dirn in DIRECTIONS.items():
        lines += ["### "+dirn.replace("_to_"," → "),"",
                  "| 模型 | MMD² ↓ | FD ↓ | Bulk PCC ↑ | CT-PCC ↑ | Donor Spearman ↑ |",
                  "|---|---:|---:|---:|---:|---:|"]
        for m in MODELS:
            r = tr[m,dirn]
            lines.append("| "+m+" | "+" | ".join(f"{float(r[k]):.6f}" for k in METRICS)+" |")
        lines.append("")
    lines += ["## 冻结 XAge 时钟 MAE（岁，越低越好）","",
              "生成目标只进入对应单模态时钟。融合使用真实源模态和生成目标。外部队列没有实测目标。"
              "三个基线直接聚合原生分值，scPopFlow 使用自身的时钟特征构建。输出单位会影响 MAE，因此它衡量整条流程对冻结时钟的适用性。",""]
    for (case,src),n in ARMS.items():
        lines += ["### "+("测试集" if case=="test78" else "外部队列")+f" {n} 人 · "+DIRECTIONS[src].replace("_to_"," → "),"",
                  "| 模型 | 真实源 | 生成目标 | 真实目标 | 融合 | 真实双模态 |","|---|---:|---:|---:|---:|---:|"]
        for model in MODELS:
            row = ag[model,case,src]
            cols = [row["mae_"+k] for k in ("real_source","pred_target","real_target","fusion","real_fusion")]
            lines.append("| "+model+" | "+" | ".join("—" if missing(x) else f"{float(x):.3f}" for x in cols)+" |")
        lines.append("")
    pending = dest/"report.md.pending"
    pending.write_text("\n".join(lines),encoding="utf-8")
    pending.replace(dest/"report.md")
    return {k:sha(dest/k) for k in ("sources.json","translation.tsv","immune_age.tsv","report.md")}

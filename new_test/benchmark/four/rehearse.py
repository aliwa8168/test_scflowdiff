"""No formal command is executed by these tests."""
import csv
import json
import shlex
from pathlib import Path
from tempfile import TemporaryDirectory
from report import MODELS,ARMS,DIRECTIONS,CLOCKS,METRICS,sha,check

def table(p,rows):
    p.parent.mkdir(parents=True,exist_ok=True)
    with p.open("w",newline="") as f:
        w = csv.DictWriter(f,fieldnames=rows[0],delimiter="\t")
        w.writeheader()
        w.writerows(rows)

def fake_exports(base,run):
    dest = base/"output/summary/scheme1"/run
    ages,trans,sources = [],[],{}
    for j,m in enumerate(MODELS):
        d = base/"output"/m/"scheme1"/run
        d.mkdir(parents=True)
        (d/"protocol.json").write_text(json.dumps(dict(model=m,train_id=run,inference_seeds=[42])))
        ts = [dict(model=m,direction=v,groups=1142,donor_states=17,replicates=1,
                   **{k:0.5 for k in METRICS}) for v in DIRECTIONS.values()]
        people,summary = [],[]
        for (case,src),n in ARMS.items():
            mae = {k: ("NA" if case=="only" and k in ("real_target","real_fusion") else
                       1+j if k in ("pred_target","fusion") else 2) for k in CLOCKS}
            summary.append(dict(model=m,source=src,cohort=case,sex="all",direction=DIRECTIONS[src],
                                n=n,replicates=1,**{"mae_"+k:v for k,v in mae.items()}))
            for i in range(n):
                people.append(dict(donor=f"mock-{i}",age=40,cohort=case,source=src,sex="male",
                                   **{k:(v if v=="NA" else 40+v) for k,v in mae.items()}))
        table(d/"immune_age/individual.tsv",people)
        table(d/"immune_age/summary.tsv",summary)
        table(d/"translation/summary.tsv",ts)
        signed = {k:sha(d/k) for k in ("protocol.json","immune_age/individual.tsv",
                                      "translation/summary.tsv","immune_age/summary.tsv")}
        (d/"verified.json").write_text(json.dumps(dict(files=signed,matrices={})))
        sources[m] = sha(d/"verified.json")
        trans.extend(ts)
        ages.extend(summary)
    table(dest/"translation.tsv",trans)
    table(dest/"immune_age.tsv",ages)
    (dest/"sources.json").write_text(json.dumps(sources))
    return dest,ages

def exercise(schedule,commands,build):
    run = "REHEARSAL"
    order = [*MODELS,"evaluate"]
    plan = commands(run)
    check([m for m,_ in plan]==order,"Incorrect order")
    check(plan[-1][1][-5:]==[run,run,"all","--diffx-repeats","1"],"Wrong evaluator")
    for i,(m,argv) in enumerate(plan):
        check(Path(argv[1]).is_file(),"Missing launcher")
        check(argv[2:]==(["train","--start-training",run] if i==0 else ["train",run,m])
              if i<len(MODELS) else argv[2:4]==["evaluate","--start-evaluation"],"Wrong entry point")
        print(f"SIMULATE {i+1}/5",m,shlex.join(argv))
    done = set()
    called = []
    def simulate(m,argv):
        if m=="evaluate":
            check(done==set(MODELS),"Training barrier broken")
        else:
            done.add(m)
        called.append(m)
    def phase(_):
        pass
    schedule(run,done.__contains__,simulate,phase)
    check(called==order,"Unexpected call sequence")
    for model in MODELS:
        called.clear()
        done.clear()
        def failing(m,argv):
            if m!=model:
                simulate(m,argv)
        try:
            schedule(run,done.__contains__,failing,phase)
        except RuntimeError as e:
            check("no verified training checkpoint" in str(e),"Unexpected mock failure")
        else:
            raise RuntimeError("Missing checkpoint was accepted")
        check("evaluate" not in called,"Evaluation invoked after failure")
        schedule(run,done.__contains__,simulate,phase)
        check(called==order,"Resume retrained completed stages")
    print("All four missing-checkpoint and recovery scenarios passed")
    with TemporaryDirectory(dir=Path(__file__).resolve().parents[3]/".cache/tmp") as temp:
        base = Path(temp)
        dest,ages = fake_exports(base,run)
        build(base,run)
        check((dest/"report.md").read_text().count("| scPopFlow |")==6,"Missing comparison tables")
        ages[0]["mae_pred_target"] = 42
        table(dest/"immune_age.tsv",ages)
        try:
            build(base,run)
        except RuntimeError as e:
            check("MAE mismatch" in str(e),"Unexpected report failure")
        else:
            raise RuntimeError("Corrupted age summary accepted")
        print("Mock outputs: 8 translation rows, 16 pooled age rows, 760 donor-direction records.")
        print("Report generation, shared controls and rejection of corrupted MAE passed.")

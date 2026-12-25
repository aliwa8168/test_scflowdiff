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
        (d/"protocol.json").write_text(json.dumps(dict(model=m,train_id=run,inference_seeds=[42],suite="qa",reference={},inputs={},train="qa",development="qa",metric_scope="unsampled_donor_state")))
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

def check_diffusion_stopping():
    from diffusion_schedule import stages, verify_training, LR
    from copy import deepcopy
    def record(flat):
        ae, df = stages()
        for stage in (ae,df):
            for i in range(stage.interval,stage.limit+1,stage.interval):
                stage.observe(i,1.0 if flat else 1.0/i)
                if stage.reason:
                    break
        return dict(ae_epochs=ae.run,training_steps=df.run,ae_validation=ae.summary(),
                    diffusion_validation=df.summary(),lr=LR,lr_anneal_steps=df.limit,
                    next_lr=LR*(1-df.run/df.limit),ae_batch=256,diffusion_batch=64,
                    guidance=3.0,ddpm_steps=1000,checkpoint="raw")
    files = {"encoder.pt","backbone/best.pt"}
    cap,early = record(False),record(True)
    check((cap["ae_epochs"],cap["training_steps"])==(50,100000),"Wrong diffusion limits")
    check((early["ae_epochs"],early["training_steps"])==(11,70000),"Wrong patience")
    verify_training(cap,files)
    verify_training(early,files)
    for kind in ("partial","too_long","wrong_best","bad_lr","late","missing"):
        d = deepcopy(early)
        if kind=="partial": d["ae_validation"]["losses"].pop()
        if kind=="too_long": d["training_steps"] = 100001
        if kind=="wrong_best": d["diffusion_validation"]["best"] = 70000
        if kind=="bad_lr": d["next_lr"] = 0.0
        if kind=="late": d["diffusion_validation"]["losses"].append(0.1)
        try:
            verify_training(d,files if kind!="missing" else {"encoder.pt"})
        except ValueError:
            continue
        raise RuntimeError("Accepted invalid scDiffusion-X record: "+kind)
    print("scDiffusion-X budget, patience, best selection and LR checks passed")

def exercise(schedule,commands,build):
    check_diffusion_stopping()
    run = "REHEARSAL"
    order = [*MODELS,"evaluate"]
    plan = commands(run)
    check([m for m,_ in plan]==order,"Incorrect order")
    check(plan[-1][1][-5:]==[run,run,"all","--diffx-repeats","1"],"Wrong evaluator")
    for i,(m,argv) in enumerate(plan):
        check(Path(argv[1]).is_file(),"Missing launcher")
        check(argv[2:]==(["train","--start-training",run] if i==0 else ["train",run,m])
              if i<len(MODELS) else argv[2:4]==["evaluate","--start-evaluation"],"Wrong entry point")
        print(f"SIMULATE {i+1}/{len(plan)}",m,shlex.join(argv))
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
    print(f"All {len(MODELS)} missing-checkpoint and recovery scenarios passed")
    with TemporaryDirectory(dir=Path(__file__).resolve().parents[3]/".cache/tmp") as temp:
        base = Path(temp)
        dest,ages = fake_exports(base,run)
        build(base,run)
        check((dest/"report.md").read_text().count("| scPopFlow |")==len(DIRECTIONS)+len(ARMS),"Missing comparison tables")
        from report import rows
        path = dest/"translation.tsv"
        translation = rows(path)
        original = translation[0]["fd"]
        translation[0]["fd"] = "314.159"
        table(path,translation)
        try:
            build(base,run)
        except RuntimeError as e:
            check("Translation summary differs" in str(e),"Unexpected translation failure")
        else:
            raise RuntimeError("Corrupted translation summary accepted")
        translation[0]["fd"] = original
        table(path,translation)
        ages[0]["mae_pred_target"] = 42
        table(dest/"immune_age.tsv",ages)
        try:
            build(base,run)
        except RuntimeError as e:
            check("MAE mismatch" in str(e),"Unexpected report failure")
        else:
            raise RuntimeError("Corrupted age summary accepted")
        print(f"Mock outputs: {len(translation)} translation rows, {len(ages)} pooled age rows, "
              f"{sum(ARMS.values())*len(MODELS)} donor-direction records.")
        print("Report generation, shared controls and rejection of corrupted FD and MAE passed.")

"""Linux entry point for a single serial GPU1 batch, with a verified training barrier."""
import argparse
from datetime import datetime
import fcntl
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import traceback

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0,str(HERE))
import json

SUITE = ROOT/"model/benchmark/scheme_official4"
ADAPTER = ROOT/"model/benchmark/official4"
POP = ROOT/"model/scPopFlow"
BATCH = ROOT/"output/summary/five"
GPU = "GPU-a03c9722-3bc7-c1ed-1d99-b492d649caf7"
sys.path.insert(0,str(SUITE))
from common import ENVS, bundle, sha, obj, MODELS
from report import check, build
sys.path.append(str(ADAPTER))
from diffusion_schedule import verify_training

def now():
    return datetime.now().astimezone().isoformat(timespec="seconds")

def write(p,value):
    tmp = p.with_suffix(".pending")
    tmp.write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False))
    tmp.replace(p)

def commands(run):
    entry = ["bash",str(SUITE/"scheme1.sh")]
    return [(MODELS[0],entry+["train","--start-training",run])] + [
        (m,["bash",str(ADAPTER/"run.sh"),"train",run,m]) for m in MODELS[1:]] + [
        ("evaluate",entry+["evaluate","--start-evaluation",run,run,"all","--diffx-repeats","1"])]

def schedule(run, ready, execute, phase):
    todo = commands(run)
    for name,argv in todo[:-1]:
        phase(name)
        if not ready(name):
            execute(name,argv)
        check(ready(name),name+" has no verified training checkpoint")
    phase("verify_all")
    for name in MODELS:
        check(ready(name),"Unverified model "+name)
    phase("evaluate")
    execute(*todo[-1])

def call(argv,**kw):
    print(now(),shlex.join(map(str,argv)),flush=True)
    subprocess.run(argv,check=True,**kw)

def verify_code():
    for folder,manifest in [(SUITE,"SHA256SUMS"),(POP,"SERVER.sha256")]:
        subprocess.run(["sha256sum","--quiet","-c",manifest],check=True,cwd=folder)
    for sh in [SUITE/"scheme1.sh", ADAPTER/"run.sh",ROOT/"run_five.sh"]:
        subprocess.run(["bash","-n",sh],check=True)

def preflight():
    check(ROOT==Path("/data/zhangbo/immuaging/XAge/04scFlowDiff/new_test"),"Wrong root")
    verify_code()
    uuid = subprocess.check_output(["nvidia-smi","-i","1","--query-gpu=uuid","--format=csv,noheader"],text=True).strip()
    check(uuid==GPU,"GPU1 UUID changed")
    records = {}
    for folder,n,d in [("train284",562648,284),("dev32",63807,32)]:
        p = ROOT/"data"/folder
        rec = records[folder] = obj(p/"meta.json")
        check(rec["n_cells"]==n and len(rec["donors"])==d,"Split mismatch")
        for f,h in rec["files"].items():
            check(sha(p/f)==h,"Data hash mismatch "+f)
    check(records["train284"]["axes"]==records["dev32"]["axes"]==obj(POP/"resources/panel.json"),
          "Panel ordering mismatch")
    check(not {d["id"] for d in records["train284"]["donors"]}.intersection(
        d["id"] for d in records["dev32"]["donors"]),"Overlapping donors")
    for key in [*ENVS.values(),"scpopflow"]:
        check(os.access(ROOT/f"envs/xage-{key}/bin/python",os.X_OK),"Missing interpreter "+key)
    repos = {}
    for name in ENVS:
        path = ROOT/"model"/name
        repos[name] = subprocess.check_output(["git","-C",path,"rev-parse","HEAD"],text=True).strip()
    import ast
    import hashlib
    pins = {n.targets[0].id:ast.literal_eval(n.value)
            for n in ast.parse((ADAPTER/"main.py").read_text()).body
            if isinstance(n,ast.Assign) and getattr(n.targets[0],"id",None) in ("PINS","SOURCE_DIGESTS")}
    check(repos==pins["PINS"],"Changed upstream revisions")
    for name in ENVS:
        diff = subprocess.check_output(["git","-C",ROOT/"model"/name,"diff","--no-ext-diff","--binary","HEAD","--"])
        check(hashlib.sha256(diff).hexdigest()==pins["SOURCE_DIGESTS"][name],"Changed source "+name)
    files = [SUITE/"SHA256SUMS",POP/"SERVER.sha256",ADAPTER/"run.sh",ROOT/"run_five.sh",
             HERE/"pipeline.py",HERE/"report.py",*(ADAPTER.glob("*.py")),
             *(ADAPTER/"envs").glob("*.txt"),ROOT/"data/train284/meta.json",ROOT/"data/dev32/meta.json"]
    print("GPU1 and data OK. Split 284/32, panel 2283/8979. No formal evaluation in preflight.")
    return dict(models=list(MODELS),gpu=GPU,revisions=repos,diffx_repeats=1,
                hashes={str(p.relative_to(ROOT)):sha(p) for p in files})

def training_path(name,run):
    p = ROOT/"output"/name/"formal"/run
    check(p.resolve()==p,"Redirected training path")
    return p

def ready(name,run):
    p = training_path(name,run)
    if name!=MODELS[0]:
        if not (p/"complete.json").is_file():
            return False
        record = obj(bundle(name))
        check(record["device"]==GPU and record["seed"]==42,"Training settings changed")
        if name=="scDiffusion-X":
            verify_training(record["details"], record["weights"])
        return True
    artifacts = p/"experiments/cima"
    manifest = artifacts/"weights/manifest.json"
    if not manifest.is_file():
        return False
    check(sha(p/"SERVER.sha256")==sha(POP/"SERVER.sha256"),"Wrong scPopFlow snapshot")
    for name,rec in obj(manifest).items():
        if name.endswith(".pt"):
            check(rec["steps_run"]==30000,"Incomplete P1 stage")
    for folder in ("runs/cache/encoder","runs/training/flow","runs/training/decoder"):
        check((artifacts/folder/"locked.json").is_file(),"Missing P1 stage lock")
    env = dict(os.environ,PYTHONPATH=f"{p}/src:{p}",CUDA_VISIBLE_DEVICES="")
    subprocess.run([ROOT/"envs/xage-scpopflow/bin/python","-Bu","-m","scpopflow","verify"],
                   cwd=p,env=env,check=True)
    return True

def work(run,folder,resume):
    stage = "preflight"
    def phase(label,**extra):
        nonlocal stage
        stage = label
        write(folder/"status.json",dict(batch=run,stage=label,time=now(),pid=os.getpid(),**extra))
        print(now(),label,flush=True)
    try:
        phase("preflight")
        os.environ["OFFICIAL4_TRAIN_ID"]=run
        spec = preflight()
        config = folder/"plan.json"
        if config.exists():
            check(obj(config)==spec,"Batch configuration changed")
        else:
            write(config,spec)
        def run_one(name,argv):
            if name in ENVS:
                p = training_path(name,run)
                if p.exists():
                    # Original trainers require a fresh directory. Preserve incomplete files intact.
                    check(resume and not (p/"complete.json").exists() and p.is_dir(),"Existing baseline run")
                    old = p.with_name(run+".unfinished-"+datetime.now().strftime("%Y%m%d_%H%M%S"))
                    check(not old.exists() and old.parent==p.parent,"Unsafe retry path")
                    p.rename(old)
                    print("Preserved incomplete attempt",old)
            if name=="evaluate":
                verify_code()
            call(argv,cwd=ROOT)
        schedule(run,lambda m:ready(m,run),run_one,phase)
        phase("report")
        files = build(ROOT,run)
        phase("complete",files=files,summary=str(ROOT/"output/summary/scheme1"/run))
    except BaseException as e:
        traceback.print_exc()
        phase("failed",at=stage,error=str(e))
        raise

def launch(run,resume):
    BATCH.mkdir(parents=True,exist_ok=True)
    lock = (BATCH/"gpu1.lock").open("a")
    try:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit("A five-model batch is running. Use --status.")
    folder = BATCH/run
    check(folder.resolve()==folder,"Redirected batch path")
    if resume:
        check((folder/"status.json").is_file() and obj(folder/"status.json")["stage"]!="complete",
              "No unfinished batch under this ID")
    else:
        for m in MODELS:
            check(not training_path(m,run).exists() and not (ROOT/"output"/m/"scheme1"/run).exists(),
                  "Existing training or evaluation directory")
        check(not (ROOT/"output/summary/scheme1"/run).exists(),"Existing summary")
        folder.mkdir()
    write(folder/"status.json",dict(batch=run,stage="queued",time=now()))
    write(BATCH/"latest.json",dict(batch=run))
    log = folder/"pipeline.log"
    stream = log.open("ab",buffering=0)
    pid = os.fork()
    if pid:
        print("Batch",run,"background PID",pid,"log",log)
        return
    os.setsid()
    with open(os.devnull,"rb") as f:
        os.dup2(f.fileno(),0)
    for fd in (1,2):
        os.dup2(stream.fileno(),fd)
    work(run,folder,resume)

def cli():
    p = argparse.ArgumentParser()
    opts = p.add_mutually_exclusive_group()
    opts.add_argument("--start",action="store_true")
    opts.add_argument("--resume",metavar="BATCH")
    opts.add_argument("--dry-run",action="store_true")
    opts.add_argument("--status",nargs="?",const="latest")
    args = p.parse_args()
    run = args.resume if args.resume is not None else args.status
    if run is not None and not re.fullmatch(r"[A-Za-z0-9_-]{1,64}",run):
        p.error("Invalid ID")
    if args.status:
        if run=="latest":
            if not (BATCH/"latest.json").exists():
                print("No five-model batch launched.")
                return
            run = obj(BATCH/"latest.json")["batch"]
        print((BATCH/run/"status.json").read_text())
    elif args.resume is not None or args.start:
        launch(run or datetime.now().strftime("five_%Y%m%d_%H%M%S"),bool(args.resume))
    else:
        print("DRY RUN. CPU synthetic checks and simulated commands only.")
        preflight()
        call(["bash",str(SUITE/"scheme1.sh"),"check"],cwd=ROOT)
        from rehearse import exercise
        exercise(schedule,commands,build)
        print("PASS. No real training or evaluation started.")

if __name__=="__main__":
    cli()

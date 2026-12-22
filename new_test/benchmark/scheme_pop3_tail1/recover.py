"""Restart evaluation only, in a fresh output directory. No training commands."""
from pathlib import Path
from datetime import datetime
import fcntl,sys,subprocess,os,json,traceback
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from report_tail import MODELS,sha,check,obj,build
from common import ROOT,ident,lock,bundle
def now():return datetime.now().astimezone().isoformat(timespec="seconds")
def main():
    os.umask(0o077)
    batch=ident(sys.argv[1])
    name=ident(batch+"_tail1")
    group=ROOT/"output/summary/five"
    folder=group/batch
    gate=(group/"gpu1.lock").open("a")
    fcntl.flock(gate,fcntl.LOCK_EX|fcntl.LOCK_NB)
    status=folder/"status.json"
    last=obj(status)
    check(last["models"]==list(MODELS) and last["deferred"]==["scDiffusion-X"] and last["stage"]!="complete","Wrong batch")
    old=folder/"status_before_tail_fix.json"
    if not old.exists():lock(old,last)
    plan=obj(folder/"plan_four.json")
    os.environ["OFFICIAL4_TRAIN_ID"]=batch
    for k in ["PYTHONPATH","PYTHONOPTIMIZE","SCPOPFLOW_CLOCK_ROOT","SCPOPFLOW_DATA_ROOT"]:
        os.environ.pop(k,None)
    for rel,h in plan["hashes"].items():check(sha(ROOT/rel)==h,"Changed initial file "+rel)
    check(subprocess.check_output(["nvidia-smi","-i","1","--query-gpu=uuid","--format=csv,noheader"],text=True).strip()==plan["gpu"],"GPU changed")
    for m in MODELS[1:]:bundle(m)
    subprocess.run(["sha256sum","--quiet","-c","SHA256SUMS"],cwd=HERE,check=True)
    lock(folder/"tail_fix.json",dict(batch=batch,evaluation=name,prior=sha(folder/"plan_four.json"),
        models=list(MODELS),suite=sha(HERE/"SHA256SUMS"),original_scPopFlow=sha(ROOT/"output/scPopFlow/scheme1"/batch/"verified.json"),
        reason="Bound the final minibatch to actual rows. No change to trained weights, outputs or scoring."))
    def phase(stage,**more):
        rec=dict(batch=batch,stage=stage,time=now(),pid=os.getpid(),models=list(MODELS),
                 deferred=["scDiffusion-X"],evaluation=name,**more)
        tmp=status.with_suffix(".pending")
        tmp.write_text(json.dumps(rec,indent=2))
        tmp.replace(status)
        print(now(),stage,name,flush=True)
    try:
        phase("evaluate")
        subprocess.run(["bash",str(HERE/"scheme1.sh"),"evaluate","--start-evaluation",batch,name,"all","--diffx-repeats","1"],cwd=ROOT,check=True)
        phase("report")
        files=build(ROOT,name)
        phase("complete",files=files,summary=str(ROOT/"output/summary/scheme1"/name))
    except BaseException as e:
        traceback.print_exc()
        phase("failed",at=obj(status)["stage"],error=str(e))
        raise
if __name__=="__main__":main()
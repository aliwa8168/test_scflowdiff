"""Build an isolated suite from the frozen evaluator. No evaluation is run here."""
from pathlib import Path
import hashlib
import subprocess

here = Path(__file__).resolve().parent
src = here.parent/"scheme1"
dst = here.parent/"scheme_official4"
def sha(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()
def read(f):
    return (src/f).read_text()
def replacepart(s,a,b,text):
    return s[:s.index(a)]+text+s[s.index(b,s.index(a)):]
assert sha(src/"SHA256SUMS")=="3b7be5cf48a6d9ea66d757ae66869a5c0c187a47238bb694e7f57546d7280c74"
subprocess.run(["sha256sum","--quiet","-c","SHA256SUMS"],cwd=src,check=True)
files = {f:read(f) for f in ("metrics.py","aggregate.py","retention.py","clocks.py","checks.py","synthetic.py")}
s = read("common.py").replace(' "JAMIE":"jamie",','').replace(' "scDAU":"scdau",','')
files["common.py"] = replacepart(s,"def bundle(","def other(",'''def bundle(name):
    run = ident(os.environ["OFFICIAL4_TRAIN_ID"])
    check(name in ENVS,"Unknown model")
    path = ROOT/"output"/name/"formal"/run
    check(path.resolve()==path,"Redirected model")
    ready = path/"complete.json"
    record = obj(ready)
    check(record["mode"]=="train" and record["name"]==name and record["train"]==562648
          and record["val"]==63807, "Require a full official4 training run")
    check(record["train_sha"]==sha(TRAIN/"meta.json") and
          record["dev_sha"]==sha(ROOT/"data/dev32/meta.json"),"Data changed")
    check(record["weights"] and record["code"],"Missing checkpoint files")
    for root,group in ((path,"weights"),(HERE.parent/"official4","code")):
        for rel,digest in record[group].items():
            f = root/rel
            check(f.resolve()==f and f.is_relative_to(root) and sha(f)==digest,"Changed file "+rel)
    return ready

''')
s = read("worker.py").replace(', training_folder','')
s = replacepart(s,"def load(name):","def infer(",'''def load(name):
    ready = bundle(name)
    spec = obj(ready)
    sys.path.insert(0,str(ROOT/"model/benchmark/official4"))
    from main import activate, GPU, PINS
    import os
    check(os.environ["CUDA_VISIBLE_DEVICES"]==GPU and torch.cuda.device_count()==1,"Expected GPU1")
    check(spec["repo"]==PINS[name] and str(torch.__version__)==spec["torch"],"Version mismatch")
    tr = obj(TRAIN/"meta.json")
    return activate(name).load(ready.parent,tr["axes"]),tr

''').replace("    net.cuda()\n","")
s = replacepart(s,"    # The XAge panel","    started =",'''    grouped = GroupPanel(d,s,nd,ns,width,"cuda") if paired else None
    batch = {"MultiVI":1024, "multiDGD":512, "scPair":512, "scDiffusion-X":2000}[name]
    x = x.astype(np.float32,copy=False)
''')
s = replacepart(s,"        a = torch.as_tensor","            grouped[sl] = y",'''        y = net(i,x[sl])
        check(y.shape==(sl.stop-sl.start,width) and np.isfinite(y).all() and y.min()>=0,
              f"Bad native values {name}/{src}/{start}")
        if paired:
''')
files["worker.py"] = s.replace('nargs=5','required=True,nargs=5').split('    else:\n        print(args.name,"CPU')[0]
s = read("run.py").replace('"six":MODELS[:-1]','"four":MODELS[1:]').replace('"six"','"four"')
s = s.replace('clean.pop("PYTHONPATH",None)','''clean.pop("PYTHONPATH",None)
            clean["LD_LIBRARY_PATH"]=str(exe.parent.parent/"lib")+":"+clean.get("LD_LIBRARY_PATH","")
            clean["WANDB_MODE"]="disabled"
            clean["WANDB_DISABLED"]="true"''')
s = s.replace("    torch.set_num_threads(3)",'''    for key in names:
        if key!=POP:
            bundle(key)
    torch.set_num_threads(3)''')
files["run.py"]=s
s = read("scheme1.sh").replace('model/benchmark/scheme1"', 'model/benchmark/scheme_official4"')
s = replacepart(s,"    for x in MultiVI","    exit 0;;","")
s = s.replace("JAMIE|","").replace("scDAU|","").replace(" || $5 == six","").replace("six","four")
s = s.replace("work=\"$root/output",'''export OFFICIAL4_TRAIN_ID="\${OFFICIAL4_TRAIN_ID:-$3}"
work="$root/output'''.replace("\\$","$"))
files["scheme1.sh"] = s
files["README.md"] = (here/"README.md").read_text()
for k,v in files.items():
    if k.endswith(".py"):
        compile(v,k,"exec")
    if k.endswith(".sh"):
        subprocess.run(["bash","-n"],input=v,text=True,check=True)
    assert all(token not in v for token in ("JAMIE","scDAU","pairs42_20261218","diffx42_logspace"))
dst.mkdir(exist_ok=False)
for k,v in files.items():
    (dst/k).write_text(v)
(dst/"SHA256SUMS").write_text("".join(f"{sha(dst/k)}  {k}\n" for k in sorted(files)))
print("Installed", dst)

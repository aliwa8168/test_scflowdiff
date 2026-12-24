"""Paths, pins and validation shared across the isolated Python environments."""
import os
import json
import hashlib
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
POP = "scPopFlow"
SOURCE = ROOT / "model" / POP
TRAIN = ROOT / "data/train284"
ENVS = {"multiDGD":"multidgd", "scPair":"scpair", "scDiffusion-X":"scdiffx",
        "scMM":"scpair", "scPairing":"scpair"}
MODELS = [POP, *ENVS]
MODES = ("rna", "atac")
ARMS = {("test78","rna"):78, ("test78","atac"):78, ("only","rna"):27, ("only","atac"):7}
CASES = tuple(ARMS)
METRICS = ("mmd2","fd","bulk_pcc","ct_pcc","donor_spearman")
SEEDS = (42, 43, 44)
DIRECTION = {"rna":"RNA_to_ATAC", "atac":"ATAC_to_RNA"}

def check(test, message):
    if not test:
        raise ValueError(message)

def ident(name):
    check(re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", name), "Invalid experiment ID")
    return name

def read(path):
    return Path(path).read_text(encoding="utf-8-sig")

def obj(path):
    return json.loads(read(path))

def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()

def lock(path, value):
    if path.exists():
        check(obj(path) == value, f"Frozen record differs: {path}")
    else:
        tmp = path.with_name(path.name + ".pending")
        tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False))
        os.replace(tmp, path)

def bundle(name):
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
    check(record.get("units")=="full_library_rate" and record.get("source_sha"),
          "Expected quantitative model")
    check(record["weights"] and record["code"],"Missing checkpoint files")
    for root,group in ((path,"weights"),(HERE.parent/"official4","code")):
        for rel,digest in record[group].items():
            f = root/rel
            check(f.resolve()==f and f.is_relative_to(root) and sha(f)==digest,"Changed file "+rel)
    return ready

def other(src):
    return MODES[1 - MODES.index(src)]

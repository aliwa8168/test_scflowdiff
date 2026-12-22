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
ENVS = {"MultiVI":"multivi", "multiDGD":"multidgd",
        "scPair":"scpair", "scDiffusion-X":"scdiffx"}
MODELS = [POP, *ENVS]
MODES = ("rna", "atac")
CASES = (("test78", "rna"), ("test78", "atac"), ("only", "rna"), ("only", "atac"))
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
    check(record["weights"] and record["code"],"Missing checkpoint files")
    for root,group in ((path,"weights"),(HERE.parent/"official4","code")):
        for rel,digest in record[group].items():
            # One audited inference-only update for MultiVI trained with sparse RNA
            # placeholders. Keep the original training receipt and pin the exact new adapter.
            if (group == "code" and name == "MultiVI" and rel == "vi.py"
                    and digest == "67510bcc9d58eb70ad273ff3968997241c5b2ae1de8dfab4615d41a0b143e088"):
                digest = "d69f30b7a52a2d768d29e0f2efa73a9e5602faa53bb70699498eaec445b47ce8"
            f = root/rel
            check(f.resolve()==f and f.is_relative_to(root) and sha(f)==digest,"Changed file "+rel)
    return ready

def other(src):
    return MODES[1 - MODES.index(src)]

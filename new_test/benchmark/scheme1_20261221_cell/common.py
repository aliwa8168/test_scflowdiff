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
ENVS = {"MultiVI":"multivi", "JAMIE":"jamie", "multiDGD":"multidgd",
        "scPair":"scpair", "scDAU":"scdau", "scDiffusion-X":"scdiffx"}
MODELS = [*ENVS, POP]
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
    run = "diffx42_logspace_20261219" if name == "scDiffusion-X" else "pairs42_20261218"
    work = ROOT / "output" / name / "formal" / run
    trained = obj(work / "trained.json")
    p = work / "protocol.json"
    check(sha(p) == trained["protocol"], f"Wrong training protocol for {name}")
    spec = obj(p)
    check(spec["name"] == name and spec["train"] == sha(TRAIN / "meta.json"), "Training mismatch")
    selected = work / trained["stages"][-1]["stage"] / "selected.pt"
    check(selected == ROOT / trained["selected"] and sha(selected) == trained["stages"][-1]["sha"],
          f"Wrong final checkpoint for {name}")
    return selected

def training_folder(name):
    return HERE.parent / ("training_diffx_v2" if name == "scDiffusion-X" else "training")

def other(src):
    return MODES[1 - MODES.index(src)]

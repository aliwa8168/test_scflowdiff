"""Experiment paths, checkpoint selection and artifact verification."""

import hashlib
import json
import math
import os
import stat
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

PACKAGE = Path(__file__).resolve().parent
PROJECT = PACKAGE.parents[1]
RESOURCES = PROJECT / "resources"
CONFIG = RESOURCES / "defaults.json"


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


DEFAULTS = read(CONFIG)


def run_paths(project, dataset, name=None, decoder=None):
    """Resolve the backbone and output roots. Never substitute another model's weights."""
    if dataset not in DEFAULTS["datasets"]:
        raise ValueError("Choose cima or openproblem")
    root = project / "experiments"
    active = root / "active.json"
    selected = read(active).get(dataset) if not name and active.is_file() else None
    for label in (name, decoder, *(selected.values() if selected else ())):
        if label is not None and not label.replace("_", "").isalnum():
            raise ValueError("Run names may contain letters, digits and underscores")
    base = root / (f"{dataset}_{name}" if name else dataset)
    work = base
    if selected:
        base, work = root / selected["backbone"], root / selected["run"]
    if decoder:
        work = base / "decoders" / decoder
    return base, work


DATASET = os.environ.get("SCPOPFLOW_DATASET", DEFAULTS["dataset"])
BASE, WORK = run_paths(PROJECT, DATASET, os.environ.get("SCPOPFLOW_RUN_NAME"),
                       os.environ.get("SCPOPFLOW_DECODER_RUN"))
REUSE_BACKBONE = BASE != WORK
WEIGHTS = WORK / "weights"
RESULTS = WORK / "results"
RUNS = WORK / "runs"


def data_root():
    override = os.environ.get("SCPOPFLOW_DATA_ROOT")
    local = PROJECT / "data_root.txt"
    name = override or (
        local.read_text(encoding="utf-8-sig").strip() if local.exists() else "data"
    )
    return (PROJECT / name).resolve()


RAW = data_root()
OPEN = DATASET == "openproblem"
CIMA_FILES = DEFAULTS["datasets"]["cima"]
TEST_KEY = CIMA_FILES["test_key"]
PAIRED = RAW / DEFAULTS["datasets"][DATASET]["paired"]
CLOCK_DATA = Path(os.environ.get("SCPOPFLOW_CLOCK_ROOT", RAW / CIMA_FILES["clock_root"])).resolve()
CACHE = BASE / "runs/cache"
PANEL = (CACHE if OPEN else RESOURCES) / "panel.json"
PACK = CACHE / "development.h5"
AE = CACHE / "encoder"
OUT = RUNS / "training"
FLOW = BASE / "runs/training/flow"
ARM = OUT / "decoder"
EVALUATION = RESULTS
MODEL = "scPopFlow"


def rel(path):
    return Path(path).resolve().relative_to(PROJECT).as_posix()


def locate(name):
    return safe_path(PROJECT, name)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def verify(path, expected):
    require(
        path.is_file() and digest(path) == expected,
        f"Missing or changed artifact: {path}",
    )


def safe_path(root, relative):
    rel = Path(relative)
    require(not rel.anchor and ".." not in rel.parts and rel.parts, "Invalid relative path")
    current = root
    for part in rel.parts:
        current = current / part
        if os.path.lexists(current):
            info = current.lstat()
            require(
                not stat.S_ISLNK(info.st_mode)
                and not (
                    getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
                ),
                f"Link or junction refused: {current}",
            )
    require(current.resolve().is_relative_to(root), "Path outside run")
    return current


def expire(root, files, proof):
    """Call only after validation of the run's result bundle. Never scan other runs."""
    # Local implementation of the workspace retention contract.
    root = Path(root).absolute()
    require(
        root.is_dir() and root.resolve() == root,
        "Invalid or redirected experiment root",
    )
    require(files and proof, "Missing exports or evaluation evidence")
    receipt = safe_path(root, "rates_cleanup.json")
    fingerprint = {"evidence": proof, "expected": files}
    if receipt.exists():
        old = read(receipt)
        require(
            all(old[k] == v for k, v in fingerprint.items()),
            "Changed run after cleanup",
        )
        if old["state"] == "complete":
            return old
    items = []
    for name, h in files.items():
        p = safe_path(root, name)
        require(
            p.name == "rates.npy" and p.parent.name in ("rna", "atac"),
            "Unexpected filename",
        )
        if p.exists():
            info = p.stat()
            require(
                stat.S_ISREG(info.st_mode) and info.st_nlink == 1,
                "Not a single regular file",
            )
            verify(p, h)
            items.append((p, info))

    def persist(value):
        pending = receipt.with_suffix(".json.tmp")
        with pending.open("x", encoding="utf8") as f:
            json.dump(value, f, indent=2, allow_nan=False)
            f.flush()
            os.fsync(f.fileno())
        os.replace(pending, receipt)

    result = dict(
        **fingerprint,
        state="verified",
        bytes_removed=0,
        present=[p.relative_to(root).as_posix() for p, _ in items],
        time=datetime.now().astimezone().isoformat(),
    )
    if receipt.exists():
        result["present"] = old["present"]
        result["bytes_removed"] = old["bytes_removed"]
    persist(result)
    for p, info in items:
        now = safe_path(root, p.relative_to(root)).stat()
        require(
            os.path.samestat(info, now)
            and info.st_size == now.st_size
            and info.st_mtime_ns == now.st_mtime_ns
            and now.st_nlink == 1,
            "Matrix changed during cleanup",
        )
        p.unlink()
        result["bytes_removed"] += info.st_size
        persist(result)
    result["state"] = "complete"
    persist(result)
    return result


def check(path, expected):
    verify(path, expected)
    return path


def write(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False, ensure_ascii=False), encoding="utf8")
    os.replace(tmp, path)


def manifest(paths):
    return {rel(p): digest(p) for p in paths}


def verify_files(entries):
    for name, sha in entries.items():
        verify(locate(name), sha)


def require_pack():
    metadata = read(CACHE / "development.json")
    verify(PACK, metadata["sha256"])
    verify(PANEL, metadata["panel"])
    return metadata["id"]


def only_file(source):
    return RAW / CIMA_FILES["only"][source]


@dataclass(frozen=True)
class StepPlan:
    """Fixed updates. Select the earliest minimum after the entire run."""

    interval: int
    warmup: int
    metric: str = "score"
    max_steps: int = 30000

    def __post_init__(self):
        require(
            0 < self.warmup < self.max_steps
            and self.interval > 0
            and self.max_steps % self.interval == 0,
            "Invalid schedule",
        )

    def protocol(self):
        return dict(
            steps=self.max_steps,
            interval=self.interval,
            warmup=self.warmup,
            metric=self.metric,
        )

    def lr(self, step, peak, floor):
        if step <= self.warmup:
            return peak * step / self.warmup
        progress = (step - self.warmup) / (self.max_steps - self.warmup)
        return floor + (peak - floor) * 0.5 * (1 + math.cos(math.pi * progress))

    def steps(self, start, history):
        require(
            start == len(history) * self.interval and start <= self.max_steps,
            "Invalid checkpoint boundary",
        )
        for i, row in enumerate(history, 1):
            require(
                row["step"] == i * self.interval and math.isfinite(row[self.metric]),
                "Invalid validation history",
            )
        for step in range(start + 1, self.max_steps + 1):
            yield step
            if step % self.interval == 0:
                require(len(history) == step // self.interval, "Missing validation")

    def observe(self, history, row):
        require(
            row["step"] == (len(history) + 1) * self.interval <= self.max_steps,
            "Unexpected validation step",
        )
        require(math.isfinite(row[self.metric]), "Nonfinite validation metric")
        improved = not history or row[self.metric] < min(h[self.metric] for h in history)
        history.append(row)
        return improved

    def selection(self, history):
        require(history and history[-1]["step"] == self.max_steps, "Training not finished")
        best = min(history, key=lambda h: h[self.metric])
        return dict(step=best["step"], steps_run=self.max_steps)


AE_PLAN = StepPlan(5000, 500, "joint_nll")
FLOW_PLAN = StepPlan(2500, 500)
DECODER_PLAN = StepPlan(1500, 300)


def decoder_selection(history):
    """Select the earliest minimum for each output, independently of the joint score."""
    steps, values = {}, {}
    for mode in ("rna", "atac"):
        require(all(math.isfinite(row["validation"][mode]) for row in history),
                f"Nonfinite {mode} validation")
        row = min(history, key=lambda r: (r["validation"][mode], r["step"]))
        steps[mode] = row["step"]
        values[mode] = row["validation"][mode]
    return dict(step=steps, validation=values, score=sum(values.values()) / len(values))


def evaluation_complete(results):
    if (results / "translation.lock.json").is_file():
        return True
    receipt = results / "rates_cleanup.json"
    return ((results / "report.lock.json").is_file() and receipt.is_file()
            and read(receipt)["state"] == "complete")


def verify_release():
    """Verify all frozen artifacts and the signed-off outputs without loading donor data."""
    spec = read(WEIGHTS / "manifest.json")
    require(
        set(spec) == {"ae.pt", "flow.pt", "decoder.pt", "preprocess.npz"},
        "Missing artifacts",
    )
    for name, entry in spec.items():
        verify(WEIGHTS / name, entry["sha256"])
    require(spec["decoder.pt"]["model"] == MODEL, "Model name mismatch")
    for folder, name, plan in (
        (AE, "ae.pt", AE_PLAN),
        (FLOW, "flow.pt", FLOW_PLAN),
        (ARM, "decoder.pt", DECODER_PLAN),
    ):
        if not (folder / "locked.json").exists():
            continue
        score = plan.metric
        lock = read(folder / "locked.json")
        history = read(folder / "validation.json")
        best = min(history, key=lambda v: (v[score], v["step"]))
        require(
            spec[name]["steps_run"] == plan.max_steps
            and [r["step"] for r in history]
            == list(range(plan.interval, plan.max_steps + 1, plan.interval)),
            "Invalid training budget",
        )
        if name == "decoder.pt":
            best = decoder_selection(history)
            require(lock["validation"] == best["validation"]
                    and lock["protocol_sha256"] == spec[name]["protocol"],
                    "Incorrect per-target validation or protocol")
            verify(OUT / "protocol.json", spec[name]["protocol"])
        require(
            lock["sha256"] == spec[name]["sha256"]
            and lock["step"] == best["step"] == spec[name]["step"]
            and lock[score] == best[score],
            "Invalid selection",
        )
        print(name, "selected", best["step"])
    if OPEN and (RESULTS / "translation.lock.json").exists():
        receipt = read(RESULTS / "translation.lock.json")
        verify_files(receipt["files"])
    if (RESULTS / "report.lock.json").exists():
        for key, h in read(RESULTS / "report.lock.json").items():
            verify(safe_path(RESULTS, key), h)
        receipt = read(RESULTS / "rates_cleanup.json")
        require(
            receipt["state"] == "complete"
            and receipt["evidence"]["report"] == digest(RESULTS / "report.lock.json"),
            "Cleanup incomplete",
        )
        require(
            not any(safe_path(RESULTS, p).exists() for p in receipt["expected"]),
            "Unexpected prediction matrix",
        )
    print(MODEL, "verified", rel(WEIGHTS))

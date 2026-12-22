"""Train, evaluate and verify scPopFlow. Finished experiments are verified in place."""

import argparse
import os
import subprocess
import sys
from datetime import datetime


def parse_args():
    p = argparse.ArgumentParser(prog="python -m scpopflow", description=__doc__)
    p.add_argument("command", nargs="?", default="run",
                   choices=["prepare", "train", "evaluate", "run", "verify"])
    p.add_argument("--dataset", choices=["cima", "openproblem"], help="CIMA by default")
    p.add_argument("--run-name", help="Separate full run under experiments/<dataset>_<name>")
    p.add_argument("--decoder-run", help="Stage 3 only, reusing the selected AE and Flow")
    p.add_argument("--agop", choices=["auto", "on", "off"])
    p.add_argument("--dry-run", action="store_true", help="Show paths and stages without execution")
    args = p.parse_args()
    # All stages and the verifier must resolve the same paths on first import.
    for key in ("dataset", "run_name", "decoder_run", "agop"):
        value = getattr(args, key)
        if value is not None:
            os.environ["SCPOPFLOW_" + key.upper()] = str(value)
    return args


def module(name):
    from .utils import PROJECT

    print("Running", name, flush=True)
    subprocess.run([sys.executable, "-B", "-u", "-m", name], cwd=PROJECT, check=True)


def plan(command, results, reuse):
    from .utils import evaluation_complete

    if command == "verify" or evaluation_complete(results):
        return ["verify"]
    if (results / "report.lock.json").exists():
        # Scoring finished but the verified cleanup was interrupted.
        command = "evaluate"
    if command == "prepare":
        if reuse:
            raise ValueError("A decoder run reuses the prepared cache")
        return ["scpopflow.prepare"]
    stages = []
    if command in ("run", "train"):
        if not reuse:
            stages.extend(["scpopflow.prepare", "scpopflow.autoencoder", "scpopflow.flow"])
        stages.append("scpopflow.train")
    return stages + ["evaluation.evaluate", "verify"]


def record_launch(stages):
    """Save the first mutating invocation without replacing an existing run record."""
    from .utils import BASE, CONFIG, DATASET, DEFAULTS, PACKAGE, PROJECT, WORK, digest, manifest, rel, write

    path = WORK / "launch.json"
    if path.exists():
        return
    WORK.mkdir(parents=True, exist_ok=True)
    code = sorted(PACKAGE.glob("*.py")) + sorted((PROJECT / "evaluation").glob("*.py"))
    write(path, dict(
        started=datetime.now().astimezone().isoformat(), pid=os.getpid(),
        argv=[sys.executable, "-m", "scpopflow", *sys.argv[1:]],
        dataset=DATASET, backbone=rel(BASE), run=rel(WORK), stages=stages,
        options={key: os.environ.get("SCPOPFLOW_" + key.upper()) for key in
                 ("run_name", "decoder_run", "data_root", "clock_root")},
        agop=os.environ.get("SCPOPFLOW_AGOP", DEFAULTS["agop"]),
        config=DEFAULTS, config_sha256=digest(CONFIG), source=manifest(code),
    ))


def main():
    if not __debug__:
        raise RuntimeError("Run with protocol checks enabled")
    args = parse_args()
    from .utils import BASE, RESULTS, REUSE_BACKBONE, WORK, verify_release

    stages = plan(args.command, RESULTS, REUSE_BACKBONE)
    print("Experiment", WORK, flush=True)
    if REUSE_BACKBONE:
        print("AE and Flow", BASE, flush=True)
    if args.dry_run:
        print(" -> ".join(stages))
        return
    if stages != ["verify"]:
        record_launch(stages)
    for stage in stages:
        if stage == "verify":
            verify_release()
        else:
            module(stage)


if __name__ == "__main__":
    main()

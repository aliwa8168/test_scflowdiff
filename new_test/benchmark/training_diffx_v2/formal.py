"""Train-only CLI. No evaluation cohort, clock, or age data. No benchmark weights."""

import argparse, random, subprocess, json, math, re, gc, fcntl
from dataclasses import asdict
from pathlib import Path
import numpy as np
import torch
from engine import PLANS, Engine, ROOT, GPU, load, model, device, sha, write_json, now, cache
from validation import validation


def save(path, obj):
    tmp = path.with_suffix(".pt.partial")
    torch.save(obj, tmp)
    tmp.replace(path)


def state(model, engine):
    out = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    if engine.ema is not None:
        for k, v in engine.ema.state_dict().items():
            out["net." + k] = v.detach().cpu().clone()
    return out


def decision(s, cycle, score, track):
    """One cycle = one epoch or 10,000 diffusion updates. Ties keep first."""
    if not math.isfinite(score):
        raise ValueError("nonfinite validation")
    improved = score < track["best"]
    if improved:
        track.update(best=score, selected=cycle, stale=0)
    elif cycle >= s.minimum:
        track["stale"] += 1
    if s.key == "diffusion" and cycle == 15 and track["selected"] >= 13:
        track["limit"] = 30
    reason = "patience" if track["stale"] >= s.patience else ("cap" if cycle >= track["limit"] else "")
    return improved, reason


def rng_state():
    return dict(
        cpu=torch.get_rng_state(),
        cuda=torch.cuda.get_rng_state(),
        python=random.getstate(),
        numpy=np.random.get_state(),
    )


def restore_rng(r):
    torch.set_rng_state(r["cpu"])
    torch.cuda.set_rng_state(r["cuda"])
    random.setstate(r["python"])
    np.random.set_state(r["numpy"])


def run_stage(name, net, s, train, dev, ds, out, identity):
    out.mkdir(exist_ok=True)
    final = out / "selected.pt"
    lock = out / "complete.json"
    if lock.exists():
        record = json.loads(lock.read_text())
        assert record["identity"] == identity and record["sha"] == sha(final)
        net.load_state_dict(torch.load(final, map_location="cpu", weights_only=True))
        return record
    seed = 42 + PLANS[name].index(s)
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    eng = Engine(name, net, s, train)
    vcache = cache(net, s.key, dev, False) if s.mode == "native" else None
    eng.train()
    last = out / "resume.pt"
    track = dict(best=math.inf, selected=0, stale=0, limit=s.epochs)
    best_state = None
    completed = 0
    reason = ""
    if last.exists():
        # Private, project-generated checkpoint with optimizer and RNG states.
        pack = torch.load(last, weights_only=False, map_location="cpu")
        assert pack["identity"] == identity
        net.load_state_dict(pack["net"])
        eng.opt.load_state_dict(pack["opt"])
        if eng.rep is not None:
            eng.rep.load_state_dict(pack["rep"])
        if eng.ema is not None:
            eng.ema.load_state_dict(pack["ema"])
        track, best_state, completed, reason = (
            pack["track"],
            pack["best_state"],
            pack["completed"],
            pack["reason"],
        )
        restore_rng(pack["rng"])
        del pack
    print(name, s.key, 'start_step', completed, 'resumed', last.exists(), flush=True)
    while not reason:
        t = now()
        eng.start(completed)
        losses = []
        for step in range(completed, completed + eng.it):
            losses.append(eng.update(step))
            if (step + 1) % 500 == 0:
                if not torch.isfinite(torch.stack(losses[-500:])).all():
                    raise FloatingPointError(s.key)
                print(name, s.key, step + 1, float(losses[-1]), flush=True)
        if not torch.isfinite(torch.stack(losses)).all():
            raise FloatingPointError(s.key)
        eng.validate_params()
        train_s = now() - t
        completed += eng.it
        cycle = completed // eng.it
        score = validation(eng, dev, ds, vcache)
        improved, reason = decision(s, cycle, score, track)
        if improved:
            best_state = state(net, eng)
        print(
            name,
            s.key,
            "cycle",
            cycle,
            "step",
            completed,
            "train_s",
            train_s,
            "selected",
            track["selected"],
            "stale",
            track["stale"],
            flush=True,
        )
        # Only epoch boundaries are resumed. multiDGD representations have stepped.
        save(
            last,
            dict(
                identity=identity,
                net=net.state_dict(),
                opt=eng.opt.state_dict(),
                rep=eng.rep.state_dict() if eng.rep is not None else None,
                ema=eng.ema.state_dict() if eng.ema is not None else None,
                completed=completed,
                best_state=best_state,
                track=track,
                rng=rng_state(),
                reason=reason,
            ),
        )
    net.load_state_dict(best_state)
    save(final, best_state)
    record = dict(
        identity=identity,
        stage=s.key,
        completed=completed,
        selected_step=track["selected"] * eng.it,
        sha=sha(final),
        stop=reason,
    )
    write_json(lock, record)
    return record


def train(name, run_id):
    if not re.fullmatch("[a-zA-Z0-9_-]{1,64}", run_id):
        raise ValueError("invalid run ID")
    if name != 'scDiffusion-X':
        raise ValueError('scDiffusion-X only')
    device()
    tr, x, td = load("train")
    dv, v, ds = load("validation")
    assert tr["axes"] == dv["axes"] and tr["states"] == dv["states"] and tr["inputs"] == dv["inputs"]
    assert not {d["id"] for d in tr["donors"]} & {d["id"] for d in dv["donors"]}
    out = Path("output") / name / "formal" / run_id
    out.mkdir(exist_ok=True, parents=True)
    protocol = dict(
        name=name,
        atac_nll='log_softmax_poisson_v2',
        gradient_check='before_optimizer',
        seed=42,
        torch=str(torch.__version__),
        gpu=GPU,
        git=subprocess.check_output(
            ["git", "-C", "model/" + name, "rev-parse", "HEAD"], text=True
        ).strip(),
        stages=[asdict(s) for s in PLANS[name]],
        train=sha(Path("data/train284/meta.json")),
        dev=sha(Path("data/dev32/meta.json")),
        code={k: sha(ROOT / (k + ".py")) for k in ("formal", "engine", "plan", "networks", "validation")},
        wrappers={k: sha(ROOT.parent / (k + ".py")) for k in ("adapters", "dau", "diffx")},
    )
    path = out / "protocol.json"
    if path.exists():
        if json.loads(path.read_text()) != protocol:
            raise RuntimeError("Protocol mismatch. Use a fresh run ID.")
    else:
        write_json(path, protocol)
    net = model(name, tr, x)
    parent = sha(path)
    stages = []
    for s in PLANS[name]:
        rec = run_stage(name, net, s, x, v, ds, out / s.key, parent)
        parent = rec["sha"]
        stages.append(rec)
        net.zero_grad(set_to_none=True)
        gc.collect()
        torch.cuda.empty_cache()
    write_json(
        out / "trained.json",
        dict(stages=stages, protocol=sha(path), selected=str(out / stages[-1]["stage"] / "selected.pt")),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("name", choices=list(PLANS))
    cli.add_argument("--run-id", required=True)
    cli.add_argument("--start-training", action="store_true", required=True)
    args = cli.parse_args()
    with open("output/setup/smoke.lock", "a") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        train(args.name, args.run_id)

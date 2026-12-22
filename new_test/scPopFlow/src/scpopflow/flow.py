"""Train the bidirectional OT-CFM and cache only its centered Heun residuals."""

import copy
import gc
import time

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

from .data import (
    FLOW,
    ROOT,
    Data,
    load,
    read,
    record,
    save,
    setup,
    sha,
    status,
    tensor,
    verify,
    write,
)
from .models import (ECO_WIDTH, FLOW_CELLS, HEUN_STEPS, LATENT_DIM, MODES,
                     TOKENS, TOKEN_WIDTH, BatchedHeun, EcoFlow)
from .utils import CACHE, WEIGHTS, rel


def fm(model, batch):
    features, x, y, t, s, src, meta, sizes = batch
    cost = torch.cdist(x, y, compute_mode="donot_use_mm_for_euclid_dist").square().cpu().numpy()
    perm = np.stack(
        [np.r_[linear_sum_assignment(c[:k, :k])[1], np.arange(k, FLOW_CELLS)] for c, k in zip(cost, sizes)]
    )
    target = y.gather(1, tensor(perm)[..., None].expand_as(y))
    # Padding is only a storage detail. Attention is per cell, all padded cells have zero weight.
    group = torch.arange(len(s), device="cuda").repeat_interleave(FLOW_CELLS)
    xt = torch.lerp(x, target, t[:, None, None])
    pred = model(features, xt.reshape(-1, TOKENS, TOKEN_WIDTH), t, s, src, meta, group).view_as(x)
    err = (pred - (target - x)).square().mean(2)
    n = tensor(sizes)
    return (err * (torch.arange(FLOW_CELLS, device="cuda") < n[:, None])).sum(1) / n


@torch.inference_mode()
def validation(db, ema):
    gen = torch.Generator(device="cuda").manual_seed(903)
    groups = np.argwhere((~db.train[:, None]) & (db.sizes >= 2))
    scores = []
    for src in (0, 1):
        items = np.column_stack([groups, np.full(len(groups), src)])
        loss = (
            torch.cat(
                [
                    fm(ema, db.sample(None, gen, items[i : i + 32]))
                    for i in range(0, len(items), 32)
                ]
            )
            .cpu()
            .numpy()
        )
        scores.append(float(np.mean([loss[groups[:, 0] == d].mean() for d in db.val])))
    return scores


def run(db, version, pilot=False):
    plan = db.flow_plan()
    setup()
    net = EcoFlow(db.S).cuda()
    ema = copy.deepcopy(net).eval().requires_grad_(False)
    opt = torch.optim.AdamW(
        [
            dict(params=net.flow.parameters(), weight_decay=0.01),
            dict(params=net.eco.parameters(), weight_decay=0.1),
        ],
        lr=0.0003,
        betas=(0.9, 0.95),
        fused=True,
    )
    rng = np.random.default_rng(42)
    gen = torch.Generator(device="cuda").manual_seed(42)
    params = list(net.parameters())
    avg = list(ema.parameters())
    start = 0
    history = []
    resume = FLOW / "resume.pt"
    if not pilot and resume.exists():
        ck = load(resume)
        assert ck["version"] == version
        net.load_state_dict(ck["net"])
        ema.load_state_dict(ck["ema"])
        opt.load_state_dict(ck["opt"])
        gen.set_state(ck["gen"])
        rng.bit_generator.state = ck["rng"]
        torch.cuda.set_rng_state(ck["cuda"])
        start, history = ck["step"], ck["history"]
        del ck
    steps = range(1, 301) if pilot else plan.steps(start, history)
    torch.cuda.synchronize()
    tick = time.perf_counter()
    vals = []
    for step in steps:
        if pilot and step == 101:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            tick = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        loss = fm(net, db.sample(rng, gen)).mean()
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        lr = plan.lr(step, 0.0003, 0.00001)
        for group in opt.param_groups:
            group["lr"] = lr
        opt.step()
        with torch.no_grad():
            torch._foreach_lerp_(avg, params, 0.001)
        vals.append(loss.detach())
        if step in (1, 100, 300) or step % 500 == 0 or (not pilot and step % plan.interval == 0):
            item = dict(
                step=step,
                lr=lr,
                fm=float(torch.stack(vals).mean()),
                grad=float(grad),
                seconds=time.perf_counter() - tick,
                peak_mib=torch.cuda.max_memory_allocated() / 2**20,
            )
            vals.clear()
            if not pilot:
                record(FLOW / "train.jsonl", **item)
            status("flow_pilot" if pilot else "flow_train", **item)
        if pilot and step == 300:
            info = dict(
                ms=item["seconds"] * 5,
                peak_mib=item["peak_mib"],
                val=validation(db, ema),
                parameters=sum(p.numel() for p in net.parameters()),
                gpu=torch.cuda.get_device_name(),
            )
            write(FLOW / "pilot.json", info)
            status("flow_pilot_ok", **info)
            return
        if not pilot and step % plan.interval == 0:
            scores = validation(db, ema)
            row = dict(
                step=step,
                rna_to_atac=scores[0],
                atac_to_rna=scores[1],
                score=sum(scores) / 2,
            )
            if plan.observe(history, row):
                save(
                    WEIGHTS / "flow.pt",
                    dict(ema=ema.state_dict(), version=version, **row),
                )
            write(FLOW / "validation.json", history)
            save(
                resume,
                dict(
                    version=version,
                    history=history,
                    step=step,
                    net=net.state_dict(),
                    ema=ema.state_dict(),
                    opt=opt.state_dict(),
                    gen=gen.get_state(),
                    rng=rng.bit_generator.state,
                    cuda=torch.cuda.get_rng_state(),
                ),
            )
            status("flow_validate", **row)
    best = min(history, key=lambda r: r["score"])
    ck = load(WEIGHTS / "flow.pt")
    assert ck["version"] == version and ck["step"] == best["step"] and ck["score"] == best["score"]
    write(FLOW / "validation.json", history)
    write(
        FLOW / "locked.json",
        dict(
            best,
            **plan.selection(history),
            version=version,
            sha256=sha(WEIGHTS / "flow.pt"),
        ),
    )
    status("flow_locked", **plan.selection(history), score=best["score"])


@torch.inference_mode()
def endpoints(db):
    lock = read(FLOW / "locked.json")
    assert sha(WEIGHTS / "flow.pt") == lock["sha256"]
    net = EcoFlow(db.S).cuda().eval().requires_grad_(False)
    net.load_state_dict(load(WEIGHTS / "flow.pt")["ema"])
    solver = BatchedHeun(net.flow)
    files = {}
    for src in (0, 1):
        name = MODES[1 - src]
        ctx = db.means.new_empty((len(db.train), db.S, net.eco.norm.normalized_shape[0] * 2))
        # Draw one stream in donor order for the frozen endpoint cache.
        gen = torch.Generator(device="cuda").manual_seed(1024 + src)
        for d in torch.arange(len(db.train), device="cuda").split(24):
            mode = torch.full_like(d, src)
            lo, gl = net.eco(*db.ecosystem(d, mode, gen, validation=True))
            ctx[d] = torch.cat([lo, gl[:, None].expand(-1, db.S, -1)], -1)
        ctx = ctx.flatten(0, 1)
        tick = time.perf_counter()
        y = torch.empty((db.N, LATENT_DIM), device="cuda")
        # Group rows for efficient context lookup. Restore original order by index.
        key = tensor(db.key)
        for pos in range(0, db.N, solver.batch):
            idx = db.sorted_cells[pos : pos + solver.batch]
            ids = key[idx]
            x = db.z[idx + db.N * src] - db.means[src].flatten(0, 1)[ids]
            meta = torch.cat((db.sex_onehot[ids // db.S], x.new_ones((len(x), 1))), 1)
            y[idx] = solver(
                x.view(-1, TOKENS, TOKEN_WIDTH),
                ctx[ids, :ECO_WIDTH],
                ctx[ids, ECO_WIDTH:],
                ids % db.S,
                torch.full_like(ids, src),
                meta,
                torch.arange(len(ids), device="cuda"),
            ).flatten(1)
            if pos % 102400 == 0:
                torch.cuda.synchronize()
                status(f"heun{solver.steps}", target=name, rows=pos, seconds=time.perf_counter() - tick)

        def mean(y=y, key=key):
            v = torch.zeros((db.sizes.size, LATENT_DIM), device="cuda", dtype=torch.float64)
            for j in range(0, len(y), 8192):
                v.index_add_(0, key[j : j + 8192], y[j : j + 8192].double())
            return (v / db.n.flatten().clamp_min(1)[:, None]).float()

        shift = mean()
        for j in range(0, len(y), 8192):
            y[j : j + 8192] -= shift[key[j : j + 8192]]
        err = float(mean().abs().max())
        assert err < 1e-5 and torch.isfinite(y).all()
        path = FLOW / (name + ".pt")
        save(
            path,
            dict(
                residual=y.cpu(),
                center_error=err,
                flow=lock["sha256"],
            ),
        )
        files[path.name] = sha(path)
        status(
            "residual_cached",
            target=name,
            seconds=time.perf_counter() - tick,
            error=err,
        )
    write(FLOW / "cache.json", dict(files=files, flow=lock["sha256"], steps=HEUN_STEPS))


def main():
    setup()
    status("verify_shared_ae")
    files = verify()
    source = read(CACHE / "development.json")
    for p in (
        ROOT / "flow.py",
        ROOT / "models.py",
        ROOT / "data.py",
        ROOT / "utils.py",
    ):
        files[rel(p)] = sha(p)
    db = Data()
    spec = dict(
        **db.flow_plan().protocol(),
        ae=sha(WEIGHTS / "ae.pt"),
        pack=source["id"],
        files=files,
        seed=42,
        selection="min donor-balanced bidirectional EMA FM every 2500 steps",
        heun=HEUN_STEPS,
        center_head=False,
    )
    protocol = FLOW / "protocol.json"
    if protocol.exists():
        assert read(protocol) == spec
    else:
        write(protocol, spec)
    version = sha(protocol)
    if not (FLOW / "pilot.json").exists():
        run(db, version, True)
        gc.collect()
        torch.cuda.empty_cache()
    if not (FLOW / "locked.json").exists():
        run(db, version)
        gc.collect()
        torch.cuda.empty_cache()
    if not (FLOW / "cache.json").exists():
        endpoints(db)


if __name__ == "__main__":
    main()

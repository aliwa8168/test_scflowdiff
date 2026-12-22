"""Stage 1. Shared AE fitted on training cells and selected by joint validation NLL."""

import json
import math
import os
import time

import h5py
import numpy as np
import torch
from scipy import sparse

from .data import Development, setup
from .data import save as save_state
from .models import CELL_BATCH, LATENT_DIM, MODES, SharedQuantitativeAE, observation_kinds
from .utils import (
    AE,
    AE_PLAN,
    PACK,
    WEIGHTS,
    digest,
    manifest,
    read,
    require_pack,
    verify_files,
)
from .utils import write as save_json


class Panel:
    """One modality in logical cell order, excluding all target and clock datasets."""

    def __init__(self, handle, modality):
        meta = json.loads(handle.attrs["manifest"])
        donors = meta["donors"]
        split = np.array([d["split"] for d in donors])
        if set(split) != {"train", "validation"} or len(set(d["id"] for d in donors)) != len(
            donors
        ):
            raise ValueError("Invalid development split")
        donor = handle["donor_index"][:]
        train = (split == "train")[donor]
        self.fit = torch.as_tensor(np.flatnonzero(train), device="cuda")
        self.val = torch.as_tensor(np.flatnonzero(~train), device="cuda")
        self.pack_id = meta["id"]
        self.kind = observation_kinds(meta)[MODES.index(modality)]
        group = handle[modality]
        depth = group["depth"][:]
        if not np.all(np.isfinite(depth) & (depth > 0)):
            raise ValueError("Full-library depths must be positive")
        self.depth = torch.as_tensor(depth, dtype=torch.float32, device="cuda")
        values = group["data"][:]
        if values.min() < 0 or not np.issubdtype(values.dtype, np.integer):
            if not np.all((values >= 0) & (values == np.floor(values))):
                raise ValueError("Expected nonnegative integer counts")
        maximum = values.max()
        dtype = np.uint8 if maximum <= 255 else np.int16 if maximum <= 32767 else np.int32
        shape = tuple(group.attrs["shape"])
        csr = sparse.csr_matrix((values, group["indices"][:], group["indptr"][:]), shape=shape)
        storage = np.arange(len(donor))
        self.width = shape[1]
        # Keep count storage compact on the GPU. Only the active minibatch becomes FP32.
        self.cache = None
        if math.prod(map(int, shape)) * np.dtype(dtype).itemsize < torch.cuda.mem_get_info()[0] - (
            2 << 30
        ):
            self.cache = torch.empty(
                shape,
                device="cuda",
                dtype=torch.from_numpy(np.empty(0, dtype=dtype)).dtype,
            )
        sums = np.zeros(self.width, np.float64)
        for start in range(0, len(donor), 512):
            end = min(start + 512, len(donor))
            block = csr[storage[start:end]]
            sums += np.asarray(block[train[start:end]].sum(axis=0, dtype=np.float64)).ravel()
            if self.cache is not None:
                self.cache[start:end].copy_(torch.from_numpy(block.astype(dtype).toarray()))
        self.initial = sums / (train.sum() if self.kind == "binary" else depth[train].sum(dtype=np.float64))
        self.cpu = (csr, storage) if self.cache is None else None

    def batch(self, rows):
        if self.cache is None:
            csr, storage = self.cpu
            counts = torch.from_numpy(csr[storage[rows.cpu().numpy()]].toarray()).cuda()
        else:
            counts = self.cache[rows]
        return counts.float(), self.depth[rows]


def log_row(path, record):
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record, allow_nan=False) + "\n")
    print(record, flush=True)


def update(model, panels, opt, lr):
    opt.param_groups[0]["lr"] = lr
    opt.zero_grad(set_to_none=True)
    trunk = list(model.encoder.parameters())
    losses = []
    for m, panel in enumerate(panels):
        rows = panel.fit[torch.randint(len(panel.fit), (CELL_BATCH,), device=panel.fit.device)]
        loss = model(m, *panel.batch(rows))
        loss.backward()
        losses.append(loss.detach())
        if m == 0:
            rna = [p.grad for p in trunk]
            for p in trunk:
                p.grad = None
    atac = [p.grad for p in trunk]
    a, b = torch.cat([g.flatten() for g in rna]), torch.cat([g.flatten() for g in atac])
    na, nb = a.norm(), b.norm()
    cosine = torch.dot(a, b) / (na * nb).clamp_min(1e-20)
    torch._foreach_add_(atac, rna)
    grad = torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5, error_if_nonfinite=True)
    opt.step()
    return torch.stack([*losses, na, nb, cosine, grad])


@torch.no_grad()
def validate(model, panels):
    model.eval()
    results = []
    for m, panel in enumerate(panels):
        total = torch.zeros((), device="cuda", dtype=torch.float64)
        for idx in panel.val.split(CELL_BATCH):
            total += model(m, *panel.batch(idx)) * len(idx)
        results.append(total.item() / len(panel.val))
    model.train()
    if not all(map(math.isfinite, results)):
        raise ValueError("Nonfinite validation NLL")
    return dict(rna=results[0], atac=results[1], joint_nll=sum(results))


def train(panels, plan, benchmark):
    torch.manual_seed(42)
    model = SharedQuantitativeAE([p.width for p in panels], [p.kind for p in panels]).cuda()
    for head, panel in zip(model.decoders, panels):
        head.initialize(panel.initial)
    opt = torch.optim.AdamW(
        model.parameters(), lr=5e-4, betas=(0.9, 0.95), weight_decay=1e-4, fused=True
    )
    start = 0
    resume = AE / "resume.pt"
    contract = dict(kinds=[p.kind for p in panels], pack=panels[0].pack_id, seed=42, steps=plan.max_steps, batch_each=CELL_BATCH)
    history = []
    if resume.exists() and not benchmark:
        saved = torch.load(resume, map_location="cpu", weights_only=False)
        if saved["contract"] != contract:
            raise ValueError("AE resume contract mismatch")
        model.load_state_dict(saved["model"])
        opt.load_state_dict(saved["optimizer"])
        torch.cuda.set_rng_state(saved["rng"])
        history, start = saved["history"], saved["step"]
        del saved
    torch.cuda.reset_peak_memory_stats()
    begin = time.perf_counter()
    records = []
    steps = range(1, 121) if benchmark else plan.steps(start, history)
    for step in steps:
        if benchmark and step == 21:
            torch.cuda.synchronize()
            begin = time.perf_counter()
        values = update(model, panels, opt, plan.lr(step, 5e-4, 2e-5))
        if benchmark:
            continue
        records.append(values)
        if step % 500 == 0 or step == 1 or step % plan.interval == 0:
            block = torch.stack(records).cpu().numpy()
            names = ("rna", "atac", "grad_rna", "grad_atac", "cosine", "grad_total")
            log_row(
                AE / "train.jsonl",
                dict(
                    step=step,
                    lr=opt.param_groups[0]["lr"],
                    elapsed=time.perf_counter() - begin,
                    **dict(zip(names, block.mean(0).tolist())),
                ),
            )
            records.clear()
        if step % plan.interval == 0:
            row = dict(step=step, **validate(model, panels))
            improved = plan.observe(history, row)
            print("Validation", row, flush=True)
            if improved:
                save_state(
                    WEIGHTS / "ae.pt",
                    dict(model=model.state_dict(), contract=contract, **row),
                )
            save_state(
                resume,
                dict(
                    model=model.state_dict(),
                    optimizer=opt.state_dict(),
                    contract=contract,
                    rng=torch.cuda.get_rng_state(),
                    history=history,
                    step=step,
                ),
            )
            save_json(AE / "validation.json", history)
    if benchmark:
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - begin
        timing = dict(
            gpu=torch.cuda.get_device_name(),
            steps=100,
            warmup=20,
            ms_per_step=10 * elapsed,
            cells_per_s=2 * CELL_BATCH * 100 / elapsed,
            peak_allocated_mib=torch.cuda.max_memory_allocated() / 2**20,
            peak_reserved_mib=torch.cuda.max_memory_reserved() / 2**20,
            resident=[p.cache is not None for p in panels],
        )
        save_json(AE / "benchmark.json", timing)
        print("Benchmark", timing, flush=True)
        return
    best = min(history, key=lambda r: r["joint_nll"])
    ck = torch.load(WEIGHTS / "ae.pt", map_location="cpu")
    if any(ck[k] != v for k, v in best.items()):
        raise ValueError("Inconsistent best checkpoint")
    save_json(AE / "validation.json", history)
    save_json(
        AE / "locked.json",
        dict(
            best,
            **plan.selection(history),
            contract=contract,
            sha256=digest(WEIGHTS / "ae.pt"),
        ),
    )


def train_stage1(db):
    widths = db.widths
    plan = AE_PLAN
    AE.mkdir(parents=True, exist_ok=True)
    if (AE / "locked.json").exists():
        if read(AE / "locked.json")["contract"]["steps"] != plan.max_steps:
            raise ValueError("Encoder step budget changed")
        return
    save_json(
        AE / "protocol.json",
        dict(
            panel=list(widths), kinds=db.kinds,
            seed=42,
            batch_each=CELL_BATCH,
            **plan.protocol(),
            optimizer="AdamW",
            betas=[0.9, 0.95],
            lr=[0.0005, 0.00002],
            sampling="independent draws with replacement",
            clip=0.5,
            validation="Every 5000 steps, sum of per-entry NLLs, first minimum",
            gradient_columns=[
                "rna_nll",
                "atac_nll",
                "rna_norm",
                "atac_norm",
                "cosine",
                "total_norm",
            ],
        ),
    )
    with h5py.File(PACK, "r") as f:
        panels = [Panel(f, mode) for mode in MODES]
    if tuple(p.width for p in panels) != widths:
        raise ValueError("Panel width mismatch")
    train(panels, plan, True)
    torch.cuda.empty_cache()
    train(panels, plan, False)


def load_shared(widths):
    lock = json.loads((AE / "locked.json").read_text())
    if digest(WEIGHTS / "ae.pt") != lock["sha256"]:
        raise ValueError("Shared AE checksum mismatch")
    ck = torch.load(WEIGHTS / "ae.pt", map_location="cpu")
    if ck["contract"] != lock["contract"] or ck["step"] != lock["step"]:
        raise ValueError("Shared AE lock mismatch")
    model = SharedQuantitativeAE(widths, lock["contract"]["kinds"]).cuda().eval().requires_grad_(False)
    model.load_state_dict(ck["model"])
    return model, lock


def atomic_array(path, data):
    tmp = path.with_suffix(".partial.npy")
    np.save(tmp, data)
    os.replace(tmp, path)


@torch.inference_mode()
def prepare_mode(db, model, m):
    name = MODES[m]
    with h5py.File(PACK, "r") as f:
        panel = Panel(f, name)
    z = torch.empty((len(db.d), LATENT_DIM), device="cuda")
    for start in range(0, len(z), CELL_BATCH):
        end = min(start + CELL_BATCH, len(z))
        c, d = panel.batch(torch.arange(start, end, device="cuda"))
        z[start:end] = model.encode(m, c, d)
    atomic_array(AE / f"{name}_latent.npy", z.cpu().numpy())
    train = panel.fit
    mu = sum(z[idx].sum(0, dtype=torch.float64) for idx in train.split(4096)) / len(train)
    rms = (
        sum((z[idx] - mu).square().sum() for idx in train.split(4096)) / (len(train) * LATENT_DIM)
    ).sqrt()
    if not 0 < rms.item() < float("inf"):
        raise ValueError("Invalid latent scale")
    return dict(mean=mu.float().cpu(), rms=rms.float().cpu())


def main():
    setup()
    WEIGHTS.mkdir(exist_ok=True)
    key = require_pack()
    db = Development()
    train_stage1(db)
    model, lock = load_shared(db.widths)
    if lock["contract"]["pack"] != key:
        raise ValueError("Different training inputs")
    dest = AE / "references.json"
    if dest.exists():
        ref = read(dest)
        if ref["pack"] != key or ref["sha256"] != lock["sha256"]:
            raise ValueError("Encoder cache mismatch")
        verify_files(ref["files"])
        return
    stats = [prepare_mode(db, model, m) for m in range(len(MODES))]
    save_state(AE / "stats.pt", stats)
    paths = [PACK, WEIGHTS / "ae.pt", AE / "stats.pt", AE / "locked.json"]
    paths.extend(AE / f"{m}_latent.npy" for m in MODES)
    save_json(dest, dict(pack=key, sha256=lock["sha256"], files=manifest(paths)))
    print("Encoder locked", lock["step"], flush=True)


if __name__ == "__main__":
    main()

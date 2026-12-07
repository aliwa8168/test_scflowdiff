"""A single donor-held-out training pass for quantitative scFlowDiff."""

from copy import deepcopy
from dataclasses import asdict, dataclass
from pathlib import Path
import hashlib
import json
import os
from tempfile import TemporaryDirectory
import time

import numpy as np
import torch
from torch.nn import functional as F

from scflowdiff.core.nnets import MultimodalDiT, update_ema_model
from scflowdiff.core.quantitative import QuantitativeAE, aggregate_rates, use_sdpa
from scflowdiff.core.scheme1_data import MODALITIES, PackedCima
from scflowdiff.inference.translation import integrate_latent


@dataclass(frozen=True)
class Settings:
    seed: int = 42
    batch_size: int = 32
    flow_batch_size: int = 128
    preload_counts: bool = True
    cache_batch_size: int = 64
    ae_steps: int = 30000
    ae_validate_every: int = 5000
    m1a_steps: int = 20000
    m1b_steps: int = 10000
    ae_lr: float = 2e-4
    flow_lr: float = 2e-4
    grad_clip: float = 1.0
    ema_decay: float = 0.999
    pb_every: int = 4
    pb_groups_per_direction: int = 2
    pb_cells: int = 8
    pb_steps: int = 4
    pb_weight: float = 0.25
    min_cells: int = 20
    eval_cells: int = 256
    eval_steps: int = 50
    log_every: int = 100
    bf16: bool = True
    sdpa: bool = True

    def __post_init__(self):
        positive = (
            self.batch_size,
            self.flow_batch_size,
            self.pb_groups_per_direction,
            self.cache_batch_size,
            self.ae_steps,
            self.ae_validate_every,
            self.m1a_steps,
            self.m1b_steps,
            self.pb_every,
            self.pb_cells,
            self.pb_steps,
            self.min_cells,
            self.eval_cells,
            self.eval_steps,
            self.log_every,
            self.ae_lr,
            self.flow_lr,
            self.grad_clip,
            self.pb_weight,
        )
        if any(not np.isfinite(x) or x <= 0 for x in positive):
            raise ValueError("Scheme 1 counts, budgets and hyperparameters must be positive")
        if not 0 < self.ema_decay < 1:
            raise ValueError("ema_decay must lie between zero and one")
        if self.m1b_steps < self.pb_every:
            raise ValueError("M1b must have at least one pseudobulk update")


def _amp(device, settings):
    return torch.autocast(
        device.type, dtype=torch.bfloat16, enabled=settings.bf16 and device.type == "cuda"
    )


def _batch_rows(rows, batch_size, rng=None):
    ordered = rows if rng is None else rng.permutation(rows)
    for start in range(0, len(ordered), batch_size):
        yield ordered[start : start + batch_size]


def _training_batches(rows, batch_size, rng):
    if len(rows) == 0:
        raise ValueError("No training cells available")
    while True:
        yield from _batch_rows(rows, batch_size, rng)


def _tensor(values, device):
    return torch.as_tensor(values, device=device)


def _counts_batch(data, rows, device):
    counts = {m: _tensor(data.read(m, rows), device) for m in MODALITIES}
    depth = {m: _tensor(data.depth[m][rows].astype(np.float32), device) for m in MODALITIES}
    return counts, depth


def _log(file, **record):
    line = json.dumps(record, allow_nan=False)
    with file.open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")
    print(line, flush=True)


def _memory(device):
    if device.type == "cuda":
        return {
            "peak_allocated_mib": torch.cuda.max_memory_allocated(device) / 2**20,
            "peak_reserved_mib": torch.cuda.max_memory_reserved(device) / 2**20,
        }
    return {}


def _save(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as temporary:
        target = Path(temporary) / path.name
        torch.save(payload, target)
        os.replace(target, path)


def _checkpoint(path, data, device):
    result = torch.load(path, map_location=device, weights_only=True)
    if result.get("pack_id") != data.meta["id"]:
        raise ValueError(f"Checkpoint {path} belongs to a different development pack")
    return result


def _ae(data, settings, device):
    return QuantitativeAE(*(len(data.meta["axes"][m]) for m in MODALITIES), sdpa=settings.sdpa).to(
        device
    )


def load_ae(data, settings, device, path):
    model = _ae(data, settings, device)
    model.load_state_dict(_checkpoint(path, data, device)["weights"])
    return model.eval().requires_grad_(False)


def train_ae(pack, output, settings, device):
    output = Path(output) / "stage1"
    output.mkdir(parents=True, exist_ok=True)
    if (output / "complete.json").exists():
        raise FileExistsError(f"Stage 1 already complete: {output}")
    rng = np.random.default_rng(settings.seed)
    torch.manual_seed(settings.seed)
    with PackedCima(pack, preload=settings.preload_counts) as data:
        model = _ae(data, settings, device)
        for m in MODALITIES:
            getattr(model, f"{m}_decoder_head").initialize_rates(data.handle[m]["train_rate"][:])
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=settings.ae_lr, weight_decay=1e-4, betas=(0.9, 0.95)
        )
        fit_rows = np.flatnonzero(data.training[data.donor])
        val_rows = np.flatnonzero(~data.training[data.donor])
        if not len(val_rows):
            raise ValueError("No validation rows")
        batch_iter = _training_batches(fit_rows, settings.batch_size, rng)
        best = float("inf")
        validation_steps = range(
            settings.ae_validate_every, settings.ae_steps + 1, settings.ae_validate_every
        )
        log = output / "metrics.jsonl"
        started = time.perf_counter()
        for step in range(1, settings.ae_steps + 1):
            model.train()
            rows = next(batch_iter)
            counts, depths = _counts_batch(data, rows, device)
            optimizer.zero_grad(set_to_none=True)
            with _amp(device, settings):
                loss, components, mass = model.reconstruction_loss(
                    counts, depths, mask_modalities=True
                )
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(), settings.grad_clip, error_if_nonfinite=True
            )
            optimizer.step()
            if step == 1 or step % settings.log_every == 0:
                _log(
                    log,
                    step=step,
                    train_nll=float(loss.detach()),
                    gradient_norm=float(norm),
                    train_rna_nll=float(components["rna"].detach()),
                    train_atac_nll=float(components["atac"].detach()),
                    elapsed_seconds=time.perf_counter() - started,
                    **_memory(device),
                )
            if step not in validation_steps and step != settings.ae_steps:
                continue
            model.eval()
            totals = {m: 0.0 for m in MODALITIES}
            mass_totals = dict(totals)
            with torch.no_grad(), _amp(device, settings):
                for rows in _batch_rows(val_rows, settings.batch_size):
                    _, nll, mass = model.reconstruction_loss(*_counts_batch(data, rows, device))
                    for m in MODALITIES:
                        totals[m] += float(nll[m]) * len(rows)
                        mass_totals[m] += float(mass[m]) * len(rows)
            validation = sum(totals.values()) / (2 * len(val_rows))
            _log(
                log,
                step=step,
                validation_nll=validation,
                validation_modality_nll={m: value / len(val_rows) for m, value in totals.items()},
                subset_mass_mae={m: value / len(val_rows) for m, value in mass_totals.items()},
            )
            if validation < best:
                best = validation
                _save(
                    output / "best.ckpt",
                    {
                        "weights": model.state_dict(),
                        "pack_id": data.meta["id"],
                        "step": step,
                        "validation_nll": best,
                        "settings": asdict(settings),
                    },
                )
        (output / "complete.json").write_text(json.dumps({"best_validation_nll": best}) + "\n")


class DonorContext:
    """Frozen source-only, leave-one-cell-out context on one modality."""

    def __init__(self, data, latent, *, standardize=True):
        n_donors, n_states = len(data.donors), len(data.states)
        self.n_states = n_states
        self.latent = latent
        self.sums = np.zeros((n_donors, n_states, 32), dtype=np.float64)
        self.counts = np.zeros((n_donors, n_states), dtype=np.int64)
        for (donor, state), rows in data.groups.items():
            self.sums[donor, state] = np.asarray(latent[rows]).mean(1).sum(0, dtype=np.float64)
            self.counts[donor, state] = len(rows)
        self.counts_for_clr = self.counts.astype(np.float64) + 0.5
        clr = np.log(self.counts_for_clr)
        self.clr = clr - clr.mean(1, keepdims=True)
        means = self.sums / self.counts[:, :, None].clip(min=1)
        observed = self.counts > 0
        train_present = observed & data.training[:, None]
        self.centers = (means * train_present[:, :, None]).sum(0) / train_present.sum(0)[
            :, None
        ].clip(min=1)
        self.centered_sums = self.sums - self.centers[None] * self.counts[:, :, None]
        self.state_means = self.centered_sums / self.counts[:, :, None].clip(min=1)
        self.global_sums = self.state_means.sum(1)
        self.global_counts = observed.sum(1)
        self.global_means = self.global_sums / self.global_counts[:, None].clip(min=1)
        self.local_scale = self.global_scale = 1.0
        if standardize:
            # Fit scales on donor and donor-state means, the units actually presented to DiT.
            self.local_scale = self.state_means[train_present].std(axis=0).clip(min=1e-3)
            self.global_scale = self.global_means[data.training].std(axis=0).clip(min=1e-3)
        self.donor, self.state, self.sex = data.donor, data.state, data.sex

    @property
    def width(self):
        return 32 + 32 + self.n_states + 2 + 1

    def rows(self, logical_rows):
        donors, states = self.donor[logical_rows], self.state[logical_rows]
        cell = np.asarray(self.latent[logical_rows]).mean(1) - self.centers[states]
        counts = self.counts[donors, states]
        observed = counts > 1
        local = (self.centered_sums[donors, states] - cell) / (counts - 1)[:, None].clip(min=1)
        local[~observed] = 0.0
        overall = self.global_sums[donors] - self.state_means[donors, states] + local
        valid_states = self.global_counts[donors] - (~observed)
        overall /= valid_states[:, None].clip(min=1)
        return self._features(overall, local, donors, observed)

    def full_group(self, donor, states):
        donors = np.full(len(states), donor, dtype=np.int64)
        return self._features(
            self.global_means[donors],
            self.state_means[donors, states],
            donors,
            self.counts[donors, states] > 0,
        )

    def _features(self, overall, local, donors, observed):
        sex = np.eye(2)[self.sex[donors]]
        return np.concatenate(
            (
                overall / self.global_scale,
                local / self.local_scale,
                self.clr[donors],
                sex,
                observed[:, None],
            ),
            axis=1,
        ).astype(np.float32)


def _file_hash(path):
    with open(path, "rb") as handle:
        return (
            hashlib.file_digest(handle, "sha256").hexdigest()
            if hasattr(hashlib, "file_digest")
            else _hash_chunks(handle)
        )


def _hash_chunks(handle):
    digest = hashlib.sha256()
    for part in iter(lambda: handle.read(1 << 20), b""):
        digest.update(part)
    return digest.hexdigest()


def latent_cache(data, ae, path, ae_path, settings, device):
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    provenance = {"id": data.meta["id"], "ae_sha256": _file_hash(ae_path)}
    manifest = path / "manifest.json"
    if manifest.exists():
        if json.loads(manifest.read_text()) != provenance:
            raise ValueError(f"Latent cache provenance mismatch: {path}")
    else:
        with TemporaryDirectory(dir=path) as temporary:
            temporary = Path(temporary)
            with torch.no_grad(), _amp(device, settings):
                for m in MODALITIES:
                    matrix = np.lib.format.open_memmap(
                        temporary / f"{m}.npy",
                        mode="w+",
                        dtype=np.float32,
                        shape=(len(data.donor), 16, 32),
                    )
                    for rows in _batch_rows(np.arange(len(matrix)), settings.cache_batch_size):
                        matrix[rows] = (
                            ae.encode_counts(m, _tensor(data.read(m, rows), device))
                            .float()
                            .cpu()
                            .numpy()
                        )
                    matrix.flush()
                    del matrix
                    os.replace(temporary / f"{m}.npy", path / f"{m}.npy")
            pending = temporary / "manifest.json"
            pending.write_text(json.dumps(provenance) + "\n")
            os.replace(pending, manifest)
    result = {m: np.load(path / f"{m}.npy", mmap_mode="r") for m in MODALITIES}
    if any(matrix.shape != (len(data.donor), 16, 32) for matrix in result.values()):
        raise ValueError("The cache does not match the prepared cells")
    return result


def latent_stats(data, latents, device):
    train_rows = np.flatnonzero(data.training[data.donor])
    result = {}
    for m, latent in latents.items():
        total = np.zeros((16, 32))
        square = np.zeros_like(total)
        for rows in _batch_rows(train_rows, 1024):
            values = np.asarray(latent[rows], dtype=np.float64)
            total += values.sum(0)
            square += (values**2).sum(0)
        mean = total / len(train_rows)
        deviation = np.sqrt(np.maximum(square / len(train_rows) - mean**2, 1e-6))
        result[m] = tuple(_tensor(array.astype(np.float32), device) for array in (mean, deviation))
    return result


def _fit_target_scaler(truth):
    mean = np.zeros(truth.shape[1])
    scale = np.full(truth.shape[1], np.nan)
    median = np.full(truth.shape[1], np.nan)
    for column in range(truth.shape[1]):
        measured = truth[np.isfinite(truth[:, column]), column]
        if measured.size:
            mean[column] = measured.mean()
            median[column] = np.median(measured)
        if measured.size > 1:
            scale[column] = measured.std()
    reliable = np.isfinite(scale) & (scale > 1e-6)
    typical = float(np.median(scale[reliable])) if reliable.any() else 1.0
    floor = max(1e-6, 0.01 * typical)
    scale = np.where(reliable, np.maximum(scale, floor), typical)
    return {"mean": mean, "scale": scale, "median": median, "scale_fitted": reliable}


def target_scalers(data):
    return {
        m: [
            _fit_target_scaler(data.truth[m][data.training & (data.sex == sex)]) for sex in range(2)
        ]
        for m in MODALITIES
    }


def make_flow(data, settings, device, *, directional=True):
    flow = MultimodalDiT(
        n_embed=128,
        n_embed_input=32,
        n_layer=4,
        n_head=4,
        seq_len=16,
        dropout=0.0,
        bias=False,
        norm_layer="layernorm",
        multiple_of=4,
        layernorm_eps=1e-6,
        class_vocab_sizes={"cell_type": len(data.states)},
        cfg_dropout_prob=0.0,
        condition_strategy="joint",
        donor_feature_dim=67 + len(data.states),
        donor_dropout_prob=0.15,
        directional_donor_projection=directional,
    ).to(device)
    use_sdpa(flow, settings.sdpa)
    return flow


def direction_for(source):
    return "rna_to_atac" if source == "rna" else "atac_to_rna"


def _opposite(modality):
    return "atac" if modality == "rna" else "rna"


class TranslationRun:
    def __init__(self, data, output, settings, device, *, legacy=False, train_pb=False):
        self.data, self.settings, self.device = data, settings, device
        ae_path = output / "stage1/best.ckpt"
        self.ae = load_ae(data, settings, device, ae_path)
        self.latents = latent_cache(
            data, self.ae, output / "latent_cache", ae_path, settings, device
        )
        self.ae_hash = _file_hash(ae_path)
        self.stats = latent_stats(data, self.latents, device)
        self.context = {
            m: DonorContext(data, self.latents[m], standardize=not legacy) for m in MODALITIES
        }
        self.scalers = target_scalers(data)
        self.flow = make_flow(data, settings, device, directional=not legacy)
        if train_pb:
            self.train_truth = {m: data.training_targets(m) for m in MODALITIES}
            self.pb_scales = {
                m: _fit_target_scaler(self.train_truth[m][data.training])["scale"]
                for m in MODALITIES
            }

    def latent(self, modality, rows):
        return _tensor(self.latents[modality][rows], self.device)

    def condition(self, modality, rows, replacement=None, *, zero=False):
        condition = {"cell_type": _tensor(self.data.state[rows], self.device)}
        if not zero:
            context = self.context[modality]
            values = (
                context.rows(rows)
                if replacement is None
                else context.full_group(replacement, self.data.state[rows])
            )
            condition["donor"] = _tensor(values, self.device)
        return condition

    def generate(self, source, rows, steps, *, initial=None, replacement=None, zero=False):
        raw = self.latent(source, rows)
        mean, deviation = self.stats[source]
        endpoint = integrate_latent(
            self.flow,
            (raw - mean) / deviation,
            direction_for(source),
            steps=steps,
            condition=self.condition(source, rows, replacement, zero=zero),
            initial_target=initial,
        )
        mean, deviation = self.stats[_opposite(source)]
        return raw, endpoint * deviation + mean

    def read(self, target, donor, state, raw, endpoint, features, *, mask_source=False):
        tokens = _tensor(self.data.tokens(target, features), self.device)
        rate, theta = self.ae.generated_rates(
            target, raw, endpoint, tokens, mask_source=mask_source
        )
        sex = self.data.sex[donor]
        depth, correction = None, 0.0
        if target == "rna":
            depth = self.data.reference_depth[sex, state]
            if sex == 0:
                correction = _tensor(
                    np.asarray(
                        [self.data.specs[target][index]["female_effect"] for index in features],
                        dtype=np.float32,
                    ),
                    self.device,
                )
        return aggregate_rates(target, rate, theta, depth) - correction

    def fm(self, source, rows):
        target = _opposite(source)
        rna, atac = (self.latent(m, rows) for m in MODALITIES)
        scaled = {
            m: (z - self.stats[m][0]) / self.stats[m][1] for m, z in zip(MODALITIES, (rna, atac))
        }
        z = scaled[target]
        timepoint = torch.rand(len(z), device=z.device)
        time_view = timepoint[:, None, None]
        noise = torch.randn_like(z)
        scaled[target] = noise * (1.0 - time_view) + z * time_view
        predicted = self.flow(
            scaled["rna"],
            scaled["atac"],
            timepoint,
            condition=self.condition(source, rows),
            mode=direction_for(source),
        )[MODALITIES.index(target)]
        return F.mse_loss(predicted.float(), z - noise)

    def pb(self, source, group, rng):
        target = _opposite(source)
        donor, state, features = group
        candidates = self.data.groups[(donor, state)]
        rows = rng.choice(candidates, min(len(candidates), self.settings.pb_cells), replace=False)
        raw, endpoint = self.generate(source, rows, self.settings.pb_steps)
        prediction = self.read(target, donor, state, raw, endpoint, features)
        truth = _tensor(self.train_truth[target][donor, features].astype(np.float32), self.device)
        scale = _tensor(
            self.pb_scales[target][features].astype(np.float32),
            self.device,
        )
        return F.huber_loss((prediction.float() - truth) / scale, torch.zeros_like(truth))

    def eligible_groups(self, source):
        target = _opposite(source)
        by_state = {
            state: np.asarray(
                [i for i, spec in enumerate(self.data.specs[target]) if spec["state"] == label],
                dtype=np.int64,
            )
            for state, label in enumerate(self.data.states)
        }
        groups = []
        for (donor, state), rows in self.data.groups.items():
            if len(rows) < self.settings.min_cells or not self.data.training[donor]:
                continue
            features = by_state[state]
            observed = features[np.isfinite(self.train_truth[target][donor, features])]
            if len(observed):
                groups.append((donor, state, observed))
        if not groups:
            raise ValueError(f"No eligible pseudobulk groups for {source}")
        return groups


def _grad_norm(loss, parameters, *, retain=True):
    gradients = torch.autograd.grad(loss, parameters, retain_graph=retain, allow_unused=True)
    available = [g.detach().float().square().sum() for g in gradients if g is not None]
    return float(torch.stack(available).sum().sqrt()) if available else 0.0


def _group_order(n, rng):
    while True:
        yield from rng.permutation(n)


def train_flow(pack, output, settings, device):
    output = Path(output)
    stage = output / "stage2"
    stage.mkdir(exist_ok=True, parents=True)
    if (stage / "m1b.ckpt").exists():
        raise FileExistsError(f"Stage 2 already complete: {stage}")
    rng = np.random.default_rng(settings.seed)
    torch.manual_seed(settings.seed)
    with PackedCima(pack, preload=settings.preload_counts) as data:
        run = TranslationRun(data, output, settings, device, train_pb=True)
        ema = deepcopy(run.flow).eval().requires_grad_(False)
        optimizer = torch.optim.AdamW(run.flow.parameters(), lr=settings.flow_lr, weight_decay=1e-4)
        parameters = tuple(p for p in run.flow.parameters() if p.requires_grad)
        fit_rows = np.flatnonzero(data.training[data.donor])
        batches = {
            m: _training_batches(fit_rows, settings.flow_batch_size, rng) for m in MODALITIES
        }
        eligible = {m: run.eligible_groups(m) for m in MODALITIES}
        orders = {m: _group_order(len(eligible[m]), rng) for m in MODALITIES}
        visits = {m: np.zeros(len(eligible[m]), dtype=np.int64) for m in MODALITIES}
        updates = settings.m1b_steps // settings.pb_every
        run.flow.train()
        log_path = stage / "metrics.jsonl"
        started = time.perf_counter()
        pb_updates = 0
        _log(
            log_path,
            pb_slots_per_direction=updates * settings.pb_groups_per_direction,
            eligible_groups={direction_for(m): len(eligible[m]) for m in MODALITIES},
        )
        for step in range(1, settings.m1a_steps + settings.m1b_steps + 1):
            if step % 2 == 1:
                direction_order = rng.permutation(MODALITIES)
            source = str(direction_order[(step - 1) % 2])
            rows = next(batches[source])
            stage_step = step - settings.m1a_steps
            use_pb = stage_step > 0 and stage_step % settings.pb_every == 0
            optimizer.zero_grad(set_to_none=True)
            with _amp(device, settings):
                fm = run.fm(source, rows)
                loss, record = fm, {"fm_loss": float(fm.detach()), "source": source}
                if use_pb:
                    parts = {}
                    record["pseudobulk"] = {}
                    for m in MODALITIES:
                        selected = [
                            next(orders[m]) for _ in range(settings.pb_groups_per_direction)
                        ]
                        np.add.at(visits[m], selected, 1)
                        groups = [eligible[m][i] for i in selected]
                        parts[m] = torch.stack([run.pb(m, group, rng) for group in groups]).mean()
                        record["pseudobulk"][direction_for(m)] = {
                            "loss": float(parts[m].detach()),
                            "groups": [
                                (data.donors[d]["id"], data.states[c]) for d, c, _ in groups
                            ],
                        }
                    pb = settings.pb_weight * (parts["rna"] + parts["atac"]) / 2.0
                    loss = fm + pb
                    pb_updates += 1
            if use_pb and (pb_updates == 1 or pb_updates % settings.log_every == 0):
                fm_norm, pb_norm = (_grad_norm(value, parameters) for value in (fm, pb))
                norms = {m: _grad_norm(parts[m], parameters) for m in MODALITIES}
                if not all(np.isfinite(x) and x > 0 for x in (pb_norm, *norms.values())):
                    raise RuntimeError(f"Invalid pseudobulk gradient norms: {norms}")
                record.update(
                    fm_grad_norm=fm_norm,
                    weighted_pb_grad_norm=pb_norm,
                    gradient_ratio=pb_norm / fm_norm if fm_norm > 0 else None,
                    direction_grad_norms=norms,
                )
                if any(p.grad is not None for p in run.ae.parameters()):
                    raise RuntimeError("Frozen AE has gradients")
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(
                parameters, settings.grad_clip, error_if_nonfinite=True
            )
            optimizer.step()
            update_ema_model(ema, run.flow, settings.ema_decay)
            if step == 1 or step % settings.log_every == 0 or use_pb and pb_updates == 1:
                _log(
                    log_path,
                    step=step,
                    loss=float(loss.detach()),
                    gradient_norm=float(norm),
                    elapsed_seconds=time.perf_counter() - started,
                    **_memory(device),
                    **record,
                )
            if step in (settings.m1a_steps, settings.m1a_steps + settings.m1b_steps):
                name = "m1a" if step == settings.m1a_steps else "m1b"
                coverage = {
                    direction_for(m): {
                        "eligible": len(v),
                        "visited": int(np.count_nonzero(v)),
                        "min_visits": int(v.min()),
                        "max_visits": int(v.max()),
                    }
                    for m, v in visits.items()
                }
                _log(log_path, step=step, checkpoint=name, pb_coverage=coverage)
                _save(
                    stage / f"{name}.ckpt",
                    {
                        "weights": ema.state_dict(),
                        "weight_kind": "ema",
                        "pb_coverage": coverage,
                        "pack_id": data.meta["id"],
                        "ae_sha256": run.ae_hash,
                        "step": step,
                        "settings": asdict(settings),
                        "pseudobulk_updates": pb_updates,
                    },
                )

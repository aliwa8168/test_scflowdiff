"""Donor-level audit for Scheme 1, before any age labels are opened."""

from itertools import combinations
from pathlib import Path
import json
import time

import numpy as np
import pandas as pd
import torch

from scflowdiff.core.scheme1_data import MODALITIES, PackedCima, SEXES
from scflowdiff.training.scheme1 import TranslationRun, _amp, _checkpoint, direction_for


DECODERS = ("joint", "source_mask")


def _rng(seed, *keys):
    return np.random.default_rng(np.random.SeedSequence([seed, *keys]))


def _predictions(run, source, donor, state, features, raw, endpoint):
    target = "atac" if source == "rna" else "rna"
    return {
        name: run.read(
            target, donor, state, raw, endpoint, features, mask_source=name == "source_mask"
        )
        .cpu()
        .numpy()
        for name in DECODERS
    }


def _comparison_metrics(rows):
    valid = rows.loc[rows["comparable"] & np.isfinite(rows["prediction"])]
    result = {
        "n_target": int(rows["observable"].sum()),
        "n_prediction": len(valid),
        "n_comparable": int(rows["comparable"].sum()),
        "n_donors": int(valid["donor"].nunique()),
    }
    if valid.empty:
        return result
    error = (valid["prediction"] - valid["truth"]).abs()
    standardized = error / valid["scale"]
    result.update(mae=float(error.mean()), standardized_mae=float(standardized.mean()))
    correlations, r2_values, ratios = [], [], []
    for _, part in valid.groupby("feature", sort=False):
        if len(part) < 4:
            continue
        truth = part["truth"].to_numpy()
        prediction = part["prediction"].to_numpy()
        true_sd = truth.std()
        if true_sd <= 1e-12:
            continue
        denominator = ((truth - part["train_mean"].to_numpy()) ** 2).sum()
        if denominator:
            r2_values.append(float(1.0 - ((truth - prediction) ** 2).sum() / denominator))
        ratios.append(float(prediction.std() / true_sd))
        if prediction.std() > 1e-12:
            correlations.append(float(np.corrcoef(truth, prediction)[0, 1]))
    for name, values in (("pcc", correlations), ("r2", r2_values), ("sd_ratio", ratios)):
        result[f"median_{name}"] = float(np.median(values)) if values else None
        result[f"n_features_{name}"] = len(values)
    return result


def _report(frame, donors, min_cells):
    key = ["direction", "sex", "state"]
    eligible = frame.loc[
        frame["observable"] & frame["n_cells"].ge(min_cells), key + ["donor"]
    ].drop_duplicates()
    coverage = (
        eligible.groupby(key)["donor"].nunique() if not eligible.empty else pd.Series(dtype=int)
    )
    by_sex = {
        sex: sum(d["sex"] == sex and d["split"] == "validation" for d in donors) for sex in SEXES
    }
    high = {group for group, n in coverage.items() if n >= 0.8 * by_sex[group[1]]}
    labels = frame[["direction", "sex", "state"]].itertuples(index=False, name=None)
    frame = frame.assign(high_coverage=[item in high for item in labels])
    fields = ["direction", "sex", "condition", "decode", "steps"]
    summaries = []
    for keys, part in frame.groupby(fields, sort=True):
        base = dict(zip(fields, keys))
        for name, selected in (
            ("all", part),
            ("high_coverage", part[part["high_coverage"]]),
            ("CD4_Naïve", part[part["state"].eq("CD4_Naïve")]),
        ):
            summaries.append({**base, "scope": name, **_comparison_metrics(selected)})
    summary = pd.DataFrame(summaries)
    if "standardized_mae" in summary:
        strata = summary.groupby(["condition", "decode", "steps", "scope"])["standardized_mae"]
        pooled = strata.agg(["mean", "count"]).reset_index()
        pooled = pooled.rename(columns={"mean": "standardized_mae", "count": "strata_with_results"})
        pooled.insert(0, "direction", "both")
        pooled.insert(1, "sex", "equal_weight")
        summary = pd.concat([summary, pooled], ignore_index=True)
    state_coverage = pd.DataFrame(
        [
            dict(
                zip(key, group),
                observed_donors=int(n),
                validation_donors=by_sex[group[1]],
                high_coverage=group in high,
            )
            for group, n in coverage.items()
        ],
        columns=key + ["observed_donors", "validation_donors", "high_coverage"],
    )
    return summary, state_coverage


def _swap_summary(swaps):
    columns = ["direction", "sex", "decode", "donor"]
    if swaps.empty:
        return pd.DataFrame(columns=columns + ["mean_delta_mae", "n_replacements"])
    by_replacement = swaps.groupby(columns + ["replacement"], as_index=False)["delta_mae"].mean()
    return by_replacement.groupby(columns, as_index=False).agg(
        mean_delta_mae=("delta_mae", "mean"),
        n_replacements=("replacement", "nunique"),
    )


def _similar_donor_pairs(frame, data, contexts, full_steps):
    lookup = {row["id"]: i for i, row in enumerate(data.donors)}
    selected = frame.loc[
        frame["condition"].eq("correct")
        & frame["steps"].eq(full_steps)
        & frame["observable"]
        & np.isfinite(frame["prediction"])
    ]
    reports = []
    for keys, group in selected.groupby(["direction", "sex", "state", "decode"]):
        direction, sex, state, decoder = keys
        source = "rna" if direction == "rna_to_atac" else "atac"
        composition = contexts[source].counts
        by_donor = {name: part.set_index("feature") for name, part in group.groupby("donor")}
        for left, right in combinations(by_donor, 2):
            a, b = composition[lookup[left]], composition[lookup[right]]
            similarity = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))
            if similarity <= 0.95:
                continue
            joined = by_donor[left][["prediction", "truth"]].join(
                by_donor[right][["prediction", "truth"]], how="inner", lsuffix="_a", rsuffix="_b"
            )
            truth_order = np.sign(joined["truth_a"] - joined["truth_b"])
            prediction_order = np.sign(joined["prediction_a"] - joined["prediction_b"])
            matches = (truth_order == prediction_order) & truth_order.ne(0)
            reports.append(
                {
                    "direction": direction,
                    "sex": sex,
                    "state": state,
                    "decode": decoder,
                    "left": left,
                    "right": right,
                    "cosine": similarity,
                    "n_ordered": int(truth_order.ne(0).sum()),
                    "n_correct": int(matches.sum()),
                }
            )
    return pd.DataFrame(
        reports,
        columns=[
            "direction",
            "sex",
            "state",
            "decode",
            "left",
            "right",
            "cosine",
            "n_ordered",
            "n_correct",
        ],
    )


def _clock_feature_tables(frame, donors, steps, destination):
    keep = frame["condition"].eq("correct") & frame["steps"].eq(steps)
    final = frame.loc[keep | frame["condition"].eq("source_missing")]
    for (direction, sex, decoder), group in final.groupby(["direction", "sex", "decode"]):
        index = [d["id"] for d in donors if d["sex"] == sex and d["split"] == "validation"]
        table = group.pivot(index="donor", columns="feature", values="prediction").reindex(index)
        table.index.name = "sample_id"
        folder = destination / "features" / direction / sex
        folder.mkdir(parents=True, exist_ok=True)
        filename = (
            "predicted_target.parquet"
            if decoder == "joint"
            else "predicted_target_source_mask.parquet"
        )
        table.to_parquet(folder / filename)


@torch.no_grad()
def validate(pack, output, settings, device, checkpoint, *, swap=True):
    output = Path(output)
    destination = output / "validation" / checkpoint
    destination.mkdir(parents=True, exist_ok=True)
    records, swap_records, swap_coverage = [], [], []
    durations = {}
    build_cache = not (output / "latent_cache" / "manifest.json").exists()
    with (
        PackedCima(pack, preload=settings.preload_counts and build_cache) as data,
        _amp(device, settings),
    ):
        oracle = checkpoint == "oracle"
        state = (
            None if oracle else _checkpoint(output / "stage2" / f"{checkpoint}.ckpt", data, device)
        )
        legacy = state is not None and "donor_projection.0.weight" in state["weights"]
        run = TranslationRun(data, output, settings, device, legacy=legacy)
        if not oracle:
            if state["ae_sha256"] != run.ae_hash:
                raise ValueError("Flow checkpoint was fit with a different AE")
            run.flow.load_state_dict(state["weights"])
        run.flow.eval()
        eval_donors = np.flatnonzero(~data.training)
        for index, source in enumerate(MODALITIES):
            target = "atac" if source == "rna" else "rna"
            direction = direction_for(source)
            for donor in eval_donors:
                for ct, label in enumerate(data.states):
                    features = data.features(target, donor, ct)
                    if not len(features):
                        continue
                    rows = data.groups.get((donor, ct), np.empty(0, dtype=np.int64))
                    n_cells = len(rows)
                    truth = data.truth[target][donor, features]
                    scores = run.scalers[target][data.sex[donor]]
                    base = [
                        {
                            "donor": data.donors[donor]["id"],
                            "sex": SEXES[data.sex[donor]],
                            "state": label,
                            "direction": direction,
                            "n_cells": n_cells,
                            "feature": data.specs[target][feature]["feature"],
                            "truth": float(truth[i]),
                            "observable": bool(np.isfinite(truth[i])),
                            "comparable": bool(
                                n_cells >= settings.min_cells
                                and np.isfinite(truth[i])
                                and np.isfinite(scores["median"][feature])
                            ),
                            "scale": float(scores["scale"][feature]),
                            "train_mean": float(scores["mean"][feature]),
                            "scale_fitted": bool(scores["scale_fitted"][feature]),
                        }
                        for i, feature in enumerate(features)
                    ]

                    def store(condition, steps, predictions):
                        for decoder, values in predictions.items():
                            records.extend(
                                {
                                    **row,
                                    "condition": condition,
                                    "steps": steps,
                                    "decode": decoder,
                                    "prediction": float(value),
                                }
                                for row, value in zip(base, values)
                            )

                    if n_cells < settings.min_cells:
                        store(
                            "source_missing",
                            0,
                            {key: np.full(len(features), np.nan) for key in DECODERS},
                        )
                        continue
                    seed = _rng(settings.seed, index, donor, ct)
                    rows = seed.choice(rows, min(n_cells, settings.eval_cells), replace=False)
                    initial = torch.from_numpy(
                        seed.standard_normal((len(rows), 16, 32), dtype=np.float32)
                    ).to(device)
                    if oracle:
                        reads = _predictions(
                            run,
                            source,
                            donor,
                            ct,
                            features,
                            run.latent(source, rows),
                            run.latent(target, rows),
                        )
                        store("oracle", 0, reads)
                    else:
                        full = settings.eval_steps
                        for steps in sorted({settings.pb_steps, full}):
                            if device.type == "cuda":
                                torch.cuda.synchronize(device)
                            start = time.perf_counter()
                            raw, endpoint = run.generate(source, rows, steps, initial=initial)
                            reads = _predictions(run, source, donor, ct, features, raw, endpoint)
                            durations[steps] = (
                                durations.get(steps, 0.0) + time.perf_counter() - start
                            )
                            store("correct", steps, reads)
                            if steps == full:
                                full_reads = reads
                        raw, endpoint = run.generate(source, rows, full, initial=initial, zero=True)
                        store(
                            "zero",
                            full,
                            _predictions(run, source, donor, ct, features, raw, endpoint),
                        )
                        observed = np.isfinite(truth)
                        if swap and observed.any():
                            replacements = [
                                other
                                for other in eval_donors
                                if other != donor
                                and data.sex[other] == data.sex[donor]
                                and len(data.groups.get((other, ct), ())) >= settings.min_cells
                            ]
                            swap_coverage.append(
                                {
                                    "donor": data.donors[donor]["id"],
                                    "sex": SEXES[data.sex[donor]],
                                    "direction": direction,
                                    "state": label,
                                    "n_replacements": len(replacements),
                                }
                            )
                            scale = scores["scale"][features][observed]
                            for other in replacements:
                                raw, endpoint = run.generate(
                                    source, rows, full, initial=initial, replacement=other
                                )
                                other_reads = _predictions(
                                    run, source, donor, ct, features, raw, endpoint
                                )
                                for decoder in DECODERS:
                                    base_error = np.mean(
                                        np.abs(full_reads[decoder][observed] - truth[observed])
                                        / scale
                                    )
                                    other_error = np.mean(
                                        np.abs(other_reads[decoder][observed] - truth[observed])
                                        / scale
                                    )
                                    swap_records.append(
                                        {
                                            "donor": data.donors[donor]["id"],
                                            "replacement": data.donors[other]["id"],
                                            "sex": SEXES[data.sex[donor]],
                                            "direction": direction,
                                            "state": label,
                                            "decode": decoder,
                                            "delta_mae": other_error - base_error,
                                        }
                                    )
                    store("training_median", 0, {"joint": scores["median"][features]})
        frame = pd.DataFrame.from_records(records)
        metrics, coverage = _report(frame, data.donors, settings.min_cells)
        similar = _similar_donor_pairs(frame, data, run.context, settings.eval_steps)
        swaps = pd.DataFrame.from_records(
            swap_records,
            columns=[
                "donor",
                "replacement",
                "sex",
                "direction",
                "state",
                "decode",
                "delta_mae",
            ],
        )
        by_donor = _swap_summary(swaps)
        frame.to_parquet(destination / "predictions.parquet", index=False)
        if not oracle:
            _clock_feature_tables(frame, data.donors, settings.eval_steps, destination)
        metrics.to_csv(destination / "metrics.tsv", sep="\t", index=False)
        coverage.to_csv(destination / "coverage.tsv", sep="\t", index=False)
        swaps.to_parquet(destination / "swap_pairs.parquet", index=False)
        by_donor.to_csv(destination / "swap_by_donor.tsv", sep="\t", index=False)
        pd.DataFrame(
            swap_coverage, columns=["donor", "sex", "direction", "state", "n_replacements"]
        ).to_csv(destination / "swap_coverage.tsv", sep="\t", index=False)
        similar.to_csv(destination / "similar_donor_ordering.tsv", sep="\t", index=False)
        payload = {
            "pack_id": data.meta["id"],
            "checkpoint": checkpoint,
            "weight_kind": "oracle" if oracle else state.get("weight_kind", "raw"),
            "ae_sha256": run.ae_hash,
            "formal_euler_steps": settings.eval_steps,
            "euler_and_readout_seconds": durations,
            "validation_donors": len(eval_donors),
            "metrics": json.loads(metrics.to_json(orient="records")),
            "swap_donor_count": int(by_donor["donor"].nunique()),
        }
        (destination / "complete.json").write_text(json.dumps(payload, indent=2) + "\n")
    return destination


def read_frozen_clock(source_table, target_table, clock, direction, destination):
    """Compose a locked molecular prediction and run an existing Fusion clock."""
    from scflowdiff.downstream.immune_age.clocks.prediction import predict_immune_age
    from scflowdiff.downstream.immune_age.workflow import _predicted_fusion

    source, target = (pd.read_parquet(path) for path in (source_table, target_table))
    if (
        not source.index.is_unique
        or not target.index.is_unique
        or set(source.index) != set(target.index)
    ):
        raise ValueError("Observed and generated tables must have identical unique donor sets")
    fusion = _predicted_fusion(source, target.loc[source.index], direction)
    clock = Path(clock)
    result = predict_immune_age(
        fusion,
        model=clock / "model.joblib",
        feature_table=clock / "selected_features_500.csv",
        medians=clock / "selected_feature_medians.parquet",
    )
    result.to_csv(destination, sep="\t")

"""Source-only candidate construction and Flow endpoint extraction."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch

from scflowdiff.core.cima_inputs import (
    canonical_cell_types,
    canonical_sex,
    read_obs_column,
    read_rna_counts,
)

from .pipeline import _resolve
from .workflow import output_root, weights_root


def _feature_names(group: h5py.Group) -> list[str]:
    key = group["var"].attrs.get("_index", "_index")
    if isinstance(key, bytes):
        key = key.decode()
    return read_obs_column(group["var"], key).astype(str).tolist()


def _source_rows(group, rows, columns):
    """Read CSR rows in disk order and retain full-library totals before column selection."""
    x = group["X"]
    width = int(x.attrs["shape"][1])
    rows = np.asarray(rows, dtype=np.int64)
    if not len(rows):
        return sp.csr_matrix((0, len(columns)), dtype=np.float32), np.empty(0)
    order = np.argsort(rows)
    sorted_rows = rows[order]
    blocks, libraries = [], []
    for selected in np.split(sorted_rows, np.flatnonzero(np.diff(sorted_rows // 1024)) + 1):
        first, last = selected[0], selected[-1]
        ptr = x["indptr"][first : last + 2]
        section = slice(ptr[0], ptr[-1])
        matrix = sp.csr_matrix(
            (x["data"][section], x["indices"][section], ptr - ptr[0]),
            shape=(last - first + 1, width),
        )[selected - first]
        libraries.append(np.asarray(matrix.sum(axis=1, dtype=np.float64)).ravel())
        blocks.append(matrix[:, columns].astype(np.float32))
    restore = np.argsort(order)
    return sp.vstack(blocks, format="csr")[restore], np.concatenate(libraries)[restore]


def _candidate_cell_types(columns: list[str], modality: str) -> set[str]:
    """Return cell types required by the source-candidate feature contract."""
    if modality == "rna":
        return {
            name.split("__", 1)[0]
            for name in columns
            if "__" in name and not name.startswith("Missing__")
        }
    if modality == "atac":
        return {
            name.split("__", 2)[1]
            for name in columns
            if name.startswith("ATAC__") and name.count("__") >= 2
        }
    raise ValueError(f"Unsupported source modality: {modality!r}")


def _source_spec(config: dict[str, Any], root: Path, *, cohort: str | None, modality: str):
    if cohort is None:
        path = _resolve(root, config["dataset_path"])
        group_path = f"mod/{modality}"
        sex_key = "sex_standardized" if modality == "rna" else "sex"
        return path, group_path, "sample_id", "cell_type", sex_key
    spec = config["external_cohorts"][cohort]
    path = _resolve(root, spec["path"])
    return path, "", spec["donor_key"], spec["cell_type_key"], spec["sex_key"]


def build_external_source_candidates(
    config: dict[str, Any], root: Path, *, sex: str, direction: str
) -> Path:
    """Aggregate the observed external modality without reading age or target modality."""
    direction_spec = config["directions"][direction]
    cohort, modality = direction_spec["external_cohort"], direction_spec["source_modality"]
    path, group_path, donor_key, cell_type_key, sex_key = _source_spec(
        config, root, cohort=cohort, modality=modality
    )
    data_root = _resolve(root, config["data_root"]) / sex
    reference = pd.read_parquet(data_root / f"candidates/{modality}_candidates_development.parquet")
    columns = reference.columns.astype(str).tolist()
    candidate_cell_types = _candidate_cell_types(columns, modality)
    with h5py.File(path, "r") as handle:
        group = handle[group_path] if group_path else handle
        donors = read_obs_column(group["obs"], donor_key).astype(str)
        cell_types = canonical_cell_types(read_obs_column(group["obs"], cell_type_key))
        sexes = canonical_sex(read_obs_column(group["obs"], sex_key))
        features = _feature_names(group)
        keep = np.flatnonzero((sexes == sex) & np.isin(cell_types, list(candidate_cell_types)))
        donor_order = pd.unique(donors[sexes == sex]).astype(str).tolist()
        result = pd.DataFrame(
            np.nan, index=pd.Index(donor_order, name="sample_id"), columns=columns
        )
        names = [
            col.split("__", 1 if modality == "rna" else 2)[-1]
            for col in columns
            if not col.startswith("Missing__")
        ]
        selected_features = pd.Index(names).unique()
        indices = pd.Index(features).get_indexer(selected_features)
        if (indices < 0).any():
            raise ValueError(f"Missing {modality} feature: {selected_features[indices < 0][0]}")
        matrix, libraries = _source_rows(group, keep, indices)
        feature_lookup = {name: index for index, name in enumerate(selected_features)}
        present: set[tuple[str, str]] = set()
        grouped = pd.Series(
            np.arange(len(keep)), index=pd.MultiIndex.from_arrays([donors[keep], cell_types[keep]])
        ).groupby(level=[0, 1], sort=False)
        for (donor, cell_type), rows in grouped:
            row_index = rows.to_numpy(dtype=np.int64)
            if len(row_index) < int(config["flow_latent"]["min_cells_per_donor_cell_type"]):
                continue
            present.add((str(donor), str(cell_type)))
            prefix = f"{cell_type}__" if modality == "rna" else f"ATAC__{cell_type}__"
            selected_columns = [name for name in columns if name.startswith(prefix)]
            physical = [name[len(prefix) :] for name in selected_columns]
            physical_index = np.asarray([feature_lookup[name] for name in physical], dtype=np.int64)
            group_matrix = matrix[row_index][:, physical_index]
            sums = np.asarray(group_matrix.sum(axis=0)).ravel().astype(float)
            if modality == "rna":
                values = sums / len(row_index)
            else:
                library = libraries[row_index].sum()
                if library <= 0:
                    raise RuntimeError(f"Non-positive ATAC library: {donor}/{cell_type}")
                values = np.log1p(sums / library * 1_000_000.0)
            result.loc[str(donor), selected_columns] = values
    missing_prefix = "Missing__" if modality == "rna" else "Missing__ATAC__"
    for name in [x for x in columns if x.startswith(missing_prefix)]:
        cell_type = name[len(missing_prefix) :]
        result[name] = [0.0 if (donor, cell_type) in present else 1.0 for donor in donor_order]
    continuous = [name for name in columns if not name.startswith("Missing__")]
    if modality == "rna":
        transform_path = _resolve(root, config["external_cohorts"][cohort]["transform_contract"])
        transform = pd.read_csv(transform_path).set_index("feature").reindex(continuous)
        if transform.isna().any().any() or transform.index.tolist() != continuous:
            raise RuntimeError("External RNA transform does not match candidate feature order")
        if sex == "female":
            result[continuous] = result[continuous].subtract(transform["female_effect"], axis=1)
        result[continuous] = result[continuous].fillna(transform["missing_imputation"])
    else:
        development_medians = reference[continuous].median(axis=0).fillna(0.0)
        result[continuous] = result[continuous].fillna(development_medians)
    destination = (
        output_root(config, root)
        / direction
        / sex
        / "external"
        / cohort
        / f"real_{modality}_candidates.parquet"
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    result.to_parquet(destination)
    return destination


def _select_latent_rows(grouped, modality: str, seed: int, min_cells: int, max_cells: int):
    """Apply the donor-state coverage threshold before sampling the latent cell bag."""
    if max_cells < 1:
        raise ValueError("The latent cell budget must be positive")
    selected: list[int] = []
    for (donor, state), rows in grouped:
        row_values = rows.to_numpy(dtype=np.int64)
        if len(row_values) < min_cells:
            continue
        if len(row_values) > max_cells:
            key = f"{seed}|{modality}|{donor}|{state}".encode()
            group_seed = int.from_bytes(hashlib.sha256(key).digest()[:8], "little")
            row_values = np.random.default_rng(group_seed).choice(
                row_values, max_cells, replace=False
            )
        selected.extend(row_values.tolist())
    return np.asarray(sorted(selected), dtype=np.int64)


@torch.inference_mode()
def extract_flow_latent(
    config: dict[str, Any],
    root: Path,
    *,
    sex: str,
    direction: str,
    cohort: str | None,
    paired_split: str = "development",
) -> Path:
    """Pool generated, denormalized target private latents over cells, preserving token slots."""
    from scflowdiff.inference.translation import (
        denormalize_latent,
        load_latent_stats,
        load_stage1,
        load_stage2,
        normalize_latent,
        translate_latent,
    )
    from scflowdiff.training.stage2 import encode_source_latent

    modality = config["directions"][direction]["source_modality"]
    if paired_split not in {"development", "sealed_test"}:
        raise ValueError("paired_split must be development or sealed_test")
    if cohort is not None and paired_split != "development":
        raise ValueError("paired_split applies only to the paired CIMA dataset")
    path, group_path, donor_key, cell_type_key, sex_key = _source_spec(
        config, root, cohort=cohort, modality=modality
    )
    contract = json.loads(_resolve(root, config["sexes"][sex]["feature_contract"]).read_text())
    allowed = canonical_cell_types(contract["cell_types"]).tolist()
    with h5py.File(path, "r") as handle:
        group = handle[group_path] if group_path else handle
        donors = read_obs_column(group["obs"], donor_key).astype(str)
        cell_types = canonical_cell_types(read_obs_column(group["obs"], cell_type_key))
        sexes = canonical_sex(read_obs_column(group["obs"], sex_key))
        if cohort is None:
            split = pd.read_csv(
                _resolve(root, config["sexes"][sex]["split_csv"]),
                dtype={"sample_id": str},
            )
            if paired_split == "development":
                paired_donors = set(
                    split.loc[~split["benchmark_split"].eq("sealed_test"), "sample_id"]
                )
            else:
                paired_donors = set(
                    split.loc[split["benchmark_split"].eq("sealed_test"), "sample_id"]
                )
            eligible = (sexes == sex) & np.isin(donors, list(paired_donors))
        else:
            eligible = sexes == sex
        eligible &= np.isin(cell_types, allowed)
        grouped = pd.Series(
            np.flatnonzero(eligible),
            index=pd.MultiIndex.from_arrays([donors[eligible], cell_types[eligible]]),
        ).groupby(level=[0, 1], sort=False)
        budget = config["flow_latent"]
        selected = _select_latent_rows(
            grouped,
            modality,
            config["seed"],
            int(budget["min_cells_per_donor_cell_type"]),
            int(budget["max_cells_per_donor_cell_type"]),
        )
        group_sizes = grouped.size()
        ct_to_id = {name: index for index, name in enumerate(allowed)}
        genes = contract[f"{modality}_feature_names"]
        if modality == "rna":
            ids = group["obs/original_cell_id"].asstr()[:][selected]
            source = read_rna_counts(_resolve(root, config["rna_counts_path"]), ids, genes)
        else:
            feature_indices = pd.Index(_feature_names(group)).get_indexer(genes)
            if (feature_indices < 0).any():
                raise ValueError("Source ATAC is missing contracted peaks")
            source, _ = _source_rows(group, selected, feature_indices)
    selected_donors, selected_cell_types = donors[selected], cell_types[selected]

    backbone = weights_root(config, root) / "shared/scflowdiff" / sex
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ae = load_stage1(
        backbone / "stage1/best.ckpt",
        len(contract["rna_feature_names"]),
        len(contract["atac_feature_names"]),
        device,
    )
    stats = load_latent_stats(backbone / "stage2/latent_stats.pt")
    flow = load_stage2(backbone / "stage2/best_ema.ckpt", stats, device)
    generator = torch.Generator(device=device).manual_seed(config["seed"])
    batch_size = int(config["flow_latent"]["batch_size"])
    target_modality = config["directions"][direction]["target_modality"]
    groups = pd.MultiIndex.from_arrays([selected_donors, selected_cell_types])
    if len(groups):
        group_ids, records = pd.factorize(groups, sort=False)
    else:
        group_ids, records = np.empty(0, dtype=np.int64), groups
    counts = np.bincount(group_ids, minlength=len(records))
    latent_shape = tuple(stats[f"{target_modality}_mean"].shape[-2:])
    pooled = np.zeros((len(records), *latent_shape), dtype=np.float64)
    for start in range(0, len(selected), batch_size):
        stop = start + batch_size
        values = torch.as_tensor(source[start:stop].toarray(), dtype=torch.float32, device=device)
        tokens = torch.arange(1, values.shape[1] + 1, device=device).expand(len(values), -1)
        latent = encode_source_latent(ae, modality, values, tokens)
        labels = torch.as_tensor(
            [ct_to_id[x] for x in selected_cell_types[start:stop]], device=device
        )
        endpoint = translate_latent(
            flow,
            normalize_latent(latent, stats, modality),
            direction,
            steps=int(config["flow_latent"]["euler_steps"]),
            condition={"cell_type": labels},
            generator=generator,
        )
        target = denormalize_latent(endpoint, stats, target_modality)
        np.add.at(pooled, group_ids[start:stop], target.float().cpu().numpy())
    pooled /= counts[:, None, None]
    if cohort is not None:
        relative = f"external/{cohort}/flow_latent.npz"
    elif paired_split == "sealed_test":
        relative = "paired/cima78/flow_latent.npz"
    else:
        relative = "features/development_flow_latent.npz"
    destination = output_root(config, root) / direction / sex / relative
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "target_latent": pooled.astype(np.float32),
        "sample_id": np.asarray([x[0] for x in records], dtype=str),
        "selected_rows": selected,
        "row_group": group_ids,
        "direction": direction,
        "ct_id": np.asarray([ct_to_id[x[1]] for x in records], dtype=np.int64),
        "n_cells": np.asarray(counts, dtype=np.int64),
        "n_available": group_sizes.reindex(records).to_numpy(dtype=np.int64),
    }
    np.savez_compressed(destination, **payload)
    return destination

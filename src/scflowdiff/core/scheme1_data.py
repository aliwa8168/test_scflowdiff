"""Portable CSR counts and molecule-only contracts for the fixed CIMA pilot."""

from contextlib import AbstractContextManager
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import uuid

import h5py
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy import sparse

from scflowdiff.core.cima_inputs import _count_rows, canonical_cell_types, check_paired_rows


MODALITIES = ("rna", "atac")
SEXES = ("female", "male")
SPLITS = ("train", "validation")
PACK_VERSION = 2


def _var_names(group):
    var = group["var"]
    return var[var.attrs["_index"]].asstr()[:].tolist()


def _indices(names, subset):
    index = pd.Index(names).get_indexer(subset)
    if (index < 0).any() or len(np.unique(index)) != len(subset):
        raise ValueError("Feature axes disagree or contain duplicate features")
    return index


def _contracts(root):
    features = {modality: set() for modality in MODALITIES}
    specs = {modality: {} for modality in MODALITIES}
    donors = []
    for sex in SEXES:
        folder = root / sex
        contract = json.loads((folder / "feature_contract.json").read_text())
        split = pd.read_csv(
            root / "splits" / f"{sex}_split.csv",
            usecols=["sample_id", "benchmark_split"],
            dtype=str,
        )
        for label in SPLITS:
            donors.extend(
                {"id": name, "sex": sex, "split": label}
                for name in split.loc[split["benchmark_split"].eq(label), "sample_id"]
            )
        for modality in MODALITIES:
            features[modality].update(contract[f"{modality}_feature_names"])
            columns = {"feature", "cell_type", "required_from_model"}
            table = pd.read_csv(
                folder / "targets" / f"target_{modality}_feature_order.csv",
                usecols=lambda name: name in columns,
                dtype=str,
            )
            if "required_from_model" in table:
                table = table[table["required_from_model"].str.lower().eq("true")]
            for name, state in zip(table["feature"], canonical_cell_types(table["cell_type"])):
                spec = specs[modality].setdefault(
                    name, {"feature": name, "state": str(state), "sexes": []}
                )
                if spec["state"] != state:
                    raise ValueError(f"Inconsistent state for {name}")
                spec["sexes"].append(sex)
    if len({item["id"] for item in donors}) != len(donors):
        raise ValueError("Development donor identifiers must be unique")
    for sex, expected in zip(SEXES, ((160, 18), (124, 14))):
        actual = tuple(
            sum(d["sex"] == sex and d["split"] == split for d in donors) for split in SPLITS
        )
        if actual != expected:
            raise ValueError(f"Incorrect fixed {sex} split: {actual}")
    axes = {key: sorted(values) for key, values in features.items()}
    if tuple(map(len, axes.values())) != (2283, 8979):
        raise ValueError("The CIMA union must contain exactly 2283 genes and 8979 peaks")
    result = {}
    for modality, values in specs.items():
        result[modality] = list(values.values())
        lookup = {name: i for i, name in enumerate(axes[modality])}
        for spec in result[modality]:
            spec["token"] = lookup[spec["feature"].rsplit("__", 1)[-1]] + 1
    transform = pd.read_csv(
        root / "rna_external_transform.csv.gz", usecols=["feature", "female_effect"]
    ).set_index("feature")
    for spec in result["rna"]:
        spec["female_effect"] = float(transform.loc[spec["feature"], "female_effect"])
        if not np.isfinite(spec["female_effect"]):
            raise ValueError(f"Invalid female_effect for {spec['feature']}")
    return donors, axes, result


def _draw_groups(groups, limit, rng):
    order = np.argsort(groups, kind="stable")
    boundaries = np.flatnonzero(np.diff(groups[order])) + 1
    picked = np.zeros(len(groups), dtype=bool)
    for group in np.split(order, boundaries):
        if len(group):
            rows = rng.choice(group, min(limit, len(group)), replace=False)
            picked[rows] = True
    return picked


def _source_blocks(matrix, rows, block_rows):
    """Read physical CSR windows sequentially and restore their logical indices."""
    width = int(matrix.attrs["shape"][1])
    order = np.argsort(rows, kind="stable")
    ordered = rows[order]
    boundaries = np.flatnonzero(np.diff(ordered // block_rows)) + 1
    cursor = 0
    for physical in np.split(ordered, boundaries):
        first, last = int(physical[0]), int(physical[-1])
        pointers = matrix["indptr"][first : last + 2].astype(np.int64)
        limits = slice(int(pointers[0]), int(pointers[-1]))
        block = sparse.csr_matrix(
            (matrix["data"][limits], matrix["indices"][limits], pointers - pointers[0]),
            shape=(last - first + 1, width),
        )[physical - first]
        yield order[cursor : cursor + len(physical)], block
        cursor += len(physical)


def _store_modality(
    output,
    modality,
    matrix,
    rows,
    count_columns,
    depth_columns,
    group_ids,
    train,
    sampled,
    n_groups,
    specs,
    block_rows,
):
    group = output.create_group(modality)
    width = len(count_columns)
    group.attrs["shape"] = (len(rows), width)
    indices = group.create_dataset(
        "indices",
        (0,),
        maxshape=(None,),
        dtype="int32",
        chunks=(65536,),
        compression="gzip",
        compression_opts=1,
    )
    counts = group.create_dataset(
        "data",
        (0,),
        maxshape=(None,),
        dtype="int32",
        chunks=(65536,),
        compression="gzip",
        compression_opts=1,
    )
    pointers = np.zeros(len(rows) + 1, dtype=np.int64)
    storage_index = np.empty(len(rows), dtype=np.int64)
    depths = np.empty(len(rows), dtype=np.float64)
    target_tokens = np.unique([s["token"] - 1 for s in specs])
    exact = np.zeros((n_groups, len(target_tokens)), dtype=np.float64)
    alternative = np.zeros_like(exact)
    sampled_sum = np.zeros_like(exact)
    train_sum = np.zeros(width, dtype=np.float64)
    train_depth = 0.0
    depth_sum = np.zeros(n_groups)
    sampled_depth_sum = np.zeros(n_groups)
    even = nonzero = onereads = tworeads = cursor = 0

    for logical, full in _source_blocks(matrix, rows, block_rows):
        if not np.all(
            np.isfinite(full.data) & (full.data >= 0) & (full.data == np.floor(full.data))
        ):
            raise ValueError(f"Non-integer count in {modality}")
        if modality == "atac":
            observed = full.data[full.data > 0]
            nonzero += len(observed)
            even += np.count_nonzero(observed % 2 == 0)
            onereads += np.count_nonzero(observed == 1)
            tworeads += np.count_nonzero(observed == 2)
        before_slice = full if depth_columns is None else full[:, depth_columns]
        depth = np.asarray(before_slice.sum(axis=1, dtype=np.float64)).ravel()
        if not np.all(depth > 0):
            raise ValueError(f"{modality} has a selected cell with nonpositive exposure")
        selected = full[:, count_columns].tocsr()
        selected.sum_duplicates()
        selected.eliminate_zeros()
        if selected.nnz and selected.data.max() > np.iinfo(np.int32).max:
            raise ValueError("A selected count exceeds the portable int32 representation")
        next_cursor = cursor + len(logical)
        old_size = int(pointers[cursor])
        new_size = old_size + selected.nnz
        counts.resize(new_size, axis=0)
        indices.resize(new_size, axis=0)
        counts[old_size:new_size] = selected.data
        indices[old_size:new_size] = selected.indices
        pointers[cursor + 1 : next_cursor + 1] = old_size + selected.indptr[1:]
        storage_index[logical] = np.arange(cursor, next_cursor)
        depths[logical] = depth
        cursor = next_cursor

        target = selected[:, target_tokens].toarray().astype(np.float64)
        ids = group_ids[logical]
        keep = sampled[logical]
        if modality == "rna":
            normalized = np.log1p(target / depth[:, None] * 1e4)
            np.add.at(exact, ids, normalized)
            np.add.at(sampled_sum, ids[keep], normalized[keep])
        else:
            np.add.at(exact, ids, target)
            np.add.at(alternative, ids, target / depth[:, None])
            np.add.at(sampled_sum, ids[keep], target[keep])
            np.add.at(depth_sum, ids, depth)
            np.add.at(sampled_depth_sum, ids[keep], depth[keep])
        train_rows = train[logical]
        if train_rows.any():
            train_sum += np.asarray(selected[train_rows].sum(axis=0, dtype=np.float64)).ravel()
            train_depth += float(depth[train_rows].sum())

    group.create_dataset("indptr", data=pointers)
    group.create_dataset("storage_index", data=storage_index)
    group.create_dataset("depth", data=depths)
    group.create_dataset("train_rate", data=train_sum / train_depth)
    group_sizes = np.bincount(group_ids, minlength=n_groups)
    kept_sizes = np.bincount(group_ids[sampled], minlength=n_groups)
    if modality == "rna":
        exact /= group_sizes[:, None].clip(min=1)
        sampled_sum /= kept_sizes[:, None].clip(min=1)
    else:
        exact = np.log1p(1e6 * exact / depth_sum[:, None].clip(min=1))
        sampled_sum = np.log1p(1e6 * sampled_sum / sampled_depth_sum[:, None].clip(min=1))
        alternative = np.log1p(1e6 * alternative / group_sizes[:, None].clip(min=1))
    return {
        "exact": exact,
        "sampled": sampled_sum,
        "equal_rate": alternative,
        "token_column": {token + 1: i for i, token in enumerate(target_tokens)},
        "nonzero_count": int(nonzero),
        "even_nonzero_count": int(even),
        "ones": int(onereads),
        "twos": int(tworeads),
    }


def _read_rows(group, logical_rows, storage_index, pointers):
    width = int(group.attrs["shape"][1])
    result = np.zeros((len(logical_rows), width), dtype=np.float32)
    for position, row in enumerate(storage_index[logical_rows]):
        extent = slice(int(pointers[row]), int(pointers[row + 1]))
        result[position, group["indices"][extent]] = group["data"][extent]
    return result


def _reference_depth(depths, donor, state, donors, n_states):
    train = np.asarray([d["split"] == "train" for d in donors])[donor]
    sex = np.asarray([SEXES.index(d["sex"]) for d in donors])[donor]
    reference = np.full((len(SEXES), n_states), float(np.median(depths[train])))
    for index in range(len(SEXES)):
        for ct in range(n_states):
            measured = depths[train & (state == ct) & (sex == index)]
            if len(measured) >= 20:
                reference[index, ct] = np.median(measured)
    return reference


def _rna_fixed_depth(group, donor, state, group_ids, donors, n_states, target_tokens, block_rows):
    """Isolate the effect of replacing observed exposure with a training reference."""
    depths = group["depth"][:]
    reference = _reference_depth(depths, donor, state, donors, n_states)
    storage = group["storage_index"][:]
    inverse = np.argsort(storage)
    pointers = group["indptr"][:]
    sex = np.asarray([SEXES.index(d["sex"]) for d in donors])[donor]
    averages = np.zeros((len(donors) * n_states, len(target_tokens)), dtype=np.float64)
    for start in range(0, len(inverse), block_rows):
        logical = inverse[start : start + block_rows]
        stop = start + len(logical)
        section = slice(int(pointers[start]), int(pointers[stop]))
        matrix = sparse.csr_matrix(
            (
                group["data"][section],
                group["indices"][section],
                pointers[start : stop + 1] - section.start,
            ),
            shape=(len(logical), int(group.attrs["shape"][1])),
        )
        values = matrix[:, target_tokens].toarray().astype(np.float64)
        values = np.log1p(values * 1e4 / reference[sex[logical], state[logical], None])
        np.add.at(averages, group_ids[logical], values)
    sizes = np.bincount(group_ids, minlength=len(averages))
    return averages / sizes[:, None].clip(min=1), reference


def _training_targets(donors, states, specs, sizes, summaries, min_cells=20):
    """Molecular union on observed training groups; validation rows stay missing."""
    table = np.full((len(donors), len(specs)), np.nan)
    train = np.asarray([d["split"] == "train" for d in donors])
    female = np.asarray([d["sex"] == "female" for d in donors])
    for j, spec in enumerate(specs):
        state = states.index(spec["state"])
        groups = np.arange(len(donors)) * len(states) + state
        use = train & (sizes[groups] >= min_cells)
        column = summaries["token_column"][spec["token"]]
        table[use, j] = summaries["exact"][groups[use], column] - (
            female[use] * spec.get("female_effect", 0.0)
        )
    return table


def _audit_union_overlap(root, donors, modality, specs, truth):
    """Cross-check opposite-panel training targets wherever a candidate column exists."""
    reports = {}
    for sex in SEXES:
        path = root / sex / "candidates" / f"{modality}_candidates_development.parquet"
        names = set(pq.read_schema(path).names)
        indices = [
            j
            for j, spec in enumerate(specs)
            if sex not in spec["sexes"] and spec["feature"] in names
        ]
        donor_ids = [i for i, d in enumerate(donors) if d["sex"] == sex and d["split"] == "train"]
        columns = [specs[j]["feature"] for j in indices]
        prefix = "Missing__" if modality == "rna" else "Missing__ATAC__"
        masks = [prefix + specs[j]["state"] for j in indices]
        n, maximum = 0, 0.0
        if columns:
            frame = pd.read_parquet(path, columns=columns + sorted(set(masks)))
            frame.index = frame.index.astype(str)
            frame = frame.loc[[donors[i]["id"] for i in donor_ids]]
            recorded = frame[columns].to_numpy(dtype=float)
            recomputed = truth[np.ix_(donor_ids, indices)]
            observed = (
                np.isfinite(recorded) & np.isfinite(recomputed) & frame[masks].eq(0).to_numpy()
            )
            n = int(observed.sum())
            if n:
                maximum = float(np.abs(recorded[observed] - recomputed[observed]).max())
        reports[sex] = {
            "candidate_columns": len(columns),
            "compared_values": n,
            "max_absolute_error": maximum if n else None,
        }
    return reports


def _audit_targets(root, donors, states, modality, specs, groups, summaries):
    state_index = {state: i for i, state in enumerate(states)}
    truth = np.full((len(donors), len(specs)), np.nan, dtype=np.float64)
    rows = []
    for sex in SEXES:
        selected = [i for i, donor in enumerate(donors) if donor["sex"] == sex]
        needed = [spec for spec in specs if sex in spec["sexes"]]
        prefix = "Missing__" if modality == "rna" else "Missing__ATAC__"
        columns = [s["feature"] for s in needed] + sorted({prefix + s["state"] for s in needed})
        candidate = pd.read_parquet(
            root / sex / "candidates" / f"{modality}_candidates_development.parquet",
            columns=columns,
        )
        candidate.index = candidate.index.astype(str)
        candidate = candidate.loc[[donors[i]["id"] for i in selected]]
        for index, spec in enumerate(specs):
            if sex not in spec["sexes"]:
                continue
            name, state = spec["feature"], spec["state"]
            group = np.asarray(selected) * len(states) + state_index[state]
            feature = summaries["token_column"][spec["token"]]
            recorded = candidate[name].to_numpy(float)
            observed = np.isfinite(recorded) & candidate[prefix + state].eq(0).to_numpy()
            coverage = groups[group] >= 20
            correction = spec.get("female_effect", 0.0) if sex == "female" else 0.0
            predicted = summaries["exact"][group, feature] - correction
            truth[np.asarray(selected)[observed & coverage], index] = recorded[observed & coverage]
            for i, present in enumerate(observed):
                if present or coverage[i]:
                    entry = {
                        "donor": donors[selected[i]]["id"],
                        "sex": sex,
                        "modality": modality,
                        "feature": name,
                        "state": state,
                        "observed": bool(present),
                        "n_cells": int(groups[group[i]]),
                        "recorded": recorded[i] if present else np.nan,
                        "recomputed": predicted[i],
                        "sampled": summaries["sampled"][group[i], feature] - correction,
                    }
                    alternative = "fixed_depth" if modality == "rna" else "equal_rate"
                    entry[alternative] = summaries[alternative][group[i], feature] - correction
                    rows.append(entry)
    return truth, pd.DataFrame.from_records(rows)


def prepare_cima(paired, raw_rna, contracts, destination, *, block_rows=2048):
    """Export the fixed development donors and reproduce the original candidate scale."""
    destination = Path(destination)
    if destination.exists():
        raise FileExistsError(destination)
    contracts = Path(contracts)
    destination.parent.mkdir(parents=True, exist_ok=True)
    donors, axes, specs = _contracts(contracts)
    donor_index = pd.Index([row["id"] for row in donors])
    with TemporaryDirectory(dir=destination.parent) as temporary:
        output = Path(temporary) / "development.h5"
        with (
            h5py.File(paired, "r") as pair,
            h5py.File(raw_rna, "r") as original,
            h5py.File(output, "w") as out,
        ):
            check_paired_rows(pair)
            paired_rna = pair["mod/rna"]
            paired_atac = pair["mod/atac"]
            obs = paired_rna["obs"]
            from scflowdiff.core.cima_inputs import read_obs_column

            codes = donor_index.get_indexer(read_obs_column(obs, "sample_id").astype(str))
            selected = np.flatnonzero(codes >= 0)
            donor = codes[selected]
            row_states = canonical_cell_types(read_obs_column(obs, "cell_type")[selected])
            states, state = np.unique(row_states, return_inverse=True)
            states = states.tolist()
            if len(states) != 21 or len(np.unique(donor)) != len(donors):
                raise ValueError("The CIMA development pack must contain all donors and 21 states")
            group_ids = donor * len(states) + state
            n_groups = len(donors) * len(states)
            train = np.asarray([item["split"] == "train" for item in donors])[donor]
            sample = _draw_groups(group_ids, 256, np.random.default_rng(42))
            raw_rows = _count_rows(original["obs"], obs["original_cell_id"].asstr()[selected])
            raw_genes = _var_names(original)
            paired_genes = _var_names(paired_rna)
            if len(paired_genes) != 14534 or len(_var_names(paired_atac)) != 338036:
                raise ValueError("Incorrect CIMA full-depth axes")
            out.create_dataset("donor_index", data=donor)
            out.create_dataset("state_index", data=state)
            out.create_dataset("paired_row", data=selected)
            subsets = {
                "rna": (
                    original["layers/counts"],
                    raw_rows,
                    _indices(raw_genes, axes["rna"]),
                    _indices(raw_genes, paired_genes),
                ),
                "atac": (
                    paired_atac["X"],
                    selected,
                    _indices(_var_names(paired_atac), axes["atac"]),
                    None,
                ),
            }
            audit = []
            union_audit = {}
            metadata = {
                "version": PACK_VERSION,
                "id": uuid.uuid4().hex,
                "seed": 42,
                "donors": donors,
                "states": states,
                "axes": axes,
                "targets": specs,
                "depth_axes": {"rna": 14534, "atac": 338036},
                "atac_counts": "original CIMA integer counts",
            }
            for modality in MODALITIES:
                print(f"Preparing {modality}: {len(selected):,} development rows", flush=True)
                summary = _store_modality(
                    out,
                    modality,
                    *subsets[modality],
                    group_ids,
                    train,
                    sample,
                    n_groups,
                    specs[modality],
                    block_rows,
                )
                if modality == "rna":
                    approximation, reference = _rna_fixed_depth(
                        out["rna"],
                        donor,
                        state,
                        group_ids,
                        donors,
                        len(states),
                        np.asarray(list(summary["token_column"])) - 1,
                        block_rows,
                    )
                    summary["fixed_depth"] = approximation
                    out.create_dataset("rna_reference_depth", data=reference)
                else:
                    metadata["atac_count_audit"] = {
                        name: summary[name]
                        for name in ("nonzero_count", "even_nonzero_count", "ones", "twos")
                    }
                sizes = np.bincount(group_ids, minlength=n_groups)
                train_truth = _training_targets(donors, states, specs[modality], sizes, summary)
                union_audit[modality] = _audit_union_overlap(
                    contracts, donors, modality, specs[modality], train_truth
                )
                out.create_dataset(f"train_target_{modality}", data=train_truth)
                truth, table = _audit_targets(
                    contracts,
                    donors,
                    states,
                    modality,
                    specs[modality],
                    sizes,
                    summary,
                )
                table["error"] = (table["recomputed"] - table["recorded"]).abs()
                audit.append(table)
                out.create_dataset(f"target_{modality}", data=truth)
            comparison = pd.concat(audit, ignore_index=True)
            maximum = comparison.groupby("modality")["error"].max().to_dict()
            metadata["audit"] = {
                "max_absolute_error": maximum,
                "opposite_panel_training_checks": union_audit,
                "observed_groups_below_minimum": int(
                    (comparison["observed"] & comparison["n_cells"].lt(20)).sum()
                ),
            }
            metadata["audit"]["pass"] = bool(
                len(maximum) == 2
                and all(np.isfinite(x) and x <= 1e-5 for x in maximum.values())
                and all(
                    stats["max_absolute_error"] <= 1e-5
                    for by_sex in union_audit.values()
                    for stats in by_sex.values()
                    if stats["compared_values"]
                )
                and not metadata["audit"]["observed_groups_below_minimum"]
            )
            out.attrs["manifest"] = json.dumps(metadata)
        audit_path = destination.with_suffix(".audit.parquet")
        if audit_path.exists():
            raise FileExistsError(audit_path)
        report = Path(temporary) / "audit.parquet"
        comparison.to_parquet(report, index=False)
        os.replace(report, audit_path)
        os.replace(output, destination)
    return metadata["audit"]


class PackedCima(AbstractContextManager):
    """Row-batched read-only interface to the portable development pack."""

    def __init__(self, path, *, preload=False):
        self.handle = h5py.File(path, "r", rdcc_nbytes=64 << 20)
        try:
            self.meta = json.loads(self.handle.attrs["manifest"])
            if self.meta["version"] not in (1, PACK_VERSION) or not self.meta["audit"]["pass"]:
                raise ValueError("Development pack version or phase 0 audit failed")
            self.donor = self.handle["donor_index"][:]
            self.state = self.handle["state_index"][:]
            self.donors = self.meta["donors"]
            self.states = self.meta["states"]
            if any(item["split"] not in SPLITS for item in self.donors):
                raise ValueError("The development trainer accepts only train and validation donors")
            self.sex = np.asarray([SEXES.index(d["sex"]) for d in self.donors])
            self.training = np.asarray([d["split"] == "train" for d in self.donors])
            self.depth = {m: self.handle[m]["depth"][:] for m in MODALITIES}
            self.reference_depth = self.handle["rna_reference_depth"][:]
            self.truth = {m: self.handle[f"target_{m}"][:] for m in MODALITIES}
            self.specs = self.meta["targets"]
            self._storage = {m: self.handle[m]["storage_index"][:] for m in MODALITIES}
            self._pointers = {m: self.handle[m]["indptr"][:] for m in MODALITIES}
            self._counts = {}
            if preload:
                for modality in MODALITIES:
                    group = self.handle[modality]
                    self._counts[modality] = sparse.csr_matrix(
                        (group["data"][:], group["indices"][:], self._pointers[modality]),
                        shape=tuple(group.attrs["shape"]),
                    )
            self.groups = {}
            group_keys = self.donor * len(self.states) + self.state
            order = np.argsort(group_keys, kind="stable")
            breaks = np.flatnonzero(np.diff(group_keys[order])) + 1
            for rows in np.split(order, breaks):
                self.groups[(int(self.donor[rows[0]]), int(self.state[rows[0]]))] = rows
        except Exception:
            self.handle.close()
            raise

    def __exit__(self, *exc):
        self.handle.close()
        self._counts.clear()

    def read(self, modality, rows):
        if modality in self._counts:
            selected = self._counts[modality][self._storage[modality][rows]]
            return selected.astype(np.float32).toarray()
        return _read_rows(
            self.handle[modality], rows, self._storage[modality], self._pointers[modality]
        )

    def features(self, modality, donor, state):
        sex, label = SEXES[self.sex[donor]], self.states[state]
        return np.asarray(
            [
                i
                for i, s in enumerate(self.specs[modality])
                if s["state"] == label and sex in s["sexes"]
            ],
            dtype=np.int64,
        )

    def training_targets(self, modality):
        if self.meta["version"] >= 2:
            return self.handle[f"train_target_{modality}"][:]
        # V1 packs retain the original counts and full depths needed to reconstruct
        # the union without opening a sealed cohort or requiring the raw H5MU.
        specs = self.specs[modality]
        result = np.full((len(self.donors), len(specs)), np.nan)
        for (donor, state), rows in self.groups.items():
            if not self.training[donor] or len(rows) < 20:
                continue
            features = [j for j, spec in enumerate(specs) if spec["state"] == self.states[state]]
            if not features:
                continue
            tokens = self.tokens(modality, features) - 1
            if modality in self._counts:
                counts = self._counts[modality][self._storage[modality][rows]][:, tokens].toarray()
            else:
                counts = self.read(modality, rows)[:, tokens]
            depths = self.depth[modality][rows]
            if modality == "atac":
                values = np.log1p(1e6 * counts.sum(axis=0, dtype=np.float64) / depths.sum())
            else:
                values = np.log1p(counts / depths[:, None] * 1e4).mean(axis=0)
                if self.sex[donor] == 0:
                    values -= [specs[j]["female_effect"] for j in features]
            result[donor, features] = values
        return result

    def tokens(self, modality, features):
        return np.asarray([self.specs[modality][i]["token"] for i in features], dtype=np.int64)

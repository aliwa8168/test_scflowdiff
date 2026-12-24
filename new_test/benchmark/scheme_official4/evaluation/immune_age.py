"""Construct measured and generated features for the shared XAge clocks."""
import hashlib
from functools import lru_cache

import h5py
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scpopflow.prepare import text_field
from scpopflow.utils import CLOCK_DATA as ROOT, only_file, require

COMMIT = "abde837be88e2a640dcdf07089366c177d45f79f"


def verify_blob(path, h):
    b = path.read_bytes()
    assert hashlib.sha1(f"blob {len(b)}\0".encode() + b).hexdigest() == h, path
    return path


class Clock:
    def matrix(self, frame):
        assert set(self.cols) <= set(frame.columns) and frame.columns.is_unique
        x = frame[self.cols].astype("d").fillna(self.median).fillna(0.0).to_numpy()
        assert x.shape == (len(frame), len(self.cols)) and np.isfinite(x).all()
        return x

    def predict(self, frame):
        x = self.matrix(frame)
        z = self.z
        y = (x - z["mean"]) / z["scale"] @ z["coef"] + float(z["intercept"])
        beta = z["coef"] / z["scale"]
        np.testing.assert_allclose(
            y,
            x @ beta + (float(z["intercept"]) - z["mean"] @ beta),
            atol=1.0e-9,
            rtol=0,
        )
        return y


def translate_block(meta, n, g, m, cols, rows, names, development, fixed, panel):
    # A single panel per arm; no clock coefficients in the molecular readout.
    transform = (
        pd.read_csv(ROOT / "rna_external_transform.csv.gz").set_index("feature")
        if m == "rna" and g == "female"
        else None
    )
    features = meta["axes"][m]
    x = {}
    size = len(names)
    for c in cols:
        state = meta["states"].index(
            c.split("__")[-1] if c.startswith("Missing__") else c.split("__")[-2]
        )
        miss = n[rows, state] < 20
        if c.startswith("Missing__"):
            x[c] = miss.astype("d")
            continue
        if c in fixed:
            x[c] = np.full(size, float(development[c].median()))
            continue
        k = features.index(c.rsplit("__", 1)[-1])
        y = panel[rows, state, k].astype("d")
        if m == "rna" and g == "female":
            y -= float(transform.loc[c, "female_effect"])
        assert np.isfinite(y[~miss]).all()
        y[miss] = np.nan
        if m == "rna" and miss.any():
            values = development.loc[
                development["Missing__" + meta["states"][state]] == 1, c
            ].unique()
            if len(values) == 1:
                y[miss] = values[0]
            else:
                # Unseen low coverage: leave unknown for official frozen median.
                assert len(values) == 0
        x[c] = y
    return pd.DataFrame(x, index=names)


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


def real_features(mode, names, *, sex, test, git):
    """Use published observed inputs for the paired cohort, raw source cells otherwise."""
    key = f"{sex}/candidates/{mode}_candidates_locked_test.parquet" if test else None
    return _measured(mode, tuple(names), sex, key, git["data"][key] if test else None)


@lru_cache(maxsize=8)
def _measured(mode, donor_ids, sex, key, digest):
    # Shared by directions and models within the same frozen batch.
    names = list(donor_ids)
    if key:
        x = pd.read_parquet(verify_blob(ROOT / key, digest))
        x.index = x.index.astype(str)
        require(
            x.index.is_unique and set(x.index) == set(names),
            "Unexpected clock input donors",
        )
        return x.loc[names]
    modality = mode
    donor_order = names
    reference = pd.read_parquet(
        ROOT / sex / "candidates" / f"{mode}_candidates_development.parquet"
    )
    columns = reference.columns.tolist()
    candidate_cell_types = _candidate_cell_types(columns, mode)
    with h5py.File(only_file(mode)) as group:
        donors = text_field(group["obs"], "sample_id")
        cell_types = np.char.replace(
            text_field(group["obs"], "cell_type_L3" if mode == "rna" else "transfer_L3").astype(
                str
            ),
            " ",
            "_",
        )
        var = group["var"]
        features = var[var.attrs["_index"]].asstr()[:]
        keep = np.flatnonzero(
            np.isin(donors, names) & np.isin(cell_types, list(candidate_cell_types))
        )
        require(set(donors[keep]) == set(names), "Missing observed donor")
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
            np.arange(len(keep)),
            index=pd.MultiIndex.from_arrays([donors[keep], cell_types[keep]]),
        ).groupby(level=[0, 1], sort=False)
        for (donor, cell_type), rows in grouped:
            row_index = rows.to_numpy(dtype=np.int64)
            if len(row_index) < 20:
                continue
            present.add((str(donor), str(cell_type)))
            prefix = f"{cell_type}__" if modality == "rna" else f"ATAC__{cell_type}__"
            selected_columns = [name for name in columns if name.startswith(prefix)]
            physical = [name[len(prefix) :] for name in selected_columns]
            physical_index = np.asarray(
                [feature_lookup[name] for name in physical], dtype=np.int64
            )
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
        transform_path = ROOT / "rna_external_transform.csv.gz"
        transform = pd.read_csv(transform_path).set_index("feature").reindex(continuous)
        if transform.isna().any().any() or transform.index.tolist() != continuous:
            raise RuntimeError("External RNA transform does not match candidate feature order")
        if sex == "female":
            result[continuous] = result[continuous].subtract(transform["female_effect"], axis=1)
        result[continuous] = result[continuous].fillna(transform["missing_imputation"])
    else:
        development_medians = reference[continuous].median(axis=0).fillna(0.0)
        result[continuous] = result[continuous].fillna(development_medians)
    return result

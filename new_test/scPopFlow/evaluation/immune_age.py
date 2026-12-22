"""Post-lock XAge evaluation. No training, checkpoint selection or validation cohorts."""

import hashlib
import json
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scpopflow.prepare import normalize_sex, text_field
from scpopflow.utils import (
    CACHE,
    TEST_KEY,
    MODEL,
    PACK,
    RESOURCES,
    check,
    digest,
    locate,
    only_file,
    read,
    rel,
    require,
    write,
)
from scpopflow.utils import CLOCK_DATA as ROOT

DIRECTIONS = {"rna": "RNA → ATAC", "atac": "ATAC → RNA"}
OFF = RESOURCES / "xage"
COMMIT = "abde837be88e2a640dcdf07089366c177d45f79f"


def verify_blob(path, h):
    b = path.read_bytes()
    assert hashlib.sha1(f"blob {len(b)}\0".encode() + b).hexdigest() == h, path
    return path


class Clock:
    def __init__(self, sex, k):
        with np.load(OFF / "clocks" / sex / k / "model.npz", allow_pickle=False) as z:
            self.z = {k: z[k] for k in z.files}
        self.cols = self.z["features"].tolist()
        self.median = pd.Series(self.z["medians"], index=self.cols)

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
    if test:
        key = f"{sex}/candidates/{mode}_candidates_locked_test.parquet"
        x = pd.read_parquet(verify_blob(ROOT / key, git["data"][key]))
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


def check_missing_flags(generated, source, target):
    """Compare coverage flags for states present in both clock feature sets."""
    prefix, other = "Missing__ATAC__", "Missing__"
    if target == "rna":
        prefix, other = other, prefix
    for column in generated:
        if column.startswith(prefix):
            counterpart = other + column[len(prefix):]
            if counterpart in source:
                np.testing.assert_equal(generated[column].values, source[counterpart].values,
                                        err_msg=f"Coverage mismatch for {column}")


def predict(root, out):
    metrics = read(root / "translation/metric_lock.json")
    check(root / TEST_KEY / "translations.lock.json", metrics["translation"])
    for path, h in metrics["files"].items():
        check(locate(path), h)
    git = read(OFF / "source.json")
    require(git["commit"] == COMMIT, "Unexpected XAge release")
    for k, h in git["files"].items():
        check(OFF / k, h)
    for k, h in git["data"].items():
        if not k.startswith("splits/"):
            verify_blob(ROOT / k, h)
    with h5py.File(PACK) as f:
        meta = json.loads(f.attrs["manifest"])
    n_states = len(meta["states"])
    records = []
    expected = set()
    locks = {}
    for cohort in [TEST_KEY, "only"]:
        test = cohort == TEST_KEY
        for src, m in [("rna", "atac"), ("atac", "rna")]:
            base = CACHE / cohort if test else CACHE / cohort / src
            tt = read(base / "meta.json")
            ids = np.load(base / "d.npy") * n_states + np.load(base / "s.npy")
            N = len(tt["donors"])
            donors = {(cohort, src, donor["id"]) for donor in tt["donors"]}
            require(len(donors) == N > 0, "Missing or duplicate donor in cohort")
            expected.update(donors)
            n = np.bincount(ids, minlength=N * n_states).reshape(-1, n_states)
            folder = root / cohort
            lock = folder / "translations.lock.json"
            locks[rel(lock)] = digest(lock)
            info = read(lock)
            check(folder / "protocol.json", info["protocol"])
            path = folder / MODEL / m
            rec = read(check(path / "locked.json", info["files"][f"{MODEL}/{m}"]))
            require(
                rec["protocol"] == info["protocol"] and rec["target"] == m and rec["arm"] == MODEL,
                "Wrong model, target or protocol",
            )
            panel = np.load(check(path / "panel.npy", rec["files"]["panel.npy"]), mmap_mode="r")
            require(
                tt["states"] == meta["states"]
                and panel.shape == (N, n_states, len(meta["axes"][m])),
                "Incorrect state order or panel shape",
            )
            for g in ["female", "male"]:
                rows = np.array([i for i, d in enumerate(tt["donors"]) if d["sex"] == g])
                if not len(rows):
                    continue
                names = [tt["donors"][i]["id"] for i in rows]

                inputs = dict(sex=g, test=test, git=git)
                real = real_features(src, names, **inputs)
                dev = pd.read_parquet(
                    ROOT / g / "candidates" / f"{m}_candidates_development.parquet"
                )
                order = pd.read_csv(
                    ROOT / g / "targets" / f"target_{m}_feature_order.csv",
                    usecols=lambda c: c in ("feature", "required_from_model"),
                )
                fixed = (
                    set(order.loc[~order.required_from_model, "feature"])
                    if "required_from_model" in order
                    else set()
                )
                fusion = Clock(g, "Fusion")
                mask = np.array(
                    [
                        c.startswith(("ATAC__", "Missing__ATAC__")) == (m == "atac")
                        for c in fusion.cols
                    ]
                )
                target = np.array(fusion.cols)[mask].tolist()
                source = np.array(fusion.cols)[~mask].tolist()
                raw0 = real[source].copy()
                med = pd.DataFrame(
                    np.broadcast_to(fusion.median[target].values, (len(rows), len(target))),
                    columns=target,
                    index=names,
                )
                preds = dict(
                    Unimodal=Clock(g, src.upper()).predict(real),
                    Median=fusion.predict(pd.concat([raw0, med], axis=1)),
                )
                single = Clock(g, m.upper())
                if test:
                    measured = real_features(m, names, **inputs)
                    preds["RealFusion"] = fusion.predict(pd.concat([real, measured], axis=1))
                    preds["RealTarget"] = single.predict(measured)
                columns = list(dict.fromkeys(target + single.cols))
                block = translate_block(meta, n, g, m, columns, rows, names, dev, fixed, panel)
                check_missing_flags(block, real, m)
                preds[MODEL] = fusion.predict(pd.concat([raw0, block[target]], axis=1))
                preds["GeneratedTarget"] = single.predict(block)
                for i, name in enumerate(names):
                    records.append(
                        dict(
                            cohort=cohort,
                            donor=name,
                            sex=g,
                            source=src,
                            **{a: v[i] for a, v in preds.items()},
                        )
                    )
    df = pd.DataFrame(records)
    keys = list(zip(df.cohort, df.source, df.donor))
    require(len(keys) == len(expected) and set(keys) == expected
            and np.isfinite(df[["Unimodal", MODEL, "Median", "GeneratedTarget"]]).all().all(),
            "Missing, duplicate or invalid predictions")
    paired = df[df.cohort == TEST_KEY].set_index(["donor", "sex", "source"])
    for src, tgt in (("rna", "atac"), ("atac", "rna")):
        measured = paired.xs(src, level="source")["RealTarget"].sort_index()
        opposite = paired.xs(tgt, level="source")["Unimodal"].sort_index()
        pd.testing.assert_series_equal(measured, opposite, check_names=False, atol=1e-8, rtol=0)
    predfile = out / "predictions.tsv"
    df.to_csv(predfile, index=False, sep="\t", encoding="utf-8-sig")
    write(
        out / "predictions.lock.json",
        dict(
            translation=locks,
            predictions=digest(predfile),
            clocks=digest(OFF / "source.json"),
            commit=COMMIT,
            script=digest(Path(__file__)),
        ),
    )


def read_tsv(path):
    return pd.read_csv(path, sep="\t", encoding="utf-8-sig", dtype={"donor": str})


def summarize(frame):
    """Compute all comparisons on the identical paired donor set."""
    rows = []
    for (cohort, source), part in frame.groupby(["cohort", "source"], sort=False):
        test = cohort == TEST_KEY
        methods = ["Unimodal", "Median", MODEL] + (["RealFusion"] if test else [])
        if "GeneratedTarget" in part:
            methods += ["GeneratedTarget"] + (["RealTarget"] if test else [])
        require(
            np.isfinite(part[["age", *methods]]).all().all(),
            "Missing age or prediction",
        )
        for sex in ("all", "female", "male"):
            sub = part if sex == "all" else part[part.sex == sex]
            if sub.empty:
                continue
            truth = sub.age.to_numpy(dtype=float)
            for method in methods:
                pred = sub[method].to_numpy(dtype=float)
                diff = pred - truth
                variable = len(sub) > 1 and np.ptp(truth) > 0 and np.ptp(pred) > 0
                rows.append(
                    dict(
                        cohort=cohort,
                        source=source,
                        direction=DIRECTIONS[source],
                        sex=sex,
                        n=len(sub),
                        method=method,
                        mae=np.abs(diff).mean(),
                        rmse=np.sqrt(np.mean(diff**2)),
                        pearson_r=np.corrcoef(truth, pred)[0, 1] if variable else np.nan,
                    )
                )
    return pd.DataFrame(rows)


def score_locked(out):
    lock = read(out / "predictions.lock.json")
    check(out / "predictions.tsv", lock["predictions"])
    git = read(OFF / "source.json")
    require(
        lock["commit"] == git["commit"] == COMMIT
        and lock["clocks"] == digest(OFF / "source.json"),
        "Changed clock",
    )
    keys = ["cohort", "source", "sex", "donor"]
    x = read_tsv(out / "predictions.tsv").set_index(keys, verify_integrity=True)
    labels = []
    for g in ["female", "male"]:
        key = f"splits/{g}_split.csv"
        z = pd.read_csv(
            verify_blob(ROOT / key, git["data"][key]),
            usecols=["sample_id", "benchmark_split", "age_numeric"],
            dtype={"sample_id": str},
        )
        for d in z[z.benchmark_split == "sealed_test"].itertuples():
            for mode in ["rna", "atac"]:
                labels.append((TEST_KEY, mode, g, d.sample_id, float(d.age_numeric)))
    for mode in ["rna", "atac"]:
        with h5py.File(only_file(mode)) as f:
            o = f["obs"]
            ids = text_field(o, "sample_id")
            sex = normalize_sex(text_field(o, "sex_standardized" if mode == "rna" else "sex"))
            ages = o["age_numeric" if mode == "rna" else "age"][:]
            for donor in np.unique(ids):
                take = ids == donor
                (age,) = np.unique(ages[take])
                (g,) = np.unique(sex[take])
                labels.append(("only", mode, str(g), donor, float(age)))
    truth = pd.DataFrame(labels, columns=keys + ["age"]).set_index(keys, verify_integrity=True)
    require(
        x.index.sort_values().equals(truth.index.sort_values()),
        "Prediction/age identity mismatch",
    )
    x = x.join(truth, validate="one_to_one").reset_index()
    scores = summarize(x)
    x.to_csv(out / "individual.tsv", index=False, sep="\t")
    scores.to_csv(out / "summary.tsv", index=False, sep="\t")
    return scores


def run(root):
    out = root / "immune_age"
    out.mkdir(parents=True, exist_ok=True)
    predict(root, out)
    return score_locked(out)

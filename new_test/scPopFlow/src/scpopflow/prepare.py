"""Build donor-disjoint development inputs from CIMA or OpenProblems. Only split IDs, sex and state are used."""

import hashlib
import json
import os

import h5py
import numpy as np
import pandas as pd
from scipy import sparse

from .utils import (
    CACHE,
    CLOCK_DATA,
    PACK,
    PAIRED,
    PANEL,
    OPEN,
    digest,
    read,
    require,
    require_pack,
    write,
)

MODES = ("rna", "atac")


def partitions():
    dev, test = [], []
    for sex in ("female", "male"):
        table = pd.read_csv(
            CLOCK_DATA / "splits" / f"{sex}_split.csv",
            usecols=["sample_id", "benchmark_split"],
            dtype=str,
        )
        for label in ("train", "validation", "sealed_test"):
            for donor in table.loc[table.benchmark_split == label, "sample_id"]:
                row = dict(id=donor, sex=sex)
                if label == "sealed_test":
                    test.append(row)
                else:
                    dev.append(dict(**row, split=label))
        require(
            table.benchmark_split.isin(["train", "validation", "sealed_test"]).all(),
            "Unknown split",
        )
    require(len({x["id"] for x in dev + test}) == len(dev) + len(test), "Duplicate donor")
    require(test and any(x["split"] == "validation" for x in dev), "Missing held-out split")
    return dev, test


def normalize_sex(labels):
    """Map supported source labels to the same two codes at all data boundaries."""
    labels = np.asarray(labels, dtype=str)
    clean = np.char.lower(np.char.strip(labels))
    valid = np.isin(clean, ["female", "male", "f", "m"])
    if not valid.all():
        raise ValueError("Unrecognized sex labels: " + str(np.unique(labels[~valid]).tolist()))
    return np.where(np.isin(clean, ["female", "f"]), "female", "male")


def text_field(obs, name):
    col = obs[name]
    if isinstance(col, h5py.Dataset):
        return col.asstr()[:]
    codes = col["codes"][:]
    require((codes >= 0).all(), "missing " + name)
    labels = col["categories"].asstr()[:]
    if name == "cell_type":
        labels = np.array([k.replace(" ", "_") for k in labels], dtype=object)
    return labels[codes]


def paired_rows(f, donors, states=None):
    a, b = f["mod/rna/obs"], f["mod/atac/obs"]
    names = text_field(a, "sample_id")
    types = text_field(a, "cell_type")
    require(
        np.array_equal(names, text_field(b, "sample_id"))
        and np.array_equal(types, text_field(b, "cell_type")),
        "Different modality groups",
    )
    for i in range(0, len(names), 65536):
        sl = slice(i, i + 65536)
        require(
            np.array_equal(a["pair_id"][sl], b["pair_id"][sl]),
            "Incorrect modality pairing",
        )
    idx = pd.Index([v["id"] for v in donors]).get_indexer(names)
    rows = np.flatnonzero(idx >= 0)
    d = idx[rows].astype("int64")
    if states is None:
        train = np.array([x["split"] == "train" for x in donors])
        states = sorted(set(types[rows[train[d]]]))
    s = pd.Index(states).get_indexer(types[rows]).astype("int64")
    require(
        np.min(s) >= 0 and len(states) > 0 and len(np.unique(d)) == len(donors),
        "Missing donors or states outside the training vocabulary",
    )
    expected = np.array([v["sex"] for v in donors])[d]
    for obs in (a, b):
        code = normalize_sex(text_field(obs, "sex")[rows])
        require(np.array_equal(code, expected), "Sex mismatch")
    return rows, d, s, states


def take_panel(mod, key, rows, axis):
    var = mod["var"]
    names = pd.Index(var[var.attrs["_index"]].asstr()[:])
    x = mod["X"]
    width, panel = len(names), len(axis)
    require(names.is_unique and x.attrs["encoding-type"] == "csr_matrix", "vocabulary")
    require(x.attrs["shape"][1] == width, "matrix shape")
    cols = names.get_indexer(axis)
    require(np.min(cols) >= 0 and np.unique(cols).size == panel, "axis map")
    depth = np.empty(len(rows), dtype="int64")
    ranges = np.r_[0, np.flatnonzero(np.diff(rows) != 1) + 1, len(rows)]
    parts = []
    max_deviation = 0.0
    for start, stop in zip(ranges[:-1], ranges[1:]):
        for i in range(start, stop, 2048):
            end = min(i + 2048, stop)
            ptr = x["indptr"][rows[i] : rows[end - 1] + 2].astype("int64")
            sl = slice(ptr[0], ptr[-1])
            ptr -= ptr[0]
            lens = np.diff(ptr)
            require((lens > 0).all(), "empty row")
            values = x["data"][sl]
            if key == "rna":
                # X=log1p(10000*UMI/D). The minimum positive count is one.
                # Check the integer grid and depth independently for every cell.
                values = np.expm1(values.astype("float64"))
                unit = np.minimum.reduceat(values, ptr[:-1])
                require((unit > 0).all(), "positive RNA unit")
                values /= np.repeat(unit, lens)
                rounded = np.rint(values)
                max_deviation = max(max_deviation, float(np.max(abs(values - rounded))))
                # Float32 log1p can give ~.002 UMI absolute error on counts above 6000.
                require(
                    max_deviation < 0.02 and np.isfinite(values).all(),
                    "RNA count recovery",
                )
                require(
                    np.max(np.abs(values - rounded) / rounded) < 3.0e-6,
                    "RNA relative count error",
                )
                counts = rounded.astype("int32")
            else:
                require(values.dtype.kind in "ui" and values.max() < 2**31, "ATAC counts")
                counts = values.astype("int32")
            depth[i:end] = np.add.reduceat(counts, ptr[:-1], dtype=np.int64)
            if key == "rna":
                require(
                    np.array_equal(depth[i:end], np.rint(10000 / unit)),
                    "RNA depth recovery",
                )
            block = sparse.csr_matrix((counts, x["indices"][sl], ptr), shape=(end - i, width))
            parts.append(block[:, cols])
    mat = sparse.vstack(parts, format="csr")
    mat.sum_duplicates()
    mat.sort_indices()
    require(mat.shape == (len(rows), panel) and mat.dtype == np.int32, "test panel")
    require(
        mat.data.min() >= 0 and np.all(np.asarray(mat.sum(1)).ravel() <= depth),
        "count mass",
    )
    return mat, depth


def _open_column(group, key):
    item = group[key]
    if isinstance(item, h5py.Group):
        codes = item["codes"][:]
        require((codes >= 0).all(), "Missing " + key)
        return item["categories"][:][codes].astype(str)
    return item[:].astype(str)


def open_split(n):
    """Hold out one fifth each for validation and test. Keep two training donors for pairs."""
    require(n >= 4, "Two training donors and two held-out donors required")
    held = max(1, round(n / 5))
    return [n - 2 * held, held, held]


def open_layout(f, seed=42):
    """Split by donor before fitting the state vocabulary or depth references."""
    a, b = [f["mod/" + key + "/obs"] for key in MODES]

    for key in ("_index", "DonorID", "cell_type"):
        require(np.array_equal(_open_column(a, key), _open_column(b, key)), "Unpaired " + key)
    ids = _open_column(a, "DonorID")
    require(len(set(_open_column(a, "_index"))) == len(ids), "Repeated cell")
    types = np.char.replace(_open_column(a, "cell_type"), " ", "_")
    gender = next((k for k in ("DonorGender", "sex", "sex_standardized") if k in a or k in b), None)
    if gender:
        sources = [normalize_sex(_open_column(group, gender)) for group in (a, b) if gender in group]
        sex = sources[0]
        require(np.array_equal(sex, sources[-1]), "Sex mismatch")
    else:
        sex = np.full(len(ids), "unknown")
    donors = sorted(set(ids.tolist()), key=lambda v: (len(v), v))
    n_train, n_valid, n_test = open_split(len(donors))
    order = np.random.default_rng(seed).permutation(len(donors))
    labels = ["train"] * n_train + ["validation"] * n_valid + ["test"] * n_test
    people = []
    for index, label in zip(order, labels):
        key = donors[index]
        (g,) = np.unique(sex[ids == key])
        people.append(dict(id=key, sex=str(g), split=label))
    split = np.asarray([p["split"] for p in people])
    donor = pd.Index([p["id"] for p in people]).get_indexer(ids)
    states = sorted(set(types[split[donor] == "train"].tolist()))
    state = pd.Index(states).get_indexer(types)
    require(state.min() >= 0, "State absent from training")
    axes = {}
    for mode in MODES:
        mod = f["mod/" + mode]
        var = mod["var"]
        names = var[var.attrs["_index"]].asstr()[:].tolist()
        require(len(names) == len(set(names)), "Repeated feature")
        require(tuple(mod["X"].attrs["shape"]) == (len(ids), len(names)), "Axes mismatch")
        axes[mode] = names
    def block(test):
        people_idx = np.flatnonzero((split == "test") == test)
        rows = np.flatnonzero(np.isin(donor, people_idx))
        return [people[i] for i in people_idx], rows, np.searchsorted(people_idx, donor[rows]), state[rows]
    return axes, states, block(False), block(True)


def open_counts(group, key, rows):
    """Raw RNA counts and observed binary peaks from the filtered CSR matrix."""
    h = group["X"]
    require(h.attrs["encoding-type"] == "csr_matrix", "OpenProblems requires CSR")
    indptr = h["indptr"][:]
    blocks = []
    for start in range(0, len(indptr) - 1, 2048):
        stop = min(start + 2048, len(indptr) - 1)
        select = rows[np.searchsorted(rows, start):np.searchsorted(rows, stop)]
        if not len(select):
            continue
        p = indptr[start:stop + 1]
        sl = slice(p[0], p[-1])
        x = sparse.csr_matrix((h["data"][sl], h["indices"][sl], p - p[0]),
                              shape=(stop - start, int(h.attrs["shape"][1])))[select - start]
        x.sum_duplicates()
        x.sort_indices()
        v = x.data
        require(np.isfinite(v).all() and (v >= 0).all() and (v == np.rint(v)).all(), "Invalid counts")
        if key == "atac":
            require((v <= 1).all(), "Expected binary ATAC peaks")
        blocks.append(x.astype(np.uint8 if key == "atac" else np.int32))
    x = sparse.vstack(blocks, format="csr")
    depth = np.asarray(x.sum(axis=1, dtype=np.int64)).ravel()
    require(len(depth) == len(rows) and (depth > 0).all(), "Empty or missing rows")
    return x, depth


def raw_identity():
    if OPEN:
        with h5py.File(PAIRED) as f:
            n = len(np.unique(_open_column(f["mod/rna/obs"], "DonorID")))
        return dict(dataset="openproblem", seed=42, split=open_split(n),
                    paired_size=PAIRED.stat().st_size, paired_mtime=PAIRED.stat().st_mtime_ns)
    return dict(
        panel=digest(PANEL),
        paired_size=PAIRED.stat().st_size,
        paired_mtime=PAIRED.stat().st_mtime_ns,
        split=[digest(CLOCK_DATA / "splits" / f"{g}_split.csv") for g in ("female", "male")],
    )


def main():
    CACHE.mkdir(parents=True, exist_ok=True)
    dest = CACHE / "development.json"
    identity = raw_identity()
    if dest.exists():
        require_pack()
        require(
            read(dest)["inputs"] == identity,
            "Dataset inputs changed. Verify your data and run directory.",
        )
        return
    tmp = PACK.with_suffix(".partial.h5")
    with h5py.File(PAIRED) as f, h5py.File(tmp, "w") as out:
        if OPEN:
            axes, states, (donors, rows, d, s), _ = open_layout(f)
            write(PANEL, axes)
        else:
            donors, test = partitions()
            axes = read(PANEL)
            rows, d, s, states = paired_rows(f, donors)
            require(
                set(text_field(f["mod/rna/obs"], "sample_id")) == {x["id"] for x in donors + test},
                "Unregistered donor",
            )
        for name, v in [("donor_index", d), ("state_index", s), ("paired_row", rows)]:
            out.create_dataset(name, data=v)
        meta = dict(axes=axes, states=states, donors=donors, dataset="openproblem" if OPEN else "cima",
                    kinds=["rate", "binary" if OPEN else "rate"])
        fingerprint = hashlib.sha256(json.dumps(meta, sort_keys=True).encode())
        train = np.array([v["split"] == "train" for v in donors])[d]
        sex = np.array([int(v["sex"] == "male") for v in donors])[d]
        for key in MODES:
            group = f["mod/" + key]
            x, depth = open_counts(group, key, rows) if OPEN else take_panel(group, key, rows, axes[key])
            print(key, x.shape, x.nnz, flush=True)
            h = out.create_group(key)
            h.attrs["shape"] = x.shape
            for name, v in zip(
                ("data", "indices", "indptr", "depth"),
                (x.data, x.indices, x.indptr, depth.astype("d")),
            ):
                h.create_dataset(name, data=v)
                fingerprint.update(np.ascontiguousarray(v))
            if key == "rna":
                ref = np.full((2, len(states)), np.median(depth[train]))
                for g in range(2):
                    for j in range(len(states)):
                        a = depth[train & (s == j) & (sex == g)]
                        if len(a) >= 20:
                            ref[g, j] = np.median(a)
                out.create_dataset("rna_reference_depth", data=ref)
            elif OPEN:
                meta["atac_q"] = None
            else:
                total = odd = 0
                for i in range(0, len(rows), 4096):
                    v = x[i : i + 4096][train[i : i + 4096]].data
                    total += int(v.sum(dtype=np.int64))
                    odd += int(np.count_nonzero(v % 2))
                size = int(train.sum()) * int(x.shape[1])
                meta["atac_q"] = float(-0.5 * np.log1p(-2 * odd / size) / (total / size))
                require(0 < meta["atac_q"] < 1, "Invalid ATAC compound count parameter")
            del x
        for arr in (rows, d, s):
            fingerprint.update(arr)
        meta["id"] = fingerprint.hexdigest()
        out.attrs["manifest"] = json.dumps(meta, ensure_ascii=False)
    os.replace(tmp, PACK)
    write(
        dest,
        dict(inputs=identity, id=meta["id"], panel=digest(PANEL), sha256=digest(PACK)),
    )
    print(
        "Prepared",
        len(rows),
        len(donors),
        "donors. Train cells",
        train.sum(),
        flush=True,
    )


if __name__ == "__main__":
    main()

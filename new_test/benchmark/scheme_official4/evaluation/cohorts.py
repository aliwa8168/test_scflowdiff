"""Prepare the held-out CIMA inputs once for all models."""
import json

import h5py
import numpy as np
import pandas as pd
from scipy.sparse import save_npz
from scpopflow.models import MODES
from scpopflow.prepare import normalize_sex, paired_rows, partitions, take_panel, text_field
from scpopflow.utils import (
    CACHE, PACK, PAIRED, TEST_KEY, digest, only_file, read, require,
    require_pack, verify, write,
)


def inputs():
    """Rebuild evaluation inputs from the released study files, never from predictions."""
    require_pack()
    with h5py.File(PACK) as f:
        meta = json.loads(f.attrs["manifest"])
        devrows = f["paired_row"][:]
    dev, test = partitions()
    require(meta["donors"] == dev, "Changed development split")
    seen = {v["id"] for v in dev + test}
    states = meta["states"]
    for key in (TEST_KEY, "rna", "atac"):
        paired = key == TEST_KEY
        base = CACHE / (TEST_KEY if paired else "only/" + key)
        base.mkdir(exist_ok=True, parents=True)
        path = PAIRED if paired else only_file(key)
        dest = base / "meta.json"
        source = dict(size=path.stat().st_size, mtime=path.stat().st_mtime_ns, pack=meta["id"])
        if dest.exists():
            info = read(dest)
            require(info["source"] == source, "Input files changed")
            for name, h in info["files"].items():
                verify(base / name, h)
            if paired:
                require(info["donors"] == test, "Cached test donors differ from the split")
            else:
                names = {v["id"] for v in info["donors"]}
                require(not seen.intersection(names), "Overlapping cohorts")
                seen.update(names)
            continue
        print("Preparing evaluation inputs", key, flush=True)
        names = []
        with h5py.File(path) as f:
            if paired:
                rows, d, s, _ = paired_rows(f, test, states)
                require(
                    np.array_equal(
                        np.flatnonzero(~np.isin(np.arange(len(devrows) + len(rows)), rows)),
                        devrows,
                    ),
                    "Bad complement",
                )
                donors = test
            else:
                o = f["obs"]
                donor = text_field(o, "sample_id")
                ct = text_field(o, "cell_type_L3" if key == "rna" else "transfer_L3")
                sex = normalize_sex(
                    text_field(o, "sex_standardized" if key == "rna" else "sex").astype(str)
                )
                labels = np.unique(donor)
                require(not seen.intersection(labels), "Overlapping cohorts")
                seen.update(labels)
                donors = []
                for subject in labels:
                    (g,) = np.unique(sex[donor == subject])
                    donors.append(dict(id=str(subject), sex=str(g)))
                d = pd.Index(labels).get_indexer(donor)
                s = pd.Index(states).get_indexer(np.char.replace(ct.astype(str), " ", "_"))
                rows = np.flatnonzero(s >= 0)
                d, s = d[rows], s[rows]
                require(len(np.unique(d)) == len(labels), "No supported states")
            for k, x in (("rows", rows), ("d", d), ("s", s)):
                names.append(k + ".npy")
                np.save(base / names[-1], x)
            for mode in MODES if paired else [key]:
                # Read the complete source rows for depth, then retain the fixed panel.
                group = f["mod/" + mode] if paired else f
                chosen = rows if paired else np.arange(len(donor))
                x, depth = take_panel(group, mode, chosen, meta["axes"][mode])
                if not paired:
                    x, depth = x[rows], depth[rows]
                names.extend([mode + ".npz", mode + "_depth.npy"])
                save_npz(base / names[-2], x, compressed=False)
                np.save(base / names[-1], depth.astype("f"))
                del x
        write(
            dest,
            dict(
                source=source,
                states=states,
                donors=donors,
                cells=len(rows),
                files={k: digest(base / k) for k in names},
            ),
        )

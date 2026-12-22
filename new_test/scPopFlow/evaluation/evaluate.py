"""Evaluate the frozen release on CIMA and the two single-modality cohorts."""

import gc
import json
import os
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import torch
from scipy.sparse import load_npz, save_npz
from scpopflow.inference import Translator
from scpopflow.models import HEUN_STEPS, MODES
from scpopflow.prepare import (
    normalize_sex,
    paired_rows,
    partitions,
    take_panel,
    text_field,
)
from scpopflow.utils import (
    CACHE,
    EVALUATION,
    OPEN,
    MODEL,
    PACK,
    PACKAGE,
    PAIRED,
    TEST_KEY,
    WEIGHTS,
    digest,
    evaluation_complete,
    expire,
    locate,
    only_file,
    read,
    rel,
    require,
    require_pack,
    safe_path,
    verify,
    verify_release,
    write,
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


def infer(root_dir):
    torch.set_num_threads(3)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model = Translator()
    decoder = WEIGHTS / "decoder.pt"
    manifest = read(WEIGHTS / "manifest.json")
    step = manifest["decoder.pt"]["step"]
    pack_sha = read(CACHE / "development.json")["sha256"]
    for cohort in (TEST_KEY, "only"):
        out = root_dir / cohort
        out.mkdir(parents=True, exist_ok=True)
        paired = cohort == TEST_KEY
        files = {rel(PACK): pack_sha} if paired else {}
        parts = []
        for src in (0, 1):
            folder = CACHE / cohort
            if not paired:
                folder = folder / MODES[src]
            p = folder / "meta.json"
            meta = read(p)
            require(
                meta["states"] == model.db.states.tolist() and len(meta["donors"]) > 0,
                "Cohort or states changed",
            )
            for f in [p] + [folder / k for k in meta["files"]]:
                h = digest(p) if f == p else meta["files"][f.name]
                verify(f, h)
                files[rel(f)] = h
            parts.append((folder, meta))
        for p in [
            WEIGHTS / "ae.pt",
            WEIGHTS / "flow.pt",
            decoder,
            PACKAGE / "utils.py",
            WEIGHTS / "preprocess.npz",
            WEIGHTS / "manifest.json",
            Path(__file__),
            *[
                PACKAGE / k
                for k in [
                    "models.py",
                    "losses.py",
                    "inference.py",
                    "bridge.py",
                    "decoder.py",
                ]
            ],
        ]:
            files[rel(p)] = digest(p)
        proto = dict(
            files=files,
            arms=[MODEL],
            steps_heun=HEUN_STEPS,
            pack=read(CACHE / "development.json")["id"],
            cohort=cohort,
            source_only=True,
            step=step,
            flow_step=manifest["flow.pt"]["step"],
        )
        if (out / "protocol.json").exists():
            require(read(out / "protocol.json") == proto, "Prior run differs")
        else:
            write(out / "protocol.json", proto)
        protocol = digest(out / "protocol.json")
        for src, (folder, meta) in enumerate(parts):
            target = MODES[1 - src]
            root = out / MODEL / target
            root.mkdir(parents=True, exist_ok=True)
            if (root / "locked.json").exists():
                rec = read(root / "locked.json")
                require(rec["protocol"] == protocol, "Changed inference protocol")
                for f, h in rec["files"].items():
                    verify(root / f, h)
                continue
            d = np.load(folder / "d.npy")
            s = np.load(folder / "s.npy")
            sex = np.array([int(x["sex"] == "male") for x in meta["donors"]])
            counts = load_npz(folder / (MODES[src] + ".npz"))
            depth = np.load(folder / (MODES[src] + "_depth.npy"))
            dst = None
            if paired:
                dst = np.lib.format.open_memmap(
                    root / "rates.part.npy",
                    mode="w+",
                    dtype="f",
                    shape=(len(d), model.db.widths[1 - src]),
                )
            print(MODEL, cohort, MODES[src], "to", target, len(d), "cells", flush=True)
            panel, mass = model.predict(
                MODES[src],
                counts,
                depth,
                d,
                s,
                sex,
                features=getattr(model.db, MODES[src]),
                destination=dst,
            )
            if paired:
                dst.flush()
                del dst
                os.replace(root / "rates.part.npy", root / "rates.npy")
            np.save(root / "panel.npy", panel)
            hashes = {
                k: digest(root / k)
                for k in (["panel.npy", "rates.npy"] if paired else ["panel.npy"])
            }
            write(
                root / "locked.json",
                dict(
                    arm=MODEL,
                    target=target,
                    protocol=protocol,
                    files=hashes,
                    max_mass=mass,
                    rows=len(d),
                    donors=len(sex),
                ),
            )
            torch.cuda.empty_cache()
        write(
            out / "translations.lock.json",
            dict(
                protocol=protocol,
                files={f"{MODEL}/{m}": digest(out / MODEL / m / "locked.json") for m in MODES},
            ),
        )


def verify_translations(root, *, check_rates):
    """Authenticate both input sets, the frozen model and the exact panels used for age."""
    matrices = {}
    for cohort in (TEST_KEY, "only"):
        folder = root / cohort
        lock = read(folder / "translations.lock.json")
        verify(folder / "protocol.json", lock["protocol"])
        protocol = read(folder / "protocol.json")
        require(
            protocol["arms"] == [MODEL] and protocol["cohort"] == cohort,
            "Wrong release",
        )
        for name, h in protocol["files"].items():
            verify(locate(name), h)
        for mode in MODES:
            path = folder / MODEL / mode
            verify(path / "locked.json", lock["files"][f"{MODEL}/{mode}"])
            rec = read(path / "locked.json")
            require(
                rec["protocol"] == lock["protocol"]
                and rec["target"] == mode
                and rec["arm"] == MODEL,
                "Translation identity mismatch",
            )
            verify(path / "panel.npy", rec["files"]["panel.npy"])
            if cohort == TEST_KEY:
                rates = path / "rates.npy"
                if check_rates:
                    verify(rates, rec["files"]["rates.npy"])
                matrices[rates.relative_to(root).as_posix()] = rec["files"]["rates.npy"]
    return matrices


def report(root, metrics, ages):
    sizes = ages.loc[(ages.cohort == TEST_KEY) & (ages.sex == "all"), "n"].unique()
    require(len(sizes) == 1, "Inconsistent test donor counts")
    lines = [
        "# scPopFlow · CIMA",
        "",
        "## 跨模态翻译",
        "",
        f"{sizes[0]} 名供体。Bulk PCC 和 CT-PCC 在组内均按细胞等权聚合，ATAC 在聚合后取 log1p。MMD²、FD 和 iLISI 取三次计数采样的均值。",
        "",
        "|方向|MMD²|FD|iLISI|Bulk PCC|CT-PCC|",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for r in metrics.itertuples():
        lines.append(
            f"|{r.direction}|{r.mmd2:.6f}|{r.fd:.3f}|{r.ilisi:.3f}|{r.bulk_pcc:.4f}|{r.ct_pcc:.4f}|"
        )
    lines.extend(
        [
            "",
            "## 免疫年龄预测",
            "",
            "单模态补充队列缺少目标模态真值，仅报告年龄。误差单位为岁。",
            "",
            "|队列|方向|人数|方法|MAE|RMSE|Pearson r|",
            "|---|---|---:|---|---:|---:|---:|",
        ]
    )
    for r in ages[ages.sex == "all"].itertuples():
        cohort = f"CIMA{r.n}" if r.cohort == TEST_KEY else r.source.upper() + "-only"
        corr = f"{r.pearson_r:.3f}" if np.isfinite(r.pearson_r) else "—"
        lines.append(f"|{cohort}|{r.direction}|{r.n}|{r.method}|{r.mae:.3f}|{r.rmse:.3f}|{corr}|")
    lines.extend(
        [
            "",
            "Unimodal 为实测源模态。GeneratedTarget 和 RealTarget 分别将生成和实测目标模态单独送入同一目标时钟。scPopFlow 为实测源与生成目标融合。",
            "Median 使用冻结时钟的中位数填补，RealFusion 使用双模态实测值。",
        ]
    )
    (root / "report.md").write_text("\n".join(lines) + "\n", encoding="utf8")


TASK_FILES = (
    "report.md",
    "translation/summary.tsv",
    "translation/distribution.tsv",
    "translation/metric_lock.json",
    "immune_age/predictions.tsv",
    "immune_age/predictions.lock.json",
    "immune_age/individual.tsv",
    "immune_age/summary.tsv",
    f"{TEST_KEY}/translations.lock.json",
    "only/translations.lock.json",
)


def cleanup(root):
    """Retire only registered rates after both tasks have been checked."""
    manifest = root / "report.lock.json"
    files = read(manifest)
    require(set(files) == set(TASK_FILES), "Incomplete evaluation")
    for key, h in files.items():
        verify(safe_path(root, key), h)
    metrics = read(root / "translation/metric_lock.json")
    require(
        metrics["translation"] == files[f"{TEST_KEY}/translations.lock.json"],
        "Wrong test lock",
    )
    for name, h in metrics["files"].items():
        verify(locate(name), h)
    age = read(root / "immune_age/predictions.lock.json")
    require(age["predictions"] == files["immune_age/predictions.tsv"], "Changed predictions")
    for cohort in (TEST_KEY, "only"):
        name = cohort + "/translations.lock.json"
        require(age["translation"][rel(root / name)] == files[name], "Wrong age inputs")
    rates = verify_translations(root, check_rates=False)
    return expire(root, rates, {"report": digest(manifest), "predictions": age["predictions"]})


def main():
    if not __debug__:
        raise RuntimeError("Do not disable evaluation checks with -O")
    if evaluation_complete(EVALUATION):
        return verify_release()
    if OPEN:
        from . import openproblem

        return openproblem.main()
    root = EVALUATION
    if not (root / "report.lock.json").exists():
        from . import translation

        verify_release()
        inputs()
        infer(root)
        gc.collect()
        torch.cuda.empty_cache()
        verify_translations(root, check_rates=True)
        metrics = translation.run(root)
        # No clock access until both translations and their distribution metrics are locked.
        from . import immune_age

        ages = immune_age.run(root)
        report(root, metrics, ages)
        write(
            root / "report.lock.json",
            {name: digest(root / name) for name in TASK_FILES},
        )
    receipt = cleanup(root)
    print(root / "report.md", "released", receipt["bytes_removed"], "bytes")


if __name__ == "__main__":
    main()

"""Offline aggregation. Read the latest complete suite only."""

from pathlib import Path
from plan import PLANS
import json, math, hashlib, csv, subprocess
from dataclasses import asdict
from datetime import datetime

root = Path("output/summary")
base = Path(__file__).resolve().parent


def digest(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def fmt(seconds):
    m = round(seconds / 60, 1)
    if m < 60:
        return f"{m:.1f} 分钟"
    return f"{m / 60:.2f} 小时"


def save_tsv(name, items):
    with (root / name).open("w", encoding="utf-8", newline="") as out:
        w = csv.DictWriter(out, fieldnames=list(items[0]), delimiter="\t")
        w.writeheader()
        w.writerows(items)


def main():
    stages, summary, files = [], [], {}
    train_id = digest(Path("data/train284/meta.json"))
    windows = []
    for name, plan in PLANS.items():
        folder = sorted((Path("output") / name / "throughput").glob("20*"))[-1]
        q = json.loads((folder / "timing.json").read_text())
        assert (
            q["n"] == 562648
            and q["data"] == train_id
            and q["source"] == "train284"
            and q["model"] == name
        )
        assert q["gpu"] == "GPU-a03c9722-3bc7-c1ed-1d99-b492d649caf7"
        assert (
            q["git"]
            == subprocess.check_output(
                ["git", "-C", "model/" + name, "rev-parse", "HEAD"], text=True
            ).strip()
        )
        for k in ("engine.py", "plan.py", "networks.py", "validation.py", "bench.py"):
            source = base / k
            if digest(source) != q["sources"][k]:
                assert k == "networks.py" and name != "JAMIE"
                prior = base / "versions/networks_before_blockmean.py"
                assert digest(prior) == q["sources"][k]
                assert (
                    prior.read_text().replace(
                        "mean=x.mean(0,dtype=torch.float64)",
                        "mean=sum(block.double().sum(0) for block in x.split(8192))/len(x)",
                    )
                    == source.read_text()
                )
                files[str(prior)] = digest(prior)
        assert len(q["stages"]) == len(plan) and sum(s["steps"] for s in q["stages"]) == 500
        assert (folder / "run.log").read_text().rstrip().endswith("PASS " + name + " 500")
        windows.append(
            (
                datetime.strptime(folder.name, "%Y%m%dT%H%M%S").timestamp(),
                (folder / "timing.json").stat().st_mtime,
            )
        )
        for k in ("run.log", "timing.json"):
            files[str(folder / k)] = digest(folder / k)
        details = []
        for s, p in zip(q["stages"], plan):
            assert all(s[k] == v for k, v in asdict(p).items())
            assert s["params_changed"] > 0 and s["timed"] + s["warmup"] == s["bench"]
            assert s["full_steps"] == p.limit(q["n"]) and s["ms"] > 0 and math.isfinite(s["max_loss"])
            blocks = [1000 * elapsed / b for b, elapsed in s["blocks"] if b == 25]
            assert len(blocks) >= 3
            row = dict(
                model=name,
                stage=p.key,
                batch=p.batch,
                bench=s["steps"],
                warmup=s["warmup"],
                timed=s["timed"],
                ms_per_step=s["ms"],
                median_ms=s["median_ms"],
                blocks_min_ms=min(blocks),
                blocks_max_ms=max(blocks),
                steps_per_second=1000 / s["ms"],
                limit_steps=s["full_steps"],
                hours_at_mean=s["ms"] * s["full_steps"] / 3600000,
                hours_at_median=s["median_ms"] * s["full_steps"] / 3600000,
                estimated_validation_s=s["validation_estimate_s"] * p.epochs,
                peak_gib=s["peak_mib"] / 1024,
                phase_prep_s=s["prep_s"],
                other_gpu_processes=len(s["pre"]["others"]),
                run=str(folder),
            )
            stages.append(row)
            details.append(row)
        for budget in ["150k", "300k"] if name == "scDiffusion-X" else ["cap"]:
            parts = details + ([details[-1]] if budget == "300k" else [])
            summary.append(
                dict(
                    model=name,
                    budget=budget,
                    bench_steps=500,
                    total_steps=sum(s["limit_steps"] for s in parts),
                    train_h=sum(s["hours_at_mean"] for s in parts),
                    median_train_h=sum(s["hours_at_median"] for s in parts),
                    proxy_validation_h=sum(s["estimated_validation_s"] for s in parts) / 3600,
                    setup_s=q["load_s"] + q["prepare_model_s"] + sum(s["phase_prep_s"] for s in details),
                    peak_gib=max(s["peak_gib"] for s in details),
                    run=str(folder),
                )
            )
    windows.sort()
    assert all(t[1] <= u[0] + 1 for t, u in zip(windows, windows[1:]))
    save_tsv("throughput500_stages.tsv", stages)
    save_tsv("throughput500.tsv", summary)
    lines = [
        "# CIMA 六模型吞吐实测与训练时间估算",
        "",
        "GPU 1 · NVIDIA H100 PCIe · 284 名训练供体 · 562,648 条配对记录 · 2,283 个基因和 8,979 个峰。",
        "六个模型串行运行，每个模型共 500 个训练批次。未执行正式训练，未加载 Dev32、Test78 和补充队列。测速权重未保存。",
        "",
        "## 如果跑满约定上限",
        "",
        "|模型|最大更新批次|按平均速度|按分段中位数|验证额外时间粗估|显存峰值 GiB|",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for r in summary:
        label = r["model"] + (" 扩散 " + r["budget"] if r["budget"] != "cap" else "")
        lines.append(
            f"|{label}|{r['total_steps']:,}|{fmt(3600 * r['train_h'])}|{fmt(3600 * r['median_train_h'])}|{fmt(3600 * r['proxy_validation_h'])}|{r['peak_gib']:.2f}|"
        )
    for b in ("150k", "300k"):
        runs = [r for r in summary if r["budget"] in ("cap", b)]
        lines += [
            "",
            f"扩散阶段 {b} 时，六个模型按平均速度合计 {sum(r['train_h'] for r in runs):.2f} 小时。",
        ]
    lines += [
        "",
        "## 各阶段测速",
        "",
        "|模型|阶段|Batch|测速步数|预热|平均 ms/步|中位 ms/步|预计纯训练|",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in stages:
        lines.append(
            f"|{r['model']}|{r['stage']}|{r['batch']}|{r['bench']}|{r['warmup']}|{r['ms_per_step']:.2f}|{r['median_ms']:.2f}|{fmt(r['hours_at_mean'] * 3600)}|"
        )
    lines += [
        "",
        "## 如何解读",
        "",
        "- GPU 同期存在其他进程。采用 CUDA 同步后的墙钟时间，每 25 步计一段，最后一段可能较短。两种外推反映负载波动，不是置信区间。",
        "- 平均耗时乘以各阶段最大步数，再按模型相加。每个阶段首批预热不进入均值。早停可能缩短训练时间。峰值是 PyTorch 分配量，含 GPU 常驻计数矩阵。",
        "- 验证额外时间按 8,192 条训练记录的代理计时外推到 63,807 条，扩散使用 2,048 条和 50 步条件 DDPM。首次调用初始化、GPU 竞争和小批次波动会放大误差。没有生成验证集成绩。",
        "- 不含队列推理、时钟评价、磁盘检查点、数据准备和模型初始化。multiDGD 每轮一次的细胞隐变量更新不在 500 步内。扩散的 300k 是延长情景，不重复计算 AE。",
        "- 详细配置与原始日志位置见同目录 throughput500_stages.tsv。",
    ]
    (root / "throughput500.md").write_text(chr(10).join(lines) + chr(10))
    for f in [
        *base.glob("*.py"),
        *base.glob("*.sh"),
        *base.glob("*.md"),
        root / "throughput500.md",
        root / "throughput500.tsv",
        root / "throughput500_stages.tsv",
    ]:
        files[str(f)] = digest(f)
    (root / "throughput500.sha256.json").write_text(json.dumps(files, indent=2))
    print(chr(10).join(lines[:22]))


if __name__ == "__main__":
    main()

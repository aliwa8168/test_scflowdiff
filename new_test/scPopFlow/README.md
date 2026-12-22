# scPopFlow

scPopFlow 用源模态的单细胞计数生成目标模态的分子谱，支持 RNA → ATAC 和 ATAC → RNA。当前默认模型是 **CIMA 细胞等权版**。数据路径、训练系数见[默认配置](resources/defaults.json)。模型维度与批大小集中在 [models.py](src/scpopflow/models.py)。

[实验报告](experiments/cima_cell_equal/results/report.md) · [翻译指标](experiments/cima_cell_equal/results/translation/summary.tsv) · [免疫年龄](experiments/cima_cell_equal/results/immune_age/summary.tsv) · [权重清单](experiments/cima_cell_equal/weights/manifest.json)

## 快速开始

在项目根目录使用 Python 3.11。训练和推理需要支持 CUDA 的 PyTorch。现有本地环境可以直接使用以下命令。

```powershell
$py = ".\.venv\Scripts\python.exe"
& $py -B -m scpopflow verify
& $py -B -m scpopflow run --dry-run
& $py -B -m unittest discover -s tests
```

`verify` 核验权重、选模记录和已有的评价文件。`--dry-run` 仅显示实验路径和将要执行的阶段。已完成的实验再次运行时只做校验。

新环境先安装与显卡匹配的 CUDA 版 PyTorch，再从本目录执行 `python -m pip install -e .`。依赖版本见 [requirements.txt](requirements.txt)。数据根目录依次取 `SCPOPFLOW_DATA_ROOT`、本地 `data_root.txt`、项目下的 `data/`。

## 训练与评价

本地 CIMA 模型复用了前两阶段的 AE 和 Flow，第三阶段按细胞等权重新构建 ATAC 训练和验证真值，重新拟合 RFM 并训练两个解码头。具体配置见[训练协议](experiments/cima_cell_equal/runs/training/protocol.json)。

下列命令默认只预演。正式执行时移除 `--dry-run`。每次独立重训使用新的名称。

```powershell
# 从零训练 CIMA 三个阶段，输出到 experiments/cima_repeat01/
& $py -B -m scpopflow run --dataset cima --run-name repeat01 --dry-run

# 复用当前 AE 和 Flow，重训第三阶段，输出到 experiments/cima/decoders/head01/
& $py -B -m scpopflow run --dataset cima --decoder-run head01 --dry-run

# OpenProblems 按供体划分，完成翻译评价
& $py -B -m scpopflow run --dataset openproblem --dry-run
```

`run` 依次准备数据、训练、评价、校验。`prepare` 只准备数据，`evaluate` 使用已锁定的模型。单独使用 `--run-name` 指定新实验，和 `--decoder-run` 同时使用时从该命名实验复用前两阶段。原始数据和输出路径见[数据与评价说明](docs/protocol.md)。

本地的 `experiments/active.json` 显式指定已选模型目录和骨干目录。未设置时，完整实验写入 `experiments/<数据集>/`。命名实验使用 `experiments/<数据集>_<名称>/`。指定 `--decoder-run` 后，输出始终位于骨干目录的 `decoders/<名称>/`。首次实际执行会在输出目录写入 `launch.json`，记录命令、路径、阶段、配置和源码哈希。预演和校验不写文件。

## 默认模型

| 阶段 | 方法 | 总步数 | 验证间隔 | 本地 CIMA 选中步数 |
|---|---|---:|---:|---:|
| 1 | 共享自编码器 | 30,000 | 5,000 | 30,000 |
| 2 | EcoEncoder 与 Residual Flow | 30,000 | 2,500 | 12,500 |
| 3 | gshift、RFM 与双向解码器 | 各 30,000 | 1,500 | RNA 18,000，ATAC 28,500 |

第二阶段用 EcoEncoder 生成组内残差。第三阶段用训练供体拟合的全局偏移投影估计跨模态群体中心，两个解码头独立选模。每个阶段保留验证损失最低的检查点，同分取最早一步。表中列出本次选中的步数，重训时由验证集重新确定。

## 仓库结构

| 路径 | 用途 |
|---|---|
| [src/scpopflow/](src/scpopflow/) | 模型、数据处理、训练、推理和命令行入口 |
| [evaluation/](evaluation/) | 跨模态翻译与冻结 XAge 评价 |
| [resources/](resources/) | 训练配置、CIMA 特征面板和冻结时钟 |
| [tests/](tests/) | 路径、投影、损失、选模、评价与文件清理测试 |
| `experiments/cima_cell_equal/` | 当前 CIMA 模型、第三阶段日志、评价表与校验记录 |
| `experiments/cima/` | 当前模型复用的 AE、Flow、统计量与数据缓存 |
| `experiments/openproblem/` | OpenProblems 独立的数据缓存和输出目录 |

模型加载入口为 [Translator](src/scpopflow/inference.py)。无参数的 `Translator()` 读取默认实验的 `weights/`。只需推理时，提供完整权重目录即可。训练和复核本地实验时，保留协议登记的相对路径。

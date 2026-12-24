# scPopFlow 服务器训练包

此目录负责输入准备、共享 AE、Residual Flow、RFM 与解码器训练、权重校验和源模态推理。CIMA 五模型训练与评价使用服务器根目录的 `run_five.sh`。在 `new_test` 执行以下预演。

```bash
bash run_five.sh --dry-run
```

[运行说明](../benchmark/five/README.md) · [统一评价](../benchmark/scheme_official4/README.md) · [数据与训练](docs/protocol.md)

## 训练命令

在 `new_test` 根目录执行以下命令可查看三个阶段的计划。

```bash
PYTHONPATH=model/scPopFlow/src envs/xage-scpopflow/bin/python -B -m scpopflow train --dataset cima --dry-run
PYTHONPATH=model/scPopFlow/src envs/xage-scpopflow/bin/python -B -m scpopflow train --dataset openproblem --dry-run
```

`prepare` 只准备开发集，`train` 和 `run` 在训练后校验权重，`verify` 单独校验。使用 `--run-name` 隔离新实验，用 `--decoder-run` 复用前两阶段。各阶段固定 30,000 步。损失系数和输入路径在 [配置文件](resources/defaults.json) 中说明。

五模型队列在 `output/scPopFlow/formal/<批次名>/` 创建独立训练快照。其权重在 `experiments/cima/weights/`，统一评价产物在 `output/scPopFlow/scheme1/<批次名>/`。

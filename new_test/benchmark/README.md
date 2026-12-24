# CIMA 六模型基准

在服务器 `new_test` 目录使用 [六模型入口](five/README.md)。`bash run_five.sh --dry-run` 在 CPU 上检查输入和完整流程，`bash run_five.sh --start` 将新批次提交到 GPU1，`bash run_five.sh --status` 显示当前批次。

| 目录 | 用途 |
|---|---|
| [five](five/README.md) | 串行调度、检查训练记录、生成最终报告 |
| [official4](official4/README.md) | multiDGD、scPair、scDiffusion-X、scMM、scPairing 训练和推理 |
| [scheme_official4](scheme_official4/README.md) | scPopFlow 与五个基线共用的翻译和 XAge 评价 |
| [profile_umap](profile_umap/README.md) | 使用已核验的聚合谱 PCA 坐标绘图 |

scPopFlow 模型实现见 [scPopFlow](../scPopFlow/README.md)。批次日志写入 `output/summary/five/<批次名>/`，结果汇总写入 `output/summary/scheme1/<批次名>/`。

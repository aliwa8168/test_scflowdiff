# 统一评价

在服务器 `new_test` 根目录使用 [五模型入口](../five/README.md)。五个模型的训练记录和权重全部验收后，队列调用本目录的 `scheme1.sh`。单独检查评价实现可运行 `bash model/benchmark/scheme_official4/scheme1.sh check`，使用 CPU 和模拟预测数据。

## CIMA

`common.py` 统一登记五个模型、方向和队列。`evaluation/cohorts.py` 准备 Test78、RNA-only 27 人和 ATAC-only 7 人。默认种子为 42，各方向只推理一次。

`run.py` 让 scPopFlow 只输出逐细胞分子率，四个基线由 `worker.py` 在各自环境推理。五者通过 `aggregate.py` 的同一个 GroupPanel 按供体和状态流式计算，不落盘逐细胞矩阵。每个细胞只允许写入一次。

| 输出 | 计算方法 | 使用范围 |
|---|---|---|
| relative.npy | 每个细胞先做面板内 L1 归一化，零行保留为零，再按组取均值 | 仅测试集翻译与 UMAP |
| panel.npy，RNA | 在训练集性别和状态参考深度下计算逐细胞 Poisson 对数期望，32 阶积分，再按组等权平均 | 生成 RNA 时钟及融合 |
| panel.npy，ATAC | 按组对全库率取细胞等权平均，再计算 log1p(1e6 × 均值) | 生成 ATAC 时钟及融合 |

`metrics.py` 和 `evaluation/translation.py` 计算 MMD²、FD、Bulk PCC、CT-PCC 和 Donor Spearman。保留至少 20 个细胞的组。共用真实训练谱拟合的 50 维 PCA 与核带宽，同一批次复用测试真值和投影。MMD² 用包含对角线的五尺度核估计，距离和累加均用双精度。UMAP 只读取经核验的投影。

`clocks.py` 和 `evaluation/immune_age.py` 将生成目标送入对应单模态时钟，并与真实源特征组合后送入融合时钟。生成特征沿用冻结时钟的性别修正、缺失和固定列规则，不拟合校准器。测试集的实测对照沿用锁定表，外部队列仅有实测源，沿用 XAge 原始特征构建方法，包括实测 ATAC 的深度加权。各模型共用实测对照。先锁定预测，再计算年龄误差。

`verified.json` 登记核验通过的结果。单模型恢复不覆盖完整五模型汇总。报告会核对真实对照、原始翻译表和逐供体年龄误差。保留 `retention.py` 的逐路径清理规则，只有登记且经验证的逐细胞文件可在下游结果全部通过后清理。

## OpenProblems

该数据集只评价供体留出的双向翻译。测试供体不足以计算 CIMA 的 Donor Spearman，报告 MMD²、FD、Bulk PCC 和 CT-PCC。训练完成后，从 `new_test` 执行以下命令。若训练时设置了运行名，使用相同的 `SCPOPFLOW_RUN_NAME`。

```bash
SCPOPFLOW_DATASET=openproblem PYTHONPATH=model/scPopFlow/src:model/benchmark/scheme_official4 \
  envs/xage-scpopflow/bin/python -B -m evaluation.openproblem
```

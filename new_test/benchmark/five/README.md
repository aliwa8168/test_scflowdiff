# 五模型一键训练和评价

服务器项目目录为 `/data/zhangbo/immuaging/XAge/04scFlowDiff/new_test`。正式任务固定在 GPU1 上串行运行。入口不会调用旧训练队列。

## Windows 入口

**双击同目录的 run_five.cmd 会正式启动一批实验。** 它通过已配置的 SSH 连接到服务器，显示批次名和日志路径。提交成功后可关闭窗口。查看状态或仅作预演时，在该目录的 PowerShell 中使用下列命令。

```powershell
.\run_five.cmd --status
.\run_five.cmd --dry-run
```

## 服务器入口

在服务器项目目录下，执行以下命令之一。省略参数时仅预演。

| 目的 | 命令 |
|---|---|
| 数据校验、合成数据和命令顺序预演 | `bash run_five.sh --dry-run` |
| 正式提交，自动生成新批次名 | `bash run_five.sh --start` |
| 查看最近批次 | `bash run_five.sh --status` |
| 查看指定批次 | `bash run_five.sh --status 批次名` |
| 继续已中断批次 | `bash run_five.sh --resume 批次名` |

五个模型依次为 scPopFlow、MultiVI、multiDGD、scPair、scDiffusion-X。scPopFlow 三个阶段各 30,000 步。scDiffusion-X 的 AE 最多 50 轮，扩散最多 100,000 步，学习率按步线性衰减。两个阶段按照 Dev32 验证损失独立早停和选模，具体规则见[训练说明](../official4/README.md)。每个模型训练一次，scDiffusion-X 每个方向和队列只做一次完整的 1,000 步梯度引导推理。模型内部的随机数规则保持原样。

任何训练进程报错或权重校验失败，队列立即停止。恢复时已通过校验的模型会跳过，scPopFlow 复用自身的阶段恢复逻辑。缺少完成记录的基线目录会原样保留并加上 .unfinished-时间 后缀，该基线从头重训。完成记录存在但内容异常时会报错，保留文件供检查。已完成的评价按原有锁和校验记录复用。

## 输出位置

- `output/summary/five/批次名/status.json` 和 `pipeline.log` 记录整个批次的状态和日志。
- `output/模型名/formal/批次名/` 保存训练记录和权重。
- `output/模型名/scheme1/批次名/` 保存各方向翻译结果、供体级预测和时钟评价。
- `output/summary/scheme1/批次名/` 保存 report.md、translation.tsv、immune_age.tsv 和 sources.json。以批次状态 complete 作为五模型汇总完成标志。

## 指标含义

翻译指标只在 78 人测试集上计算。各模型预测和真值使用相同的目标特征顺序。非零行在面板内按总和归一化，零行保持全零。按供体和细胞状态取平均后，保留至少 20 个细胞的 1,142 组。MMD² 和 FD 使用 log1p(10,000 × 相对谱) 及训练集真值拟合的 50 维 PCA，MMD² 带宽也只从训练集计算。Bulk PCC 按组内细胞数加权，CT-PCC 对各状态等权。Donor Spearman 在至少有 20 个有效供体的 17 个状态内逐特征计算，排除真值恒定的特征，预测恒定而真值有变异时计零。

这些指标比较聚合的相对信号。二值开放概率和计数比例在归一化后仍有生物学含义的差异。scPopFlow 推理还使用源深度、性别以及供体和细胞状态分组，四个基线的推理输入是源面板矩阵。

冻结 XAge 同时报告真实源、生成目标单独预测和融合 MAE。78 人测试集另有真实目标与实测双模态对照。外部 RNA-only 27 人、ATAC-only 7 人没有实测目标，相关列留空。四个基线直接按组聚合原生输出，scPopFlow 使用自身生成的时钟特征。没有额外拟合校准器，MAE 包含输出单位与时钟输入匹配程度的影响。

推理按块汇总，不保存逐细胞 rates.npy。保留原有逐路径核验和清理逻辑，训练及评价锁保持原样。

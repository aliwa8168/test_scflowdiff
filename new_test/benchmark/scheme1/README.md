# CIMA 无采样聚合谱评价与冻结 XAge

服务器根目录为 /data/zhangbo/immuaging/XAge/04scFlowDiff/new_test。使用 GPU1，保持原训练入口与已选权重。新评价使用独立编号。

```bash
cd /data/zhangbo/immuaging/XAge/04scFlowDiff/new_test
bash model/benchmark/scheme1/scheme1.sh check
bash model/benchmark/scheme1/scheme1.sh evaluate --start-evaluation p1_20261221_1445_gpu1 NEW_ID all
```

all 依次处理 scPopFlow、MultiVI、JAMIE、multiDGD、scPair、scDAU、scDiffusion-X。six 处理前六个。也可指定单个模型。同编号恢复会核对协议并复用已核验的结果。每个模型完成后多模型入口更新 output/summary/scheme1/NEW_ID 下的两张表。输出放在 output/模型名/scheme1/NEW_ID。旧的单细胞方案有独立的源码快照和锁。

## 翻译

限 78 人测试集。按行计算面板比例，零行保留。仅 scDAU 的目标 ATAC 在归一化前除训练 IDF。按供体与细胞状态累加并求平均。每组至少 20 个细胞，共 1,142 组。所有模型均不额外采样测序计数。scDiffusion-X 保留原有条件扩散和 默认 42、43、44 三次推理。可在模型参数后显式选择 --diffx-repeats 1 仅用 42 一次推理。按次计算指标，报告均值和样本标准差。

- 组平均比例取 log1p(10000 × p)。按目标模态冻结 train284 组谱 PCA50 和参考带宽，计算五尺度核 MMD² 与 FD。
- Bulk PCC 按组细胞数加权。CT-PCC 在每个状态内等权平均供体，再对状态等权平均。
- Donor Spearman 在同一状态内逐特征跨供体计算，使用至少覆盖 20 名供体的 17 个状态。真值恒定列排除，真值有变化但预测恒定记零。先平均特征，再平均状态。
- translation 下保存 summary.tsv、replicates.tsv 和每次的真实与生成组谱 PCA 坐标。画图只用已保存的 PCA 坐标，不影响指标。

## 免疫年龄

XAge 使用独立的原生聚合面板。真实源单独预测、生成目标单独预测、两者组合的融合预测及中位数融合对照均保留。测试集另有实测目标与实测融合。外部 RNA-only 27 人、ATAC-only 7 人缺失的目标对照记 NA。年龄标签只在预测锁定后用于 MAE。保留 immune_age 下的原始对照与各项差值。

## 文件保留

按分组直接汇总，测试集保存 relative.npy 用于翻译，各队列保存 panel.npy 用于时钟。正式流程不生成 rates.npy。仍保留项目 retention.py 的路径核验和清理测试。不会改写旧实验锁、权重或清理其它运行的文件。

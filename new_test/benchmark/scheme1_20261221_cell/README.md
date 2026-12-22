# CIMA 方案 1 · 服务器使用说明

在 172.29.192.20 的 /data/zhangbo/immuaging/XAge/04scFlowDiff/new_test 下执行。入口固定使用 GPU 1 的 UUID，检查模式只用 CPU。每个正式任务须显式给出动作和编号。以下编号仅为示例。

## 检查

```bash
cd /data/zhangbo/immuaging/XAge/04scFlowDiff/new_test
bash model/benchmark/scheme1/scheme1.sh check
```

check 校验代码清单、面板、冻结时钟及已选基线检查点。在临时目录用合成数据检查两种计数采样、分组、指标、时钟、结果锁、中断恢复和清理。不会将真实细胞送入模型，也不计算真实供体的年龄。

## 独立训练和评价

下列命令按需分别运行。首次训练使用全新编号。相同训练编号沿用该目录中的原始训练脚本及其恢复规则，不能用于强制覆盖。原版包入口的 `python -m scpopflow train` 和 `python -m scpopflow run` 都会自动调用旧版评价。只训练时请使用下面的脚本，它逐个调用准备、三阶段训练及权重校验模块。

```bash
# 只训练服务器上的 scPopFlow P1，三阶段各 30000 步，完成后只校验
bash model/benchmark/scheme1/scheme1.sh train --start-training p1_server01

# 训练完成后，另行启动七模型评价
bash model/benchmark/scheme1/scheme1.sh evaluate --start-evaluation p1_server01 s1_v1 all
```

用 MultiVI、JAMIE、multiDGD、scPair、scDAU、scDiffusion-X 或 scPopFlow 替换 all 可单独运行一个模型。基线可先运行，只准备数据，不会触发 scPopFlow 训练。可在评价命令末尾加 --ablations，另报 scPopFlow 的未采样率和组均值计数采样两项消融。使用相同评价编号时保持设置不变。若协议或已有锁文件不匹配，查明原因后使用新编号。中断后用原命令恢复，已锁定的完整预测会复用，未完成的单次推理从头生成。不同模型按顺序执行。

- 源码位于 model/scPopFlow。代码快照、训练权重和缓存只写到 output/scPopFlow/formal/训练编号。数据读取服务器已有的 ../scFlowDiff/data。两组外部队列均只读取源模态。
- 推理使用各基线的原始环境和最后阶段完整状态。五个基线使用 pairs42_20261218，scDiffusion-X 使用 diffx42_logspace_20261219 的 EMA 状态和完整扩散采样。训练和评价数据均比对服务器面板顺序。基线推理仅传入源矩阵。scPopFlow 用源矩阵、源深度、分组和性别，按 P1 进行推理。
- 公共环境 envs/xage-scpopflow 使用 Python 3.11、PyTorch 2.9.1+cu126 及 model/scPopFlow/requirements.txt。服务器原有 XAge 数据和时钟分别位于 ../scFlowDiff/data/cima/downstream/immune_age/seed42 和 ../scFlowDiff/pretrained/downstream/immune_age/seed42，读取前按 resources/xage/source.json 核验。统一入口不需要从本地上传模型权重、时钟文件或历史结果。

## 翻译口径

Test78 使用固定 155233 行、2283 个 RNA 基因和 8979 个 ATAC 峰。CIMA 为供体和状态内伪配对，单细胞分布指标不做同行细胞误差。真实计数和模型的非负分数都在面板内按行除总和，零行保留，scDAU 的 ATAC 在该步前除以训练 IDF。此操作衡量相对信号，不能把开放概率还原成定量计数。

- 单细胞矩阵经 log1p(10000 × 面板相对信号) 处理。每个模态、每个分辨率用真实训练集 train284 单独拟合一次 50 维 PCA，参考带宽取训练投影非对角平均平方距离。共享五带宽核 MMD²、FD 和 iLISI。MMD² 和 FD 使用全部细胞，iLISI 用固定种子 407、两侧各 4096 个细胞、90 近邻、困惑度 30。
- scPopFlow 单细胞采用原生 RNA 多项分布和 ATAC 复合 Poisson 计数采样，沿用训练参考深度，采样三次。模型原生稠密输出与采样计数的稀疏性差异会影响分布指标。scDiffusion-X 用种子 42、43、44，三次独立推理。单次结果不报告虚假的重复标准差。
- 群体评价先对未额外采样的相对信号求组均值，至少 20 个细胞。Bulk PCC 和 CT-PCC 在组均值 log1p(10000 × 均值) 后计算。Donor Spearman 在至少有 20 名合格供体的状态中，逐特征跨供体取秩相关，先特征后状态等权。真值恒定列排除，预测恒定而真值不恒定记零。补充表独立拟合训练集聚合 PCA 和带宽，iLISI 使用 30 近邻、困惑度 10。

## 免疫年龄口径

翻译结果锁定后才运行冻结时钟。预测只使用原生群体特征，六个基线取逐细胞原生分数的组内均值，scPopFlow 沿用本地 P1 的原生 panel 读出。两条路径均不使用公共 L1 结果回填。沿用本地 XAge 的特征顺序、低覆盖标记、冻结中位数和女性 RNA 修正。代码对每个时钟取完整 500 项特征。时钟比较反映直接使用生成结果的效果，也受原生尺度兼容性的影响。

| 字段 | 含义 |
| --- | --- |
| mae_pred_target | 仅生成的目标送入其单模态时钟，对真实年龄的 MAE |
| mae_real_target | 仅实测目标送入同一时钟，对真实年龄的 MAE，限 Test78 |
| mae_real_source | 仅实测源输入源模态时钟 |
| mae_fusion | 实测源和生成目标送入 Fusion |
| mae_real_fusion | 实测双模态送入 Fusion，限 Test78 |
| mae_median_fusion | 实测源加冻结目标中位数送入 Fusion |
| delta_target_vs_real_target | 生成目标单模态 MAE 减真实目标单模态 MAE，负值表示前者更低 |
| delta_target_vs_source | 生成目标单模态 MAE 减真实源单模态 MAE |
| delta_fusion_vs_source | 生成融合 MAE 减真实源单模态 MAE |
| target_clock_disagreement | 同一目标时钟对生成和真实输入的预测年龄平均绝对差，区别于对真实年龄的 MAE |

RNA→ATAC 单独调用 ATAC 时钟，ATAC→RNA 单独调用 RNA 时钟。两个方向的真实单模态对照按供体核对。RNA-only 27、ATAC-only 7 缺失的实测目标和真实融合相关列标为 NA。结果按全体和性别分组，随机推理按各次 MAE 报均值和样本标准差。

## 输出与保留

每个模型写入 output/模型名/scheme1/评价编号。translation 下保存 summary.tsv、distribution.tsv、profiles.tsv、group_distribution.tsv，immune_age 下保存 predictions.tsv、individual.tsv、replicates.tsv、summary.tsv。运行 all 时额外汇总到 output/summary/scheme1/评价编号。验证完整性前保留预测。仅在本模型所有评价表、供体行与对照 MAE 验证通过后，由项目原有 retention.py 按当前清单的精确路径与哈希删除 rates.npy，记录 rates_cleanup.json。保留 panel.npy、原始输入、权重、训练记录、输出表和实验锁。若需要重算已清理的单细胞矩阵，使用新评价编号重新生成并校验，勿修改已有实验锁。

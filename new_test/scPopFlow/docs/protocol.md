# 数据、训练与评价

## 输入文件

文件位置在 [defaults.json](../resources/defaults.json) 的 `datasets` 中配置，以下路径相对于数据根目录。`test_key` 是缓存和结果目录标识，人数由拆分表及实际供体 ID 确定。CIMA 的时钟输入可以使用 `SCPOPFLOW_CLOCK_ROOT` 单独指定，指向下表中的 `seed42` 目录。

| 数据 | 相对路径 |
|---|---|
| CIMA 配对多组学 | `cima/cima_paired_max2000_per_donor_seed42.h5mu` |
| CIMA 供体划分、时钟输入和特征变换 | `cima/downstream/immune_age/seed42/` |
| RNA 补充队列 | `rna_only/cima_rna_only_27_donors.h5ad` |
| ATAC 补充队列 | `atac_only/cima_atac_only_7_donors.h5ad` |
| OpenProblems 配对多组学 | `openproblem/openproblem_filtered.h5mu` |

**CIMA** 使用 2,283 个 RNA 特征、8,979 个 ATAC 特征和 21 个细胞状态。284 名训练供体、32 名验证供体和 78 名测试供体相互独立。补充队列只有源模态。

**OpenProblems** 直接从配对文件读取特征轴、RNA 计数和二值 ATAC。随机种子为 42，10 名供体分成 6 名训练、2 名验证和 2 名测试。优先读取 `DonorGender`，无性别字段时使用统一占位编码。该数据集只评价双向翻译。

## 群体中心与细胞残差

1. [共享 AE](../src/scpopflow/autoencoder.py) 将两种模态编码为 512 维潜变量，按联合验证 NLL 选模。
2. [Residual Flow](../src/scpopflow/flow.py) 用 EcoEncoder 提供上下文，预测供体及细胞状态内的细胞残差。推理采用 25 步 Heun。
3. [RFM](../src/scpopflow/bridge.py) 估计群体中心。每名供体先按状态计算相对训练参考均值的源模态偏移，再对已观测状态等权平均。只在训练供体上拟合中心化 SVD，保留最多 32 个方向且不超过训练供体数减一。投影结果与局部均值、细胞组成 CLR 和性别共同作为 RFM 输入。
4. [解码器](../src/scpopflow/decoder.py) 合并群体中心和残差。逐特征平移 logit，再通过 sigmoid 保证组内平均率与群体预测一致。输出仅包含目标特征，细胞行和可自由变化。

两种数据使用[同一套按目标模态区分的损失系数](../resources/defaults.json)。`rna` 指生成 RNA，`atac` 指生成 ATAC。RNA 使用负二项重建、Poisson 测量。CIMA ATAC 使用 Poisson 重建、复合 Poisson 采样。二值 ATAC 使用 Bernoulli 观测。计数率群体散度除以观测率之和，二值群体散度除以观测概率的 `sum(p × (1-p))`。

默认 `--agop auto` 在有效训练供体达到 16 名时更新一次核度量。某个状态至少有 16 名训练供体各贡献 20 个细胞时才计算该状态的重复性损失。两个解码头各自按验证集 EMA 分子损失选模，年龄 MAE 和测试集翻译指标不参与检查点选择。

## ATAC 群体目标

新训练在第三阶段从开发数据的原始计数构建训练和验证真值。各组先计算每个细胞的峰计数与全库深度之比，再对细胞等权平均。群体散度使用平均率，水平、差异、重复性及验证使用 `log1p(1e6 × 平均率)`。特征标准差只用训练供体估计。二值 ATAC 直接取开放比例，跳过深度归一化和 CPM 变换。复用 AE 和 Flow 时也按此流程重新构建真值。

各基线的服务器适配器按细胞等权聚合。其翻译分支先把细胞归一化为面板内比例，时钟分支平均原生输出。这里统一了组内细胞的权重。CIMA 的 scPopFlow 定量读出沿用全库分母，和服务器的面板相对谱属于不同尺度。

## 评价口径

| 数据 | 分布指标 | 群体谱指标 | 下游任务 |
|---|---|---|---|
| CIMA 配对测试集 | 单细胞采样三次，报告 MMD²、FD、iLISI 均值 | Bulk PCC、CT-PCC | 冻结 XAge |
| CIMA 补充队列 | 缺少目标真值 | 缺少目标真值 | 冻结 XAge |
| OpenProblems | 供体与状态聚合谱的 MMD²、FD | Bulk PCC、CT-PCC | 无 |

CIMA 在供体与状态内按细胞等权聚合。RNA 计算细胞级对数表达期望，ATAC 在聚合后取对数。OpenProblems 对每个细胞做 L1 归一化，分组取均值后计算 `log1p(1e4 × p)`。保留至少 20 个细胞的组，使用训练组拟合的 PCA 和带宽。两种分布评价使用不同的观测单位，数值应在各自任务内比较。

### 免疫年龄

生成 ATAC 直接使用模型的等权细胞谱，推理不会读取目标 ATAC 深度。冻结 XAge 的实测 ATAC 特征遵循原时钟的深度加权定义。两者仍有统计口径差异，MAE 反映生成结果直接接入冻结时钟的表现。

- `Unimodal` 使用真实源模态，`scPopFlow` 使用真实源模态和生成目标的融合时钟。
- `GeneratedTarget` 只把生成目标送入对应的单模态时钟。配对测试集的 `RealTarget` 是实测目标时钟，`RealFusion` 是实测双模态融合时钟。

## 文件与复核

每个实验的 `weights/` 保存三个模型文件、`preprocess.npz` 和哈希清单。推理前按清单核验。调用 `Translator().predict(...)` 时，输入特征顺序按预处理包排列，供体和状态索引从零开始。返回供体 × 状态 × 特征的聚合谱和最大行和。重现随机上下文需要相同的供体编号、队列和细胞行序。

输出表位于 `results/translation/summary.tsv` 和 CIMA 的 `results/immune_age/summary.tsv`。CIMA 的翻译、时钟和报告全部通过校验后，流程仅清理本次清单登记的逐细胞 `rates.npy`，将哈希和释放字节数写入 `results/rates_cleanup.json`。中断时保留可恢复的文件。OpenProblems 以 `destination=groups, return_panel=False` 在内存中分组，跳过定量读出和 RNA 期望积分，不落盘逐细胞预测。

当前 CIMA 模型的[第三阶段训练协议](../experiments/cima_cell_equal/runs/training/protocol.json)记录了复用的输入、源码哈希、损失系数和 ATAC 聚合方式。字段 `atac_aggregation` 为 `log1p_cpm_mean_cell_rate`。

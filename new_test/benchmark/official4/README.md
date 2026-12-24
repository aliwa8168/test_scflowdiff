# CIMA 五个定量基线

各仓库保留上游提交及本地源码改动。main.py 核对上游版本和本地差异的 SHA-256，训练记录标明 full_library_rate。报告时应注明定量改版。run.sh 负责选环境和 GPU1 串行锁，训练入口只读取 train284 与 dev32。

烟雾测试命令为 bash model/benchmark/official4/run.sh smoke ID multiDGD scPair scDiffusion-X scMM scPairing。使用新的 ID，在训练集前 512 行和验证集前 64 行上检查，重新加载后从单一来源分别预测 13 行。输出在 output/模型名/smoke/ID。

训练保留 2,283 个基因和 8,979 个峰的原始计数，用全库深度作为计数似然的曝光量。初始偏置只依据训练集。推理只传源模态矩阵和对应的源深度，输出每单位全库深度的期望计数。无补充类别和面板行和限制。

| 模型 | 训练与读出 |
|---|---|
| multiDGD | 双 NB，独立 sigmoid。训练、验证和新细胞潜变量拟合都按细胞对齐全库深度。新细胞只优化源模态 20 轮。batch 128，最多 500 轮，50 轮后开始记录长度为 10 的官方早停窗口。 |
| scPair | 两个方向分别训练，双 NB，按特征学习离散度。使用原始峰计数，输出头为线性层和 sigmoid。每方向 batch 130，AdamW 1e-3，最多 1,000 轮，耐心 25 轮，每轮结束清理缓存。 |
| scDiffusion-X | RNA NB 和 ATAC Poisson。AE 最多 50 轮，逐轮验证，耐心 10。扩散最多 100,000 步，线性衰减，每 10,000 步验证，耐心 6。保留 1,000 步引导采样。 |
| scMM | 原生多模态 ELBO，RNA NB 和 ATAC ZINB。均值按每万读数参数化，推理取分布边际期望再除以 10,000，计入 ATAC 的非结构零概率。双路各 3 层，RNA 宽 500，ATAC 宽 100，潜变量 10 维，学习先验尺度。Adam AMSGrad 1e-4，每批 64，最多 100 轮。前 50 轮预热，从第 51 轮起以固定抽样的完整 Dev32 负 ELBO 选模，耐心 10 轮。 |
| scPairing | 训练集分模态拟合 50 维截断 SVD，保存变换和标准化参数。保留对比学习与低维重建，启用定量解码器，RNA NB 和 ATAC Poisson。每批 2,000，Adam 初始学习率 0.005，每步乘 exp(-0.00006)，最多 300 轮。每 5 轮使用训练集变换和单模态预测，Dev32 双向分别按细胞和特征平均 NB 或 Poisson 负对数似然，再等权选模，耐心 6 次。仅计分使用目标计数和深度。 |

scMM 和 scPairing 均保存 Dev32 最优权重。complete.json 中的 details.validation 记录参与选模的损失、最优轮次、实际轮数和停止原因。吞吐测试记录单独存放在 output/模型名/throughput/批次名，不可用作正式权重。

scMM 和 scPairing 复用 xage-scpair 环境。统一评价见 ../scheme_official4/README.md，调度见 ../five/README.md。

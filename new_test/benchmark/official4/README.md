# CIMA 四个官方模型的服务器适配

服务器根目录为 `/data/zhangbo/immuaging/XAge/04scFlowDiff/new_test`。训练与烟雾测试使用 `model/benchmark/official4/run.sh`。所有命令在服务器根目录执行，显式指定新批次名。脚本只使用 GPU1，模型依次执行。

## 数据和输出

输入固定为 data/train284 与 data/dev32，互斥供体划分，RNA 2283、ATAC 8979，训练时不读取测试集、外部人群或免疫年龄。训练入口不计算下游指标。烟雾模式截取两份矩阵前 512、64 行，用验证矩阵中的 8 行做单一源模态推理，核对大小、数值范围及权重重载。无逐细胞预测文件落盘。

- 冒烟命令为 `bash model/benchmark/official4/run.sh smoke ID MultiVI multiDGD scPair scDiffusion-X`。输出到 output/模型名/smoke/ID。
- 以后启动全量训练时显式将 smoke 改为 train，使用全新的 ID。正式入口输出到 output/模型名/formal/ID，只在成功后生成 complete.json。日志、参数、源代码版本和权重摘要都在相同目录。已存在的目录不会被覆盖。
- 仅用于后续的新版评价入口为 `model/benchmark/scheme_official4/scheme1.sh`。原版冻结的 scheme1 文件保留。新入口只加载正式产物，默认四个模型共用与 scPopFlow 相同的训练 ID，也可以用环境变量 OFFICIAL4_TRAIN_ID 指向另一批正式训练。four 表示四个基线，all 包含 scPopFlow。训练与评价均需显式调用。旧的 six、run_pairs 和旧版 worker 不适用。
- 沿用原始冻结的聚合评价、时钟、检查和保留代码。将数据块直接按供体和状态汇总，原生输出均值供时钟使用，翻译分支执行统一的面板归一化。不要把二值可及概率当作定量读数解释。
- 训练依赖在服务器 `model/benchmark/official4/envs`。W&B 禁用。bridge.py 从已校验的旧版评价源码一次性生成独立入口，拒绝覆盖已有版本。

## 官方路径及差异

| 模型 | 训练 | 推理 |
|---|---|---|
| MultiVI | scvi-tools 1.5.3 的 MULTIVI.train。外部索引固定供体划分，128/批，500 轮上限，官方验证重建损失早停 | 官方 load 和两个 get_normalized 方法，缺失模态填零 |
| multiDGD | DGD.train。21 个 GMM 成分，128/批，500 轮上限，最少 50 轮和 10 轮停止窗口 | 使用无训练样本嵌入的推理对象调用 DGD.predict_new。20 轮样本级优化，阻止该函数自动改写训练权重 |
| scPair | scPair_object.train_predicting_networks。使用官方默认额外线性层、RNA ZINB、二值峰 Bernoulli、feature-cell 离散度。130/批，双向各最多 1000 轮，耐心值 25 | 直接构建与 data_loader_builder 相同格式的张量，按模型参数重建官方网络，用 reference_embeddings 和 predict。占位零矩阵只用于接口要求的反向分支 |
| scDiffusion-X | Small LayerNorm AE 每批 256，最多 50 轮，按 Dev32 重建损失连续 10 轮未改善即停止。扩散每批 64，最多 100,000 步，学习率从 1e-4 按 100,000 步线性衰减。每 10,000 步检查一次固定时间步与噪声的 Dev32 去噪损失，连续 6 次未改善即停止。 | 两阶段各自选择最优验证权重，使用训练集潜变量尺度及最优原始扩散权重。保留 EMA。梯度引导 DDPM 1,000 步，强度 3，每个方向和队列生成一次。 |

烟雾只验证有限样本计算路径。运行耗时、收敛效果和全量峰值显存不能从本次结果推断。

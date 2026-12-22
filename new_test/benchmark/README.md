# CIMA 当前入口（2026-12-21）

四个基线使用 [official4](official4/README.md)。新权重只与 [scheme_official4](scheme_official4/README.md) 对接。下方旧版说明仅作历史记录，其中的训练、评价和环境命令已经停用。

---

# CIMA 六个 baseline 的双向烟雾测试

工作目录为 /data/zhangbo/immuaging/XAge/04scFlowDiff/new_test 。全部操作在服务器执行。脚本只检查适配器与数据接口，未设置正式训练入口。

## 数据与隔离

- prepare_smoke.py 读取服务器 ../scFlowDiff/data/cima 中的配对 H5MU、seed42 的供体划分及男女 feature_contract.json。按特征名排序取并集。固定 2,283 个基因和 8,979 个峰。原始 RNA 通过逆 log1p、整数网格和整细胞深度检查还原计数。ATAC 保留整数片段数。
- 从 train 内用 seed 42 按性别分别抽 6 人。每性别前 4 人是拟合池，另 2 人用于技术检查。每人 2,000 细胞。仅训练池可拟合预处理。每阶段 2 步，每步随机 32 个配对细胞。查询池 8,000 细胞分别执行两个方向。无五折、无 Dev32 报表，未使用 Test78 或外部队列做推理。
- translate(src,v) 的 src 为 0 时只输入 RNA，为 1 时只输入 ATAC。特征按 meta.json 中的 axes 排列。预测不接收真实目标测序深度、年龄或真实目标矩阵。模型可在拟合期使用双模态训练计数。
- source_data.py 提供配对行和 RNA-only 27 人、ATAC-only 7 人的输入接口。仅在训练集小样上核验过流式读取。实际外部队列留到正式评测。
- 查询输出分批累计供体与细胞类型的均值，检查每组是否达到 20 细胞。只保存聚合文件、权重、哈希与日志，整个流程不创建逐细胞 rates.npy。smoke.pt 不得用于正式评测。

## 模型适配

原始仓库保持干净。使用官方核心组件，统一外层循环以限制步数与显存。下表为烟雾配置，不能用于宣称复现原论文性能。

| 模型 | 调用方式与输出 |
|---|---|
| MultiVI | 本地仓库构建的 MULTIVAE。用零矩阵标记缺失模态，后验均值解码，RNA 取 px_scale，ATAC 取 p。 |
| JAMIE | 训练池分模态 PCA 32 维，edModelVar 使用已配对的批内单位对应矩阵。调用 impute 后逆 PCA，负值截为零。 |
| multiDGD | Decoder、GaussianMixture、RepresentationLayer 与原生 NB 损失。固定权重，按源模态似然选初始中心，优化新细胞隐变量 3 步，读取目标比例。 |
| scPair | 双向 Input_Module、Output_Module_Raw 和 NB 损失。与官方 predict 一致取比例头，不训练另用于嵌入映射的网络。 |
| scDAU | RNA 按训练中位深度归一化后 log1p，ATAC 在该模型内部二值化和 TF-IDF。保留全部峰，按染色体分块。AE、DAE 和交叉 U-Net 各测 2 步。按上游 utils/training.py，两模态的扩散损失都调用 unet_x。只从源共享编码预测目标。 |
| scDiffusion-X | 分模态 EncoderModel，RNA NB 与非二值 ATAC Poisson。以训练池潜变量标准差的 10 倍缩放，禁用额外类别条件，使用官方多模态扩散损失及条件 DDPM，采样缩至 4 步。RNA 对应 video，ATAC 对应 audio。 |

没有另加定量校准。原生比例、可及性分数及逆变换计数有不同量纲。verify.py 使用真实源模态聚合与预测目标聚合，调用服务器现有 make_fusion_frame 和 prepare_clock_input 核查男女 Fusion 的 500 列顺序、缺失指示及冻结中位数填充。男性预测 RNA 的 γδT2__SH3RF2 遵循源表的冻结中位数规则。只验证接口，不加载年龄回归器，不计算 MAE。正式评测仍需确定不同输出如何按既有指标口径汇总，并配置完整训练超参数。

## 复查

下列命令在工作目录运行。setup.sh 对现有环境只校验依赖，缺失时按 output/setup 下的快照重建。verify.py 校验最后一次运行的文件和聚合结果，发现缺项即报错。

    bash model/benchmark/setup.sh
    envs/xage-benchmark/bin/python -B model/benchmark/verify.py

如确需重做技术检查，以下命令只启动烟雾测试。已有 data/smoke42 可直接复用。若首次准备烟雾数据，使用 envs/xage-benchmark/bin/python -B model/benchmark/prepare_smoke.py 。

    bash model/benchmark/launch.sh MultiVI JAMIE multiDGD scPair scDAU scDiffusion-X
    envs/xage-benchmark/bin/python -B model/benchmark/verify.py

脚本通过 UUID 绑定物理 GPU 1，进程内显示为 cuda:0。使用互斥锁逐个执行。PyTorch 显存分配比例限制为 5%。峰值为 max_memory_allocated，未计 CUDA 上下文。check_source.py 在独立进程重载权重，使用相同随机种子对比原始、乱序和重复输入。只要求乱序变化大于重复运行误差。scDiffusion-X 在本次 RNA 到 ATAC 的平均变化约 3.13e-9，短测试不足以判断条件学习效果。

output/summary/smoke.tsv 指向各模型通过验证的运行目录。output/setup/runs.log 保留调试历史，包含 scDiffusion-X 修正 Lightning 设备状态前的一次失败。最终记录以汇总表及对应的 passed.json、source_check.json 和校验清单为准。


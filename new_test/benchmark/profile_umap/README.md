# CIMA 跨模态 UMAP

在服务器 new_test 根目录执行 `bash model/benchmark/profile_umap/render.sh EVAL_ID 7`。暂缺 scDiffusion-X 时用 6。可传 1–5 检查已经完成的前几个模型。脚本仅使用 CPU。

沿用原稿 Extended Data Fig. 5d 的分面布局和状态颜色。每个方向把实测与所有对应模型的 50 维组谱坐标联合拟合一次 UMAP，每列共用同一视野。每个点为一个至少含 20 个细胞的供体 × 状态组合。每列 1,142 点。真实组只纳入一次。无年龄和状态标签参与降维。若有随机重复，固定展示首次推理（种子 42）。度量在原有高维组谱或 PCA 上计算，不使用 UMAP 坐标。

默认以 PCA 初始化，输出目录为 output/summary/scheme1/EVAL_ID/umap_模型数_pca。最后追加 spectral 可复现最初的谱初始化设置，输出目录为 output/summary/scheme1/EVAL_ID/umap_模型数，包含 PDF、SVG、PNG、coordinates.tsv 和来源记录 manifest.json。模型集合改变时重新联合拟合，不能跨不同版本叠加二维坐标。manifest 记录每个方向的邻接图连通分量，不将分量之间的空白解释为定量差距。

如果前六个模型由名为 eval_EVAL_ID 的 tmux 作业运行，且将退出码写入 console.log，可用 `bash model/benchmark/profile_umap/finish.sh TRAIN_ID EVAL_ID REPS` 串联后处理。REPS=0 只画六模型图，1 或 3 则在核验已完成结果后继续 scDiffusion-X 并分别出六模型与七模型图。工具不会自行启动训练。

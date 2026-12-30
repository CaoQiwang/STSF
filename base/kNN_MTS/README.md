# kNN-MTS · 相同骨干的可插拔检索

[Zhang 等的论文](https://arxiv.org/pdf/2505.11625) 第 III 节、实验设置及表 III · [作者代码](https://github.com/hlhang9527/KNN-MTS/tree/3aee305340c565166ecb0c8c4fb352a7943b22cd) · [本项目实现](knn.py)

目的是在既定 96 步输入和 96 步输出上比较同一骨干的增强收益。采用论文更换编码器的实验思路，保留每个站点的骨干表示、跨站全局库、原尺度历史后续、平方 L2、距离 softmax 和插值。原论文主模型 HSTEncoder 读取一周 2016 步历史，原表关注第 3、6、12 步，未将这套额外输入引入配对实验。结果应标成 kNN-MTS（同骨干适配），不能声称复现 HSTEncoder 原表。

## 编码器与近邻

| 骨干 | 键的定义 | 维数 |
|---|---|---:|
| DLinear | 预测头之前的季节分量和趋势分量拼接。用原实现 25 步移动平均，无可训练的中间层 | 192 |
| GRU | 最后隐藏状态 | 64 |
| iTransformer | 每个站的末层编码器输出，取投影头输入 | PEMS08 为 512，PEMS04 为 1024 |
| STGCN | 最后一次门控后，输出矩阵之前的站点向量 | 128 |
| STAEformer | 混合投影前的 96 个隐状态做时间均值，保留站点维 | 152 |

每个训练起点和站点共同构成一条键值对。按起点在前、站点在后的同一个顺序展平，库内只包含训练期完整 96+96 片段。PEMS08 有 1,788,740 条，PEMS04 有 3,071,228 条。检索允许来自任意站、任意时刻，不做同站或相同时刻过滤。

- 论文版用式 2 和式 3，K=50、T=1，检索权重 `0.2/(0.2+近邻平均平方距离)`。
- 仓库版按 [test.py](https://github.com/hlhang9527/KNN-MTS/blob/3aee305340c565166ecb0c8c4fb352a7943b22cd/test.py)、[base_tsf_runner.py](https://github.com/hlhang9527/KNN-MTS/blob/3aee305340c565166ecb0c8c4fb352a7943b22cd/basicts/runners/base_tsf_runner.py) 和 [knn_model.py](https://github.com/hlhang9527/KNN-MTS/blob/3aee305340c565166ecb0c8c4fb352a7943b22cd/basicts/runners/knn_model.py) 的公开默认值，K=20、T=0.1、固定检索权重 0.75。按其融合逻辑独立实现，不使用脚本里依赖测试标签的绘图样本筛选。
- 同等融合预算下先报告 K=50、T=1。kNN-T 另外用全验证集非零目标上的单独记忆 MAE 从 0.01、0.1、1、10、100、1000 选 T，所有站和预测步共享。温度变体是额外的强化对照。

[作者的索引实现](https://github.com/hlhang9527/KNN-MTS/blob/3aee305340c565166ecb0c8c4fb352a7943b22cd/basicts/runners/index_builder.py) 支持 FAISS 近似检索。本版采用 CPU FAISS IVF-Flat 和 HNSW 粗量化。iTransformer 只在候选生成时使用训练库上拟合的 128 维 PCA，最终在原维度重新计算平方距离。抽样 128 个验证查询做全库分块穷举，记录编号召回和处于精确第 50 名半径内的比例。探测列表数从 32 逐步增到 256，半径覆盖达到 98% 即停止，低于 95% 拒绝该运行。检索仍有近似误差，索引构造也可能受并行顺序影响。

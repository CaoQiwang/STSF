# GTR 在 STSF 上的复现

## 复现范围

- **GTR-MLP**。使用 [GTR 论文表 6](https://proceedings.iclr.cc/paper_files/paper/2026/file/7a3284ce53f620d244fca0c79d94c478-Paper-Conference.pdf) 与作者的 [PEMS04](upstream/scripts/pems04.sh)、[PEMS08](upstream/scripts/pems08.sh) 配置。保留 288 步周期表、512 维 MLP、共享 2 × 25 卷积、检索分支 dropout 0.1、输出 dropout 0、批量 32 和初始学习率 0.003。按原配置，仅 PEMS08 开启窗口归一化。两个数据集都训练 24→24、48→48 和 96→96。
- **GTR-iTransformer**。在两个 96→96 任务上使用作者的 [GTRiTransformer](upstream/models/GTRiTransformer.py)，骨干配置取自项目中同任务的 iTransformer。4 层、8 头、dropout 0.1，均关闭窗口归一化，PEMS04 的隐藏及前馈维度 1024、批量 32、学习率 0.0005，PEMS08 对应 512、16、0.001。保留项目的无掩码 SDPA 与训练 BF16 autocast。作者[消融脚本](upstream/scripts/GTRiTransformer.sh)中 PEMS04 为 3 层、512 维。这里优先保持与项目未增强骨干可比。GTR 的周期参数、卷积和骨干一起训练。

## 实现和协议

GTR 来自 [macovaseas/GTR 固定提交](https://github.com/macovaseas/GTR/tree/d94161906151bdc0c94f4d21c2b0ca356aeb3135)，保留 [Apache 2.0 许可](upstream/LICENSE)、[上游文件摘要](upstream/SOURCE.sha256)和[导入路径补丁](upstream/STSF.patch)。[模型适配器](model.py)从历史末步的日内时刻推算首个预测步相位，等价于作者 [Dataset_PEMS](https://github.com/macovaseas/GTR/blob/d94161906151bdc0c94f4d21c2b0ca356aeb3135/data_provider/data_loader.py) 的 `cycle_index[s_end]`。查表只依赖日内时刻，周期表由训练梯度更新。验证和测试冻结参数。预测时不读取目标流量。

[统一协议](../visifold_benchmark/shared.py)按原始时间轴的 60%、80% 切点分段，在段内独立取完整的历史和预测窗，步长为 1。只用训练段全局流量均值和标准差。GTR 作者的 PEMS 脚本使用固定历史 96、逐站标准化、段外历史、MSE、30 轮和耐心 5。本目录统一到 STSF 的历史长度、切分、归一化、损失、选轮和评分，因此不宜直接与论文原数值做差。

请仅在已授权的 Linux 科研服务器上运行。将环境变量 `STSF_SERVER_HOST` 设为指定服务器的主机名，并通过 `CUDA_VISIBLE_DEVICES` 明确指定已协调的训练卡。跨实验核验脚本依赖先前生成的基线记录，仓库不附带运行目录、权重或机器专用排队脚本。

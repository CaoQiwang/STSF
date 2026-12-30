# RAFT、DLinear 与 iTransformer 的 PEMS 实验

## 代码来源与配置

| 模型 | 配置选择 | 批大小 | 初始学习率 |
|---|---|---:|---:|
| [RAFT](../RAFT/model.py) | 原仓库三尺度、20 个候选、温度 0.1，输入与检索分支使用共享线性层 | 32 | 0.0001 |
| [DLinear](../DLinear/model.py) | 25 点移动平均，边界重复填充，两个独立线性映射跨站点共享 | 32 | 0.001 |
| [iTransformer](../iTransformer/model.py) PEMS04 | 4 层、8 头，隐藏和前馈维度均为 1024，关闭窗口归一化 | 32 | 0.0005 |
| iTransformer PEMS08，24 步 | 2 层、8 头，维度 512，开启窗口归一化 | 32 | 0.0001 |
| iTransformer PEMS08，48 和 96 步 | 4 层、8 头，维度 512，关闭窗口归一化 | 16 | 0.001 |

- **RAFT** 使用 [Han 等人的 ICML 2025 实现](https://github.com/archon159/RAFT/tree/bfe2320f5d719d1e2a024330de3410b370bbb2a9)，保留 MIT 许可、原始预测器和检索器。上游预测器仅修改了导入路径。按 4、2、1 个时间点分组平均，用该尺度最后一组作偏移量，展平所有站点与时间点计算相关性。在每个尺度从所有完整训练窗中检索最相似的 20 个起点，用温度 0.1 的 softmax 汇总对应的训练段后续轨迹。候选的后续轨迹单独去除末组偏移。训练时屏蔽所有与当前历史或预测段重叠的候选，即两个窗口起点相距至少 2H。训练检索可以使用同一训练段中位于后方且无重叠的候选。验证和测试候选仅来自固定训练段。检索缓存留在显存，测试检索延迟至验证选轮完成后。优化版先汇总重复位置再展开，不改变近邻含义。原版两处形状断言含元组，Python 会提示断言恒真，适配器、预检和训练循环另行检查形状与窗口数。
- **DLinear** 使用 [LTSF-Linear](https://github.com/cure-lab/LTSF-Linear/tree/0c113668a3b88c4c4ee586b8c5ec3e539c4de5a6) 的原始 `models/DLinear.py`，保留 Apache 2.0 许可。采用共享参数模式。学习率固定为本次设置，未按测试结果选择。
- **iTransformer** 提取自 [THUML 实现](https://github.com/thuml/iTransformer/tree/c2426e68ca13f74aaec08045c5c724d8ad328124)，保留 MIT 许可。随附官方 [PEMS04](../iTransformer/upstream/iTransformer_04.sh) 和 [PEMS08](../iTransformer/upstream/iTransformer_08.sh) 配置供查阅。每个传感器的完整序列形成一个 token。按各数据集和输出长度使用作者的层数、维度、归一化、批大小和学习率，历史长度从固定 96 调整为 H。保留原始嵌入、编码器、输出层，等价替换无掩码注意力为 PyTorch SDPA，训练启用 BF16 自动混合精度，dropout 为 0.1，激活为 GELU。
- [预检](preflight.py)在每组训练前的统一检查阶段，用来自训练和验证段的子集对照上游输出、梯度、混批与单独推理。另有[完整训练库核查](check_bank.py)，用每组前 12 个验证起点与原始 RAFT 检索器对照，使用固定初始化，不读取测试标签。

请仅在已授权的 Linux 科研服务器上运行。将环境变量 `STSF_SERVER_HOST` 设为指定服务器的主机名，并通过 `CUDA_VISIBLE_DEVICES` 明确指定已协调的训练卡。跨实验核验脚本依赖先前生成的基线记录，仓库不附带运行目录、权重或机器专用排队脚本。

# STSF · VisiFold 复现

[实验口径](PROTOCOL.md) · [数据及代码核验](verification.json) · [论文](https://arxiv.org/html/2603.11816v1) · [上游固定版本](https://github.com/PlanckChang/VisiFold/tree/cc035f7e803ca793b132bec3a834e8e2b39a9f99)

**仅在科研服务器运行。** 本机允许编辑、同步与查看结果。STSF 的启动脚本会拒绝 macOS，正式训练和评测须显式指定已协调的服务器 GPU。没有默认卡号、定时任务、自动回退或自动占卡逻辑。vendor 下是上游原件，仅供导入与核对，不直接执行原训练入口。

## 先准备，再按分配的卡手动启动

进入服务器 STSF/reproductions/VisiFold 目录，使用配好 NumPy 和 PyTorch 的解释器。必要时通过 PYTHON_BIN 指定解释器的绝对路径。

- 只做 CPU 核对时，执行 `bash server_check.sh`。可在命令末尾传入固定版本的官方 ZIP，额外核对模型代码和两份数据。此命令显式隐藏 GPU，不训练、不更新权重、不计算训练后模型的测试得分。
- 获得卡位后，执行 `bash server_suite.sh <已协调的卡号>`，将占位符替换成一张服务器 GPU 的数字编号。该脚本顺序执行 PEMS08、PEMS04 的完整训练、测试和重复轨迹损失重加权对照。只跑 24 → 24，种子 42，默认不加载本地检查点。服务器中同一任务若有断点将从最近保存的整轮继续。每个任务完成后刷新 results/RESULTS.md。
- 额外的 36、48 步配置保留在 params.json，未纳入默认队列。训练用 run.py 的 --horizons、--datasets、--seed、--variant 指定。evaluate.py 读取已完成任务目录，使用 --split valid 可以单独输出验证段评估。不要并发运行相同的输出任务。

## 数据与实现

原始文件位于 ../../data/PEMS04/PEMS04.npz 与 ../../data/PEMS08/PEMS08.npz。训练只从原文件读取流量。日内时刻和星期根据时间索引还原，上游两地的文件起点编码均为 0。原占有率、速度仅用于核查重复条件。

直接使用 [vendor](vendor) 中的模型、数据集类和评价函数，遵循 [MIT 许可](vendor/LICENSE)。保留官方代码所用 6/2/2 切分、每段独立滑窗、训练段缩放、批训练和早停设置。上游六组 PeMS 配置由 YAML 转存为 JSON，并按原 CLI 覆盖实际输入输出长度。PEMS08 在 24 步时以官方代码 0.3 的遮挡率为准，论文表 VIII 为 0.2。

用固定随机种子、独立打乱生成器和向量化索引替代随机抽种子及多进程读取。跳过仅用于打印结构的前向计算。损失在流量原始单位上计算。验证采用逐批 Huber 均值，正式评分忽略零标签，用 float64 累积并比对官方 float32 指标。环境、随机流和论文未披露的种子可能造成数值差异。

每次运行在 runs 下按数据集、步长、种子、变体保存 best.pt、last.pt、epochs.csv 和 config.json。测试目录中 metrics.csv 为组别指标，horizons.csv 为逐步指标，blocks.csv 按目标时刻每 24 小时分块，stations.csv 为各站指标，contexts.csv 为历史和未来窗口匹配情况，api.csv 为上游指标。

[官方 ZIP](https://codeload.github.com/PlanckChang/VisiFold/zip/cc035f7e803ca793b132bec3a834e8e2b39a9f99) 仅用于初始化核验，正式训练不需要联网。不同版本结果放在不同目录，保留服务器端日志与权重。

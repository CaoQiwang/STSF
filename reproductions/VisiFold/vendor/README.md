# VisiFold: Long-Term Traffic Forecasting via Temporal Folding Graph and Node Visibility

## Usage

```bash
conda create -n visifold python=3.10 -y
conda activate visifold
pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple  --trusted-host pypi.tuna.tsinghua.edu.cn
bash train_main_exp.sh
```

**Example of individual training command:**

```bash
python train.py -d pems04 -i 24 -o 24 -m "pems04-24"
```

## Abstract

Traffic forecasting is a cornerstone of intelligent transportation systems. While existing research has made significant progress in short-term prediction, long-term forecasting remains a largely uncharted and challenging frontier. Extending the prediction horizon intensifies two critical issues: escalating computational resource consumption and increasingly complex spatial-temporal dependencies. Current approaches, which rely on spatial-temporal graphs and process temporal and spatial dimensions separately, suffer from snapshot-stacking inflation and cross-step fragmentation. To overcome these limitations, we propose VisiFold. Our framework introduces a novel temporal folding graph that consolidates a sequence of temporal snapshots into a single graph. Furthermore, we present a node visibility mechanism that incorporates node-level masking and subgraph sampling to overcome the computational bottleneck imposed by large node counts. Extensive experiments show that VisiFold not only drastically reduces resource consumption but also surpasses existing baselines in long-term forecasting tasks. Remarkably, even with a high mask ratio of 80%, VisiFold maintains its performance advantage. By effectively breaking the resource constraints in both temporal and spatial dimensions, our work paves the way for more accurate long-term traffic forecasting.

## Installation

- python = 3.10.10
- pip install -r requirements.txt

```text
numpy==1.24.3
pandas==2.2.1
PyYAML==6.0.1
torch==2.0.0
torchinfo==1.8.0
```

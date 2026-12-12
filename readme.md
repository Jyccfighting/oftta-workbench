# OFTTA 跨人活动识别实验工作台

OFTTA（无需优化的测试时适应）用于识别不同受试者的活动。评估时，先用其他受试者的数据训练模型，再把一名未参与训练的受试者留作测试对象。本项目基于 [OFTTA 论文的官方实现](https://github.com/Claydon-Wang/OFTTA)，集成了[实验工作台](https://github.com/CelestiaYu/oftta-workbench)和四项扩展。 [原论文（IMWUT/UbiComp 2024）](https://arxiv.org/abs/2310.18562)

## 安装原版复现环境

在项目根目录运行以下命令。Conda 解析依赖可能需要几分钟。

```bash
conda create -y -n oftta python=3.9
conda activate oftta
pip install -r requirements.txt
```

## 准备数据和模型

| 所需文件 | 放置位置 |
| --- | --- |
| [预处理后的 UCI-HAR、Opportunity 和 UniMiB-SHAR 数据集](https://drive.google.com/drive/folders/1Y8jLalh2IFCf0lcG8bivTpTylbkdeoNr?usp=sharing) | `data/` |
| [论文表 4 使用的预训练模型权重](https://drive.google.com/drive/folders/1_GR6W0va5kd25aU2n21myKfhTY17V3F3?usp=share_link) | `ckpt/` |

数据预处理沿用 [GILE](https://github.com/Hangwei12358/cross-person-HAR)。用上述权重就可以运行原版复现和工作台。如需从头训练，可参考 [DG_HAR](https://github.com/Claydon-Wang/DG_HAR)。

## 复现论文实验

在项目根目录运行作者提供的脚本，执行论文表 4 对应的留一受试者适应实验。

```bash
bash adapt.sh
```

## 使用实验工作台

工作台可通过本地网页或命令行运行基线和四项扩展，直接读取 `data/` 和 `ckpt/` 中已有的数据和权重。启动步骤和命令行参数见[工作台使用说明](docs/oftta-workbench.md)。

四项扩展分别是时间相关归一化、传感器故障保护、跨批图纠错和佩戴方向校准。前三项支持上述三个数据集，佩戴方向校准支持 UCI-HAR。详见[四项优化的入门说明](docs/oftta-innovations-beginner.md)和[实验记录及消融命令](docs/oftta-innovations.md)。

## 支持的测试时适应算法

项目包含论文对照实验使用的测试时适应方法。

| 方法 | 论文 | 会议 |
| --- | --- | --- |
| PL | [伪标签：一种面向深度神经网络的简单高效半监督学习方法](https://www.researchgate.net/publication/280581078_Pseudo-Label_The_Simple_and_Efficient_Semi-Supervised_Learning_Method_for_Deep_Neural_Networks) | ICML 研讨会 2013 |
| SHOT | [源假设迁移：无需访问源数据的无监督域适应](https://arxiv.org/abs/2002.08546) | ICML 2020 |
| BN | [通过协变量偏移适应提升模型对常见数据损坏的鲁棒性](https://arxiv.org/abs/2006.16971) | NeurIPS 2020 |
| TENT | [通过熵最小化进行完全测试时适应](https://openreview.net/forum?id=uXl3bZLkr3c) | ICLR 2021 |
| T3A | [用于模型无关域泛化的测试时分类器调整模块](https://openreview.net/forum?id=e_yvNqkJKAW) | NeurIPS 2021 |
| TAST | [利用近邻信息和自训练进行测试时适应](https://arxiv.org/abs/2207.10792) | ICLR 2023 |
| SAR | [面向真实动态环境的稳定测试时适应](https://openreview.net/forum?id=g2YraF75Tj) | ICLR 2023 |

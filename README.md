# OFTTA 跨人活动识别系统

本地 FastAPI + Vue 工作台。它使用论文作者提供的数据和 CNN 权重运行留一受试者适应（LOOA），并在同一实验中比较 ERM 和所选适应方法。

## 来源与署名

本项目是对 OFTTA 的可视化复现。原论文 [*Optimization-Free Test-Time Adaptation for Cross-Person Activity Recognition*](https://arxiv.org/abs/2310.18562)。

`backend/algorithm/` 中的 CNN 和测试时适应算法基于 [OFTTA](https://github.com/Claydon-Wang/OFTTA) 代码移植。本项目实现了用于运行和比较这些算法的 FastAPI 后端与 Vue 工作台。

## 下载数据集和模型权重

克隆后，在包含 `start.ps1` 的项目根目录下准备数据和模型。下载入口来自 [OFTTA 官方 README](https://github.com/Claydon-Wang/OFTTA#har-dataset)。

| 下载内容 | 解压到 |
| --- | --- |
| [预处理后的 HAR 数据集](https://drive.google.com/drive/folders/1Y8jLalh2IFCf0lcG8bivTpTylbkdeoNr?usp=sharing) | `backend/data/` |
| [预训练 CNN 权重](https://drive.google.com/drive/folders/1_GR6W0va5kd25aU2n21myKfhTY17V3F3?usp=share_link) | `backend/model/` |

如果目录还未创建，先新建再解压。保留原始文件名，以 UCI-HAR 的受试者 0 为例，可以放在以下位置。

```text
backend/data/uci/ucihar_domain_0_wd.data
backend/model/uci/cnn/0/uci_0_checkpoint.pth
```

平台会递归搜索这两个目录，因此可以保留 Google Drive 解压后的外层目录。每个所需文件名在对应目录下只应出现一次。运行某个数据集的完整对照时，请下载该数据集的全部受试者数据和检查点。

## 启动

在根目录下执行：

```powershell
python -m venv .venv
& ./.venv/Scripts/python.exe -m pip install -r backend/requirements.txt
./start.ps1
```

已安装依赖后，直接运行 `./start.ps1`。默认地址为 [127.0.0.1:8765](http://127.0.0.1:8765)，接口说明位于 [Swagger UI](http://127.0.0.1:8765/docs)。用 `-Port 8894` 改端口，用 `-Python` 指定已有 Python。

## 工作台

| 页面 | 操作 |
| --- | --- |
| 实时推理 | 选择目标域和适应方法，单批或连续运行。查看准确率、宏 F1 趋势和 OFTTA 支持集。同页查看源域与目标域的活动分布。 |
| 算法对照 | 比较同一批已处理窗口上的准确率、宏 F1、纠正与退化、推理耗时和混淆矩阵。与论文数据进行对比。 |
| 实验记录 | 打开网页或命令行运行，查看已提交批次，或导出完整 JSON。 |

## 命令行

默认采用作者公开脚本的设置。实时推理页可通过「作者配置」和「论文对照」重新填入参数。论文对照使用正文给出的批量和超参数，种子 1、2、3 可分别运行并对照论文的三次均值。

| 设置 | UCI / OPPO / UniMiB 测试批量 | 顺序与种子 | 梯度优化学习率 | OFTTA 顶层先验 | TAST 系列近邻数 |
| --- | --- | --- | --- | --- | --- |
| 作者配置 | 180 / 1000 / 220 | 文件顺序，10 | 0.001 | 0.99 | 1 |
| 论文对照 | 180 / 220 / 1000 | 随机顺序，1、2、3 | 0.01 | 1.0 | 8 |

从根目录执行下面的示例。重复 `--algorithm` 可以对同一输入比较多个方法。ERM 始终参与。

```powershell
Push-Location backend
try {
    & ../.venv/Scripts/python.exe -B -m workbench.cli --dataset uci --target 1 --algorithm OFTTA --algorithm TENT --preset paper --seed 1
} finally {
    Pop-Location
}
```

用 `--preset author` 采用作者脚本配置，用 `--author-batch` 单独覆盖批量大小。显式命令行参数可以覆盖预设。同一实验中的所有算法使用同一批量大小和窗口顺序。论文对照沿用公开实现的算法代码和优化器选择，包括 SAR 的 SAM 更新和 TAST-BN 的支持集上限。

## 文件结构

```text
platform/
  start.ps1
  backend/
    algorithm/          作者的 CNN、TTA 方法和 CPU 适配
    data/               UCI、OPPO、UniMiB 预处理数据
    model/              各目标域的预训练检查点
    result/             实验记录 workbench.sqlite3
    workbench/
      main.py           ASGI 应用入口
      cli.py            命令行入口
      api/              HTTP 路由和论文参考值
      domain/           数据目录、输入参数、窗口读取
      inference/        模型执行和在线指标
      services/         实验调度和批次提交
      storage/          SQLite 和记录查询
  frontend/
    index.html
    src/
      api/              HTTP 客户端
      state/            当前实验与轮询
      views/            实时推理、算法对照、实验记录
      components/       趋势、源域数据、混淆矩阵等组件
    styles/             布局与可视化样式
    vendor/             Vue 运行时及许可
```

网页和命令行写入同一个结果库。可用 `OFTTA_RESULT_DB` 或命令行的 `--output-db` 指定其他数据库。旧版记录原样保存在 `backend/result/runs.sqlite3`。单进程服务内，暂停和结束在批次边界生效，预测与该批指标在一次事务内提交。服务退出后的已提交批次仍可查阅。

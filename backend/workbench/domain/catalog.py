"""Datasets and adaptation methods available in the supplied author checkout."""
from dataclasses import dataclass
from pathlib import Path

BACKEND = Path(__file__).resolve().parents[2]
ORIENTATION_METHOD = "OFTTA-ORIENTATION"
OFTTA_VARIANTS = {
    "OFTTA-TEMPORAL": {"temporal_stats": True},
    "OFTTA-FAULT": {"fault_guard": True},
    "OFTTA-GRAPH": {"prototype_readout": "graph"},
    ORIENTATION_METHOD: {},
}

@dataclass(frozen=True)
class Dataset:
    title: str
    prefix: str
    domains: tuple[str, ...]
    shape: tuple[int, int]
    rate: int
    activities: tuple[str, ...]
    channels: tuple[str, ...]
    author_batch: int

def axes(*groups):
    return tuple(f"{group} {axis}" for group in groups for axis in "XYZ")

oppo_body = axes("加速度", "陀螺仪", "磁场")
oppo_shoe = axes("欧拉角", "导航系加速度", "鞋体系加速度", "鞋体系角速度", "导航系角速度") + ("罗盘",)
oppo_channels = tuple(f"{position} · {channel}" for position, channels in (
    ("背部", oppo_body), ("右上臂", oppo_body), ("右前臂", oppo_body),
    ("左上臂", oppo_body), ("左前臂", oppo_body), ("左鞋", oppo_shoe), ("右鞋", oppo_shoe),
) for channel in channels)

DATASETS = {
    "uci": Dataset("UCI-HAR", "ucihar", tuple("01234"), (128, 9), 50,
                   ("行走", "上楼", "下楼", "坐下", "站立", "躺卧"),
                   axes("身体加速度", "陀螺仪", "总加速度"), 180),
    "oppo": Dataset("OPPORTUNITY", "oppor", ("S1", "S2", "S3", "S4"), (30, 77), 30,
                    ("开门 1", "开门 2", "关门 1", "关门 2", "开冰箱", "关冰箱", "开洗碗机",
                     "关洗碗机", "开抽屉 1", "关抽屉 1", "开抽屉 2", "关抽屉 2", "开抽屉 3",
                     "关抽屉 3", "清洁桌面", "喝水", "切换开关"), oppo_channels, 1000),
    "unimib": Dataset("UniMiB-SHAR", "shar", tuple("1235"), (151, 3), 50,
                      ("StandingUpFS", "StandingUpFL", "Walking", "Running", "GoingUpS", "Jumping",
                       "GoingDownS", "LyingDownFS", "SittingDown", "FallingForw", "FallingRight",
                       "FallingBack", "HittingObstacle", "FallingWithPS", "FallingBackSC", "Syncope",
                       "FallingLeft"), axes("加速度"), 220),
}

METHODS = {
    "ERM": "source", "BN": "norm", "T3A": "t3a", "TENT": "tent", "PL": "pl", "SHOT": "shot",
    "SAR": "sar", "TAST": "tast", "TAST-BN": "tast_bn", "OFTTA": "oftta",
    **dict.fromkeys(OFTTA_VARIANTS, "oftta"),
}
OPTIMIZERS = ("TENT", "PL", "SHOT", "SAR", "TAST", "TAST-BN")
PROTOTYPES = ("T3A", "TAST", "TAST-BN", "OFTTA", *OFTTA_VARIANTS)

def dataset_for_domain(dataset, domain):
    spec = DATASETS.get(dataset)
    if spec is None or domain not in spec.domains:
        raise ValueError("数据集或受试者不存在")
    return spec

"""Shared experiment inputs for HTTP and CLI."""
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .catalog import DATASETS, METHODS, ORIENTATION_METHOD, dataset_for_domain

PAPER_BATCHES = {"uci": 180, "oppo": 220, "unimib": 1000}


def preset_parameters(dataset: str, preset: Literal["author", "paper"]):
    if preset == "paper":
        return {"batch_size": PAPER_BATCHES[dataset], "seed": 1, "order": "shuffle",
                "support_limit": 25, "source_prior": .1, "source_top_prior": 1.,
                "learning_rate": .01, "tast_neighbors": 8}
    return {"batch_size": DATASETS[dataset].author_batch, "seed": 10, "order": "file",
            "support_limit": 25, "source_prior": .1, "source_top_prior": .99,
            "learning_rate": .001, "tast_neighbors": 1}


AUTHOR_DEFAULTS = preset_parameters("uci", "author")


def author_batch(values):
    dataset = values.get("dataset", "uci")
    return DATASETS.get(dataset, DATASETS["uci"]).author_batch


class ExperimentConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    dataset: str = "uci"
    target: str = "0"
    algorithms: tuple[str, ...] = ("OFTTA",)
    batch_size: int = Field(default_factory=author_batch, ge=1, le=1000)
    seed: int = Field(AUTHOR_DEFAULTS["seed"], ge=0, le=2**32 - 1)
    order: Literal["file", "shuffle", "reverse"] = AUTHOR_DEFAULTS["order"]
    support_limit: int = Field(AUTHOR_DEFAULTS["support_limit"], ge=1, le=100)
    source_prior: float = Field(AUTHOR_DEFAULTS["source_prior"], gt=0, le=1)
    source_top_prior: float = Field(AUTHOR_DEFAULTS["source_top_prior"], gt=0, le=1)
    learning_rate: float = Field(AUTHOR_DEFAULTS["learning_rate"], gt=0, le=1)
    tast_neighbors: int = Field(AUTHOR_DEFAULTS["tast_neighbors"], ge=1, le=100)
    stream_fault: Literal["none", "dropout", "stuck", "spike"] = "none"
    orientation_axis: Literal["tilt", "yaw"] = "tilt"
    orientation_degrees: float = Field(0, ge=-180, le=180)

    @model_validator(mode="after")
    def check_protocol(self):
        dataset_for_domain(self.dataset, self.target)
        unknown = set(self.algorithms) - METHODS.keys()
        if unknown:
            raise ValueError("未知算法：" + "、".join(sorted(unknown)))
        if self.source_prior > self.source_top_prior:
            raise ValueError("OFTTA 首层源统计权重不能大于顶层")
        if ORIENTATION_METHOD in self.algorithms and self.dataset != "uci":
            raise ValueError("佩戴方向校准需要 UCI-HAR 的站立窗口和九个惯性通道")
        if self.orientation_degrees and ORIENTATION_METHOD not in self.algorithms:
            raise ValueError("请先选择 OFTTA-ORIENTATION，再设置模拟佩戴角度")
        return self

    @property
    def methods(self):
        return tuple(dict.fromkeys(("ERM", *self.algorithms)))

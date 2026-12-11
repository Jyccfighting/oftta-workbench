"""HTTP routes for the Vue workbench and saved experiments."""
from dataclasses import asdict
import json
from pathlib import Path
from typing import Literal, Optional

from fastapi import APIRouter, Query, Request
from fastapi.responses import StreamingResponse

from ..domain.catalog import DATASETS, METHODS
from ..domain.config import ExperimentConfig, preset_parameters
from ..domain.signals import checkpoint, group_summary, matching_windows, waveform
from ..services.error_analysis import summarize_errors
from ..storage.records import encode, oftta_snapshot

router = APIRouter(prefix="/api")
PAPER = Path(__file__).with_name("paper_results.json")


@router.get("/catalog")
def catalog():
    return {
        "datasets": {key: asdict(spec) for key, spec in DATASETS.items()},
        "algorithms": list(METHODS),
        "presets": {name: {dataset: preset_parameters(dataset, name) for dataset in DATASETS}
                    for name in ("author", "paper")},
    }


@router.get("/data/{dataset}")
def distribution(dataset: str, target: str):
    spec = DATASETS.get(dataset)
    weights = checkpoint(dataset, target)
    return {"target": target, "checkpoint": weights.name,
            "domains": [{**group_summary(dataset, domain), "role": "target" if domain == target else "source"}
                        for domain in spec.domains]}


@router.get("/data/{dataset}/{domain}/windows")
def windows(dataset: str, domain: str, activity: Optional[int] = None, offset: int = Query(0, ge=0),
            limit: int = Query(24, ge=1, le=100)):
    return matching_windows(dataset, domain, activity, offset, limit)


@router.get("/data/{dataset}/{domain}/signal/{index}")
def signal(dataset: str, domain: str, index: int):
    return waveform(dataset, domain, index)


@router.get("/paper/{dataset}/{domain}")
def paper(dataset: str, domain: str):
    table = json.loads(PAPER.read_text(encoding="utf-8"))
    return table[dataset][domain]


@router.post("/runs", status_code=201)
def create(request: Request, config: ExperimentConfig):
    return request.app.state.experiments.create(config)


@router.get("/runs")
def history(request: Request, limit: int = Query(40, ge=1, le=100)):
    return request.app.state.records.history(limit)


@router.get("/runs/{key}")
def run(request: Request, key: str, after: int = Query(0, ge=0)):
    records = request.app.state.records
    current = records.get(key)
    # Bound the timeline to the same committed snapshot as progress.
    return {"run": current, "timeline": records.timeline(key, after, current["batches"])}


@router.post("/runs/{key}/{action}")
def control(request: Request, key: str, action: Literal["play", "step", "pause", "stop"]):
    return request.app.state.experiments.control(key, action)


@router.get("/runs/{key}/batches/{number}")
def batch(request: Request, key: str, number: int):
    return request.app.state.records.batch(key, number)


@router.get("/runs/{key}/batches/{number}/adaptation")
def adaptation(request: Request, key: str, number: int):
    batch_record = request.app.state.records.batch(key, number)
    snapshot = oftta_snapshot(batch_record["metrics"])
    if snapshot is None:
        raise KeyError("这批没有 OFTTA 适应状态")
    return snapshot


@router.get("/runs/{key}/shared-errors")
def shared_errors(request: Request, key: str, minimum: Optional[int] = Query(None, ge=2),
                  mode: Literal["any", "same"] = "any", activity: Optional[int] = Query(None, ge=0),
                  predicted: Optional[int] = Query(None, ge=0), offset: int = Query(0, ge=0),
                  limit: int = Query(12, ge=1, le=50),
                  algorithms: Optional[list[str]] = Query(None, alias="algorithm")):
    records = request.app.state.records
    current = records.get(key)
    available = list(current["metrics"])
    methods = available
    if algorithms is not None:
        unknown = set(algorithms) - set(available)
        if unknown:
            raise ValueError("该实验没有这些算法的预测结果：" + "、".join(sorted(unknown)))
        methods = [name for name in available if name in algorithms]
    methods_count = len(methods)
    if methods_count < 2:
        raise ValueError("请选择至少两种有预测结果的算法")
    threshold = minimum if minimum is not None else (methods_count if algorithms is not None else methods_count // 2 + 1)
    if threshold > methods_count:
        raise ValueError("判错算法门槛不能超过本实验的算法数")
    return summarize_errors(records, current, threshold, mode, activity, predicted, offset, limit, methods=methods)


@router.get("/runs/{key}/export")
def export(request: Request, key: str):
    records = request.app.state.records
    current = records.get(key)

    def stream():
        yield '{"run":' + encode(current) + ',"batches":['
        for number in range(1, current["batches"] + 1):
            yield ("," if number > 1 else "") + encode(records.batch(key, number))
        yield "]}"

    return StreamingResponse(stream(), media_type="application/json",
                             headers={"Content-Disposition": f'attachment; filename="oftta-{key[:12]}.json"'})

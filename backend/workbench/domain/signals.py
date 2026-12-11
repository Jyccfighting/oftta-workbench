"""Read the packaged sensor arrays and apply the author evaluation windowing."""
from functools import lru_cache

import numpy as np

from data_processing.orientation import standing_calibration_split
from .. import PROJECT_ROOT
from .catalog import BACKEND, ORIENTATION_METHOD, dataset_for_domain


@lru_cache(maxsize=32)
def asset(folder, filename):
    roots = (BACKEND / folder, PROJECT_ROOT / ("ckpt" if folder == "model" else folder))
    for root in roots:
        matches = list(root.rglob(filename))
        if len(matches) > 1:
            raise ValueError(f"{root} 中发现多个 {filename}")
        if matches:
            return matches[0]
    raise ValueError(f"找不到 {filename}，已搜索 {roots[0]} 和 {roots[1]}")


def checkpoint(dataset, domain):
    dataset_for_domain(dataset, domain)
    return asset("model", f"{dataset}_{domain}_checkpoint.pth")


@lru_cache(maxsize=13)
def load_domain(dataset, domain):
    spec = dataset_for_domain(dataset, domain)
    path = asset("data", f"{spec.prefix}_domain_{domain}_wd.data")
    values, labels, domain_ids = np.load(path, allow_pickle=True)[0]
    labels = np.asarray(labels).reshape(-1)
    if len(labels) != len(values) or not np.all(np.asarray(domain_ids) == spec.domains.index(domain)):
        raise ValueError(f"{path.name} 的受试者标识或样本数异常")
    if dataset == "oppo":
        # The author loader selects 30 readings at stride 15 and labels from the last reading.
        width, _ = spec.shape
        starts = np.arange(0, len(labels) - width + 1, 15)
        last = labels[starts + width - 1]
        values = values[starts[last > 0, None] + np.arange(width)]
        labels = last[last > 0] - 1
    expected_shape = (len(labels), 453) if dataset == "unimib" else (len(labels), *spec.shape)
    if values.shape != expected_shape or not np.isin(labels, range(len(spec.activities))).all():
        raise ValueError(f"{path.name} 的输入形状或活动标签异常")
    values = np.ascontiguousarray(values.reshape(-1, *spec.shape), dtype=np.float32)
    if not np.isfinite(values).all():
        raise ValueError(f"{path.name} 含非有限传感器值")
    labels = labels.astype(np.int64)
    values.setflags(write=False)
    labels.setflags(write=False)
    return values, labels


def experiment_split(config, labels):
    if ORIENTATION_METHOD in config.methods:
        calibration, indices = standing_calibration_split(labels.copy(), 8)
        return calibration, np.asarray(indices)
    return None, np.arange(len(labels))


def group_summary(dataset, domain):
    spec = dataset_for_domain(dataset, domain)
    _, labels = load_domain(dataset, domain)
    return {"domain": domain, "windows": len(labels),
            "counts": np.bincount(labels, minlength=len(spec.activities)).tolist()}


def matching_windows(dataset, domain, activity, offset, limit):
    spec = dataset_for_domain(dataset, domain)
    _, labels = load_domain(dataset, domain)
    if activity is not None and activity not in range(len(spec.activities)):
        raise ValueError("活动标签超出范围")
    indices = np.arange(len(labels)) if activity is None else np.flatnonzero(labels == activity)
    return {"total": len(indices),
            "items": [{"index": int(i), "activity": int(labels[i])} for i in indices[offset:offset + limit]]}


def waveform(dataset, domain, index):
    spec = dataset_for_domain(dataset, domain)
    values, labels = load_domain(dataset, domain)
    if not 0 <= index < len(labels):
        raise KeyError("窗口不存在")
    signal = values[index]
    if dataset == "unimib":
        # The raw 453-vector uses three consecutive axes. The CNN uses the author's reshape.
        signal = signal.reshape(3, 151).T
    return {"index": index, "activity": int(labels[index]), "rate": spec.rate, "series": signal.T.tolist()}

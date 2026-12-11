"""Coordinate live inference with persisted, readable batch snapshots."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from threading import Lock
from typing import Optional

from ..domain.signals import checkpoint, experiment_split, load_domain
from ..inference.runner import InferenceRun


def register(records, config, origin):
    weights = checkpoint(config.dataset, config.target)
    _, labels = load_domain(config.dataset, config.target)
    _, indices = experiment_split(config, labels)
    return records.create(config, weights.name, len(indices), origin)


def execute_batch(records, key, engine):
    entry = records.get(key)
    batch = engine.batch(entry["processed"], entry["batches"] + 1)
    done = batch["end"] == entry["total"]
    records.append(key, batch, done)
    return done


@dataclass
class Job:
    config: object
    engine: Optional[InferenceRun] = None
    mode: str = "idle"


class ExperimentService:
    def __init__(self, records):
        self.records = records
        self.jobs = {}
        self.lock = Lock()
        self.worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="oftta")

    def create(self, config):
        with self.lock:
            if len(self.jobs) >= 8:
                raise ValueError("当前最多保留 8 个活动实验，可完成或结束已有实验")
            entry = register(self.records, config, "web")
            self.jobs[entry["id"]] = Job(config)
        return entry

    def control(self, key, action):
        with self.lock:
            entry = self.records.get(key)
            job = self.jobs.get(key)
            if job is None or entry["status"] == "completed":
                return entry
            if action in ("play", "step") and job.mode == "idle":
                job.mode = action
                self.records.status(key, "running")
                self.worker.submit(self._run, key, job)
            elif action == "pause" and job.mode in ("play", "step"):
                job.mode = "pause"
                self.records.status(key, "pausing")
            elif action == "stop":
                if job.mode == "idle":
                    self._finish(key, "stopped")
                else:
                    job.mode = "stop"
                    self.records.status(key, "pausing")
            return self.records.get(key)

    def _finish(self, key, state, error=None):
        self.records.status(key, state, error)
        del self.jobs[key]

    def _run(self, key, job):
        try:
            while True:
                with self.lock:
                    if job.mode == "stop":
                        self._finish(key, "stopped")
                        return
                    if job.mode == "pause":
                        job.mode = "idle"
                        self.records.status(key, "paused")
                        return
                    single = job.mode == "step"
                if job.engine is None:
                    job.engine = InferenceRun(job.config)
                done = execute_batch(self.records, key, job.engine)
                with self.lock:
                    if done or job.mode == "stop":
                        self._finish(key, "completed" if done else "stopped")
                        return
                    if single or job.mode == "pause":
                        job.mode = "idle"
                        self.records.status(key, "paused")
                        return
        except Exception as exc:
            with self.lock:
                self._finish(key, "failed", f"{type(exc).__name__}: {exc}")

    def close(self):
        with self.lock:
            for key, job in list(self.jobs.items()):
                if job.mode == "idle":
                    self._finish(key, "stopped")
                else:
                    job.mode = "stop"
        self.worker.shutdown(wait=True)

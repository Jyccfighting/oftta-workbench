"""Run an experiment with the same configuration and storage as FastAPI."""
import argparse
import json
from pathlib import Path

from .domain.catalog import DATASETS, METHODS
from .domain.config import ExperimentConfig, preset_parameters
from .inference.runner import InferenceRun
from .services.experiments import execute_batch, register
from .storage.records import Records, record_path


def main():
    defaults = ExperimentConfig()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=DATASETS, default=defaults.dataset)
    parser.add_argument("--target", help="Target domain, otherwise the first domain of the dataset.")
    parser.add_argument("--algorithm", dest="algorithms", action="append", type=str.upper, choices=METHODS,
                        help="Repeat to compare methods on identical windows. ERM is included.")
    parser.add_argument("--preset", choices=("author", "paper"), default="author")
    size = parser.add_mutually_exclusive_group()
    size.add_argument("--batch-size", type=int)
    size.add_argument("--author-batch", action="store_true")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--order", choices=("file", "shuffle", "reverse"))
    parser.add_argument("--support-limit", type=int)
    parser.add_argument("--source-prior", type=float)
    parser.add_argument("--source-top-prior", type=float)
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument("--tast-neighbors", type=int)
    parser.add_argument("--stream-fault", choices=("none", "dropout", "stuck", "spike"))
    parser.add_argument("--orientation-axis", choices=("tilt", "yaw"))
    parser.add_argument("--orientation-degrees", type=float)
    parser.add_argument("--output-db", type=Path, default=record_path())
    options = vars(parser.parse_args())
    dataset = DATASETS[options["dataset"]]
    preset = preset_parameters(options["dataset"], options.pop("preset"))
    options["target"] = options["target"] or dataset.domains[0]
    options["algorithms"] = options["algorithms"] or defaults.algorithms
    if options.pop("author_batch"):
        options["batch_size"] = dataset.author_batch
    records = Records(options.pop("output_db"))
    try:
        config = ExperimentConfig(**{**preset, **{key: value for key, value in options.items() if value is not None}})
        records.initialize()
        record = register(records, config, "cli")
    except ValueError as exc:
        parser.error(str(exc))
    key = record["id"]
    records.status(key, "running")
    print(f"experiment={key} windows={record['total']}", flush=True)
    try:
        engine = InferenceRun(config)
        while not execute_batch(records, key, engine):
            pass
        records.status(key, "completed")
    except KeyboardInterrupt:
        records.status(key, "interrupted", "命令行运行已中断")
        return 130
    except Exception as exc:
        records.status(key, "failed", f"{type(exc).__name__}: {exc}")
    record = records.get(key)
    metrics = {name: {field: stats[field] for field in ("accuracy", "macro_f1", "total_ms")}
               for name, stats in record["metrics"].items()}
    print(json.dumps({"id": key, "status": record["status"], "windows": record["processed"],
                      "metrics": metrics, "error": record["error"]}, ensure_ascii=False))
    return 0 if record["status"] == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())

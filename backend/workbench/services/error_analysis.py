"""Summarize overlapping errors on the same committed sensor windows."""
from collections import Counter
from functools import lru_cache


@lru_cache(maxsize=4)
def recorded_predictions(records, key, batches):
    return tuple(
        (batch["number"], window["index"], window["truth"],
         {name: item["prediction"] for name, item in window["predictions"].items()})
        for batch in records.iter_batches(key, batches)
        for window in batch["windows"]
    )


def summarize_errors(records, run, minimum, mode, activity, predicted, offset, limit, *, methods=None):
    if methods is None:
        methods = list(run["metrics"])
    windows = recorded_predictions(records, run["id"], run["batches"])
    class_sizes = Counter()
    class_errors = Counter()
    directions = Counter()
    cases = []
    shared = same_label = unanimous = 0

    for batch, index, truth, all_predictions in windows:
        class_sizes[truth] += 1
        predictions = {name: all_predictions[name] for name in methods}
        wrong = Counter(value for value in predictions.values() if value != truth)
        wrong_count = wrong.total()
        if wrong_count < minimum:
            continue
        agreement = {value: n for value, n in wrong.items() if n >= minimum}
        shared += 1
        same_label += bool(agreement)
        unanimous += wrong_count == len(methods)
        if mode == "same" and not agreement:
            continue
        class_errors[truth] += 1
        for value in agreement:
            directions[truth, value] += 1
        if activity is not None and activity != truth:
            continue
        if predicted is not None and predicted not in agreement:
            continue
        cases.append({"batch": batch, "index": index, "truth": truth, "errors": wrong_count,
                      "agreement": agreement, "predictions": predictions})

    cases.sort(key=lambda item: (-item["errors"], item["batch"], item["index"]))
    by_activity = [
        {"activity": value, "windows": n, "total": class_sizes[value], "rate": n / class_sizes[value]}
        for value, n in sorted(class_errors.items(), key=lambda item: (-item[1], item[0]))
    ]
    by_direction = [
        {"truth": key[0], "predicted": key[1], "windows": n}
        for key, n in sorted(directions.items(), key=lambda item: (-item[1], item[0]))
    ]
    return {"processed": len(windows), "methods": methods, "shared": shared, "same_label": same_label,
            "unanimous": unanimous, "by_activity": by_activity, "by_direction": by_direction,
            "matched": len(cases), "windows": cases[offset:offset + limit]}

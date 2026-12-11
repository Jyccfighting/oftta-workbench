"""SQLite persistence. Metrics and the corresponding predictions commit together."""
from contextlib import contextmanager
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sqlite3
from uuid import uuid4
import zlib

from ..domain.catalog import BACKEND


def encode(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def oftta_snapshot(metrics):
    oftta = metrics.get("OFTTA", {})
    if "supports" not in oftta:
        return None
    return {field: oftta[field] for field in ("priors", "supports", "support_changes") if field in oftta}


def now():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def record_path():
    return Path(os.environ.get("OFTTA_RESULT_DB", BACKEND / "result" / "workbench.sqlite3"))


class Records:
    def __init__(self, path):
        self.path = path

    @contextmanager
    def connection(self):
        db = sqlite3.connect(self.path, timeout=15)
        db.row_factory = sqlite3.Row
        try:
            with db:
                yield db
        finally:
            db.close()

    def initialize(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.connection() as db:
            db.executescript("""
                PRAGMA journal_mode=WAL;
                CREATE TABLE IF NOT EXISTS runs (
                    id TEXT PRIMARY KEY, created TEXT NOT NULL, origin TEXT NOT NULL,
                    status TEXT NOT NULL, config TEXT NOT NULL, checkpoint TEXT NOT NULL,
                    total INTEGER NOT NULL, processed INTEGER NOT NULL DEFAULT 0,
                    batches INTEGER NOT NULL DEFAULT 0, metrics TEXT NOT NULL DEFAULT '{}', error TEXT
                );
                CREATE TABLE IF NOT EXISTS batches (
                    run_id TEXT NOT NULL, number INTEGER NOT NULL, chart TEXT NOT NULL,
                    payload BLOB NOT NULL, PRIMARY KEY (run_id, number)
                );
            """)

    def recover_web(self):
        with self.connection() as db:
            db.execute("""UPDATE runs SET status='interrupted', error=?
                        WHERE origin='web' AND status IN ('ready','running','pausing','paused')""",
                       ("服务已重启，已完成批次可查。",))

    def create(self, config, checkpoint, total, origin):
        key = uuid4().hex
        with self.connection() as db:
            db.execute("""INSERT INTO runs (id,created,origin,status,config,checkpoint,total)
                          VALUES (?,?,?,'ready',?,?,?)""",
                       (key, now(), origin, config.model_dump_json(), checkpoint, total))
        return self.get(key)

    @staticmethod
    def as_dict(row):
        value = dict(row)
        value["config"] = json.loads(value["config"])
        value["metrics"] = json.loads(value["metrics"])
        return value

    def get(self, key):
        with self.connection() as db:
            row = db.execute("SELECT * FROM runs WHERE id=?", (key,)).fetchone()
        if row is None:
            raise KeyError("实验不存在")
        return self.as_dict(row)

    def history(self, limit):
        with self.connection() as db:
            rows = db.execute("SELECT * FROM runs ORDER BY created DESC, rowid DESC LIMIT ?", (limit,)).fetchall()
        return [self.as_dict(row) for row in rows]

    def status(self, key, state, error=None):
        with self.connection() as db:
            db.execute("UPDATE runs SET status=?,error=? WHERE id=?", (state, error, key))

    def append(self, key, batch, done):
        chart = {"number": batch["number"], "end": batch["end"],
                 "methods": {name: {field: metrics[field] for field in
                                    ("accuracy", "macro_f1", "batch_accuracy", "latency_ms")}
                             for name, metrics in batch["metrics"].items()}}
        snapshot = oftta_snapshot(batch["metrics"])
        if snapshot is not None:
            chart["oftta"] = snapshot
        payload = zlib.compress(encode(batch).encode("utf-8"), level=3)
        with self.connection() as db:
            db.execute("INSERT INTO batches VALUES (?,?,?,?)", (key, batch["number"], encode(chart), payload))
            db.execute("""UPDATE runs SET processed=?,batches=?,metrics=?,
                          status=CASE WHEN ? THEN 'completed' ELSE status END WHERE id=?""",
                       (batch["end"], batch["number"], encode(batch["metrics"]), done, key))

    def timeline(self, key, after, last):
        with self.connection() as db:
            rows = db.execute("""SELECT chart FROM batches WHERE run_id=? AND number>? AND number<=?
                                 ORDER BY number""", (key, after, last)).fetchall()
        return [json.loads(row["chart"]) for row in rows]

    def batch(self, key, number):
        with self.connection() as db:
            row = db.execute("SELECT payload FROM batches WHERE run_id=? AND number=?", (key, number)).fetchone()
        if row is None:
            raise KeyError("批次尚未完成")
        return json.loads(zlib.decompress(row["payload"]))

    def iter_batches(self, key, last):
        with self.connection() as db:
            rows = db.execute("""SELECT payload FROM batches WHERE run_id=? AND number<=?
                                 ORDER BY number""", (key, last))
            for row in rows:
                yield json.loads(zlib.decompress(row["payload"]))

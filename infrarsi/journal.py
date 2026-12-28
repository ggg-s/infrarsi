"""Durable trial reservations and deterministic replay of completed steps."""
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import time


def digest(value):
    data = json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":"))
    return hashlib.sha256(data.encode()).hexdigest()


def write(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    temp.replace(path)


def source_id(path):
    contents = hashlib.sha256()
    for f in sorted(path.rglob("*")):
        if not f.is_file() or "__pycache__" in f.parts or f.suffix == ".pyc":
            continue
        contents.update(str(f.relative_to(path)).encode() + b"\0")
        with f.open("rb") as stream:
            for block in iter(lambda: stream.read(1 << 20), b""):
                contents.update(block)
    return contents.hexdigest()


def identity(target, manifest, task, optimize, memory):
    model = Path(target.model)
    weights = []
    if model.is_dir():
        for item in sorted(model.iterdir()):
            if item.suffix in (".json", ".safetensors", ".bin", ".pt"):
                stat = item.stat()
                weights.append((item.name, stat.st_size, stat.st_mtime_ns))
    checks = {k: hashlib.sha256((target.root / f).read_bytes()).hexdigest()
              for k, f in task.get("checks", {}).items()}
    return digest({"mode": optimize, "task": task, "memory": memory,
                   "target": target.name, "checks": checks,
                   "manifest": manifest, "weights": weights,
                   "framework": source_id(Path(__file__).parent),
                   "source": {k: source_id(p) for k, p in target.packages.items()}})


class Journal:
    def __init__(self, out, db):
        self.out, self.db = out, db
        self.step = 0
        self.spent = 0
        self.attempts = db.execute("SELECT count(*) FROM trials").fetchone()[0]

    def get(self, key):
        row = self.db.execute("SELECT value FROM records WHERE name=?", (key,)).fetchone()
        return json.loads(row[0]) if row else None

    def put(self, key, value):
        with self.db:
            self.db.execute("INSERT INTO records VALUES (?,?)", (key, json.dumps(value, allow_nan=False)))

    def reserve(self, descriptor, limit):
        self.step += 1
        old = self.db.execute("SELECT id, signature, result FROM trials WHERE step=? "
                              "ORDER BY id DESC LIMIT 1", (self.step,)).fetchone()
        key = digest(descriptor)
        if old:
            if old[1] != key:
                raise ValueError(f"Replay diverged at step {self.step}")
            if old[2]:
                self.spent = old[0]
                return old[0], json.loads(old[2])
        if self.attempts >= limit or time.time() >= self.deadline:
            raise RuntimeError("Experiment budget exhausted")
        self.attempts += 1
        self.spent = self.attempts
        with self.db:
            self.db.execute("INSERT INTO trials VALUES (?,?,?,?,NULL)",
                            (self.attempts, self.step, key, time.time()))
        return self.attempts, None

    def commit(self, trial):
        with self.db:
            self.db.execute("UPDATE trials SET result=? WHERE id=? AND result IS NULL",
                            (json.dumps(trial, allow_nan=False), trial["trial"]))


@contextmanager
def session(out, fingerprint, duration, resume):
    path = out / "history.sqlite"
    if resume and not path.is_file():
        raise ValueError("Missing experiment journal")
    db = sqlite3.connect(path)
    try:
        if not resume:
            db.executescript("""
                CREATE TABLE trials(id INTEGER PRIMARY KEY, step INTEGER, signature TEXT,
                                    started REAL, result TEXT);
                CREATE TABLE records(name TEXT PRIMARY KEY, value TEXT NOT NULL);
            """)
        log = Journal(out, db)
        if not resume:
            log.put("run", {"identity": fingerprint, "deadline": time.time() + duration})
        info = log.get("run")
        if not info or info["identity"] != fingerprint:
            raise ValueError("Experiment identity changed. Start a fresh run.")
        log.deadline = info["deadline"]
        for marker in out.glob("*/server.pid"):
            try:
                os.killpg(int(marker.read_text()), 0)
            except ProcessLookupError:
                continue
            raise RuntimeError(f"Previous server group still active: {marker}")
        write(out / "status.json", {"state": "running", "attempts": log.attempts})
        try:
            yield log
        except BaseException as exc:
            write(out / "status.json", {"state": "interrupted" if not isinstance(exc, Exception)
                                        else "failed", "error": str(exc), "attempts": log.attempts})
            raise
        else:
            write(out / "status.json", {"state": "complete", "attempts": log.attempts})
    finally:
        db.close()

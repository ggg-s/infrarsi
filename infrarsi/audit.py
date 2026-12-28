"""Offline replay of the evaluator from trusted local artifacts. Never launches an engine."""
import json
import sqlite3

from . import benchmark, evaluation
from .journal import digest


def verify(out):
    def read(path):
        return json.loads((out / path).read_text())

    def require(condition, message):
        if not condition:
            raise ValueError(message)

    report = read("report.json")
    task = read("task.json")
    db = sqlite3.connect((out / "history.sqlite").resolve().as_uri() + "?mode=ro", uri=True)
    try:
        records = {k: json.loads(v) for k, v in db.execute("SELECT name,value FROM records")}
        require(records["final"] == report and records["task"] == task, "Journal mismatch")
        attempts = list(db.execute("SELECT id,result FROM trials ORDER BY id"))
    finally:
        db.close()
    require(len(attempts) == report["trials"], "Unexpected trial count")
    tensor_variants = set()
    for key, result in records.items():
        if not key.startswith("tensor-"):
            continue
        parts = key[7:].split("-repair-")
        location = out / f"proposal-{int(parts[0])}"
        if len(parts) == 2:
            location /= f"repair-{int(parts[1])}"
        require(read(location / "tensor.json") == result, "Changed tensor comparison")
        if result["passed"]:
            raw = read(f"{result['capture_trial']:03d}-capture/result.json")
            cases = [{"site": s["site"], "sample": s["sample"]} for s in result["samples"]]
            require(cases and cases == raw["captures"], "Missing replay coverage")
            tensor_variants.add(result["variant"])
    measured = {}
    for i, data in attempts:
        if not data:
            continue
        trial = json.loads(data)
        path = out / f"{i:03d}-{trial['label']}"
        require(trial == read(path / "result.json"), f"Trial {i} changed")
        if "correctness" in report["plan"]:
            if "verification" in trial:
                require(trial["verification"] == read(path / "verification.json"),
                        f"Changed verification in trial {i}")
            if "score" in trial:
                require(trial.get("verification", {}).get("passed") is True,
                        f"Unverified score in trial {i}")
                if "tensor_replay" in trial["verification"]["checks"]:
                    require(trial["variant"] in tensor_variants, "Missing kernel comparison")
        if "reports" not in trial:
            continue
        summaries = []
        for index, rate in enumerate(task.get("rates", [0])):
            obs = read(path / f"requests-{index}.json")
            count = len(task[trial["split"]]) * task.get("repeat", 1)
            require(obs["rate"] == rate and len(obs["rows"]) == count, f"Unexpected load in {i}")
            summary = benchmark.summarize(obs, task)
            if "diagnostics" not in report["plan"]:  # pre-0.4 reports
                for group in summary["classes"].values():
                    group.pop("limit_misses", None)
            summaries.append(summary)
        require(summaries == trial["reports"], f"Measurement mismatch in {i}")
        try:
            score = list(benchmark.score(summaries, report["objective"]))
        except ValueError:
            score = None
        require(score == trial.get("score"), f"Score mismatch in {i}")
        measured[i] = trial

    for name in ("baseline", "tuned", "best_dev"):
        if name in report:
            row = report[name]
            require(row == measured.get(row["trial"]), f"Missing score for {name}")
    accepted = False
    if "verdict" in report:
        patch = (out / "candidate.patch").read_text()
        target = report["best_dev"]
        require(target["variant"] == digest([target["params"], digest(patch)]),
                "Candidate identity mismatch")
        pairs = report["verdict"]["pairs"]
        require(len(pairs) == task.get("holdout_pairs", 3), "Incomplete holdout")
        for pair in pairs:
            for label, row in pair.items():
                if "score" in row:
                    require(measured.get(row["trial"]) == row and row["split"] == "holdout",
                            "Holdout trial mismatch")
                    expected = target if label == "challenger" else report["tuned"]
                    require(expected["variant"] == row["variant"], "Holdout variant mismatch")
        changed = target["variant"] != report["tuned"]["variant"]
        expected = evaluation.verdict(pairs, changed, task.get("min_gain", .03))
        require(expected == report["verdict"], "Holdout verdict mismatch")
        accepted = expected["accepted"]
        if accepted and patch:
            require(patch == (out / "accepted.patch").read_text(), "Exported patch changed")
        else:
            require(not (out / "accepted.patch").exists(), "Unexpected accepted patch")
    return {"verified": True, "attempts": len(attempts), "scored": len(measured),
            "accepted": accepted, "selected": report.get("selected_params")}

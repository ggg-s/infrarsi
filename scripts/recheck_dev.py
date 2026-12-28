"""Exploratory AB/BA timing of a trusted, verified patch, using frozen dev data only."""
import argparse
from pathlib import Path
import statistics
import subprocess
import tempfile
import time

from infrarsi import benchmark, runner
from infrarsi.adapters import Target, read_task
from infrarsi.correctness import generation
from infrarsi.execution.workload import Workload
from infrarsi.journal import write


def measure(target, workload, root, directory):
    directory.mkdir()
    task = workload.task
    rows = []
    with runner.serve(target, root, target.base, directory, workload.deadline) as port:
        workload.warmup(port, directory)
        for index in range(6):
            obs = benchmark.measure(port, task, "dev", 0, workload.deadline)
            write(directory / f"requests-{index}.json", obs)
            generation.check_rows(obs["rows"], "generation", len(task["dev"]) * task.get("repeat", 1))
            summary = benchmark.summarize(obs, task)
            benchmark.score([summary], "goodput_rps")  # Reject invalid load measurements.
            rows.append(summary)
    return {"median_rps": statistics.median(row["goodput_rps"] for row in rows),
            "all_slo_passed": all(row["passed"] for row in rows), "windows": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", help="Frozen task.json from a completed run")
    parser.add_argument("target")
    parser.add_argument("patch", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    task = read_task(args.task)
    task.pop("holdout", None)
    if task.get("rates", [0]) != [0] or not all("expected" in row for row in task["dev"]):
        parser.error("Require closed-loop traffic with frozen outputs")
    target = Target(task, args.target)
    dest = args.out.resolve()
    dest.mkdir(parents=True)
    workload = Workload(task, time.monotonic() + 1800)
    pairs = []
    with runner.lease(target, dest), tempfile.TemporaryDirectory(dir=dest) as tmp:
        for i, order in enumerate([("original", "candidate"), ("candidate", "original")]):
            pair = {}
            for name in order:
                label = f"{i}-{name}"
                root = Path(tmp) / label
                runner.snapshot(target, root)
                if name == "candidate":
                    subprocess.run(["git", "apply", "--no-index", "-"], cwd=root,
                                   input=args.patch.read_bytes(), check=True)
                pair[name] = measure(target, workload, root, dest / label)
                print(label, pair[name]["median_rps"], pair[name]["all_slo_passed"], flush=True)
            pair["gain"] = pair["candidate"]["median_rps"] / pair["original"]["median_rps"] - 1
            pairs.append(pair)
            write(dest / "dev-pairs.json", pairs)


if __name__ == "__main__":
    main()

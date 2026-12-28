"""Repeat a dev timeline on a verified configuration, outside selection and scoring."""
import argparse
from collections import Counter
from pathlib import Path
import json
import tempfile
import time

from infrarsi import audit, runner
from infrarsi.adapters import Target
from infrarsi.execution.profiling import measure_profile
from infrarsi.execution.variant import Variant
from infrarsi.execution.workload import Workload
from infrarsi.journal import write
from infrarsi.traces.chrome import events


def submissions(directory):
    counts = Counter()
    for path in (directory / "traces").rglob("*"):
        if path.name.endswith(("trace.json", "trace.json.gz", "trace_view.json", "trace_view.json.gz")):
            for event in events(path):
                if event.get("ph") != "X":
                    continue
                category = str(event.get("cat", "")).lower()
                name = event.get("name", "")
                if category in ("cuda_runtime", "cuda_driver", "npu_runtime") and "launch" in name.lower():
                    counts[name] += 1
    return dict(counts)


def summary(folder, result):
    return {"device_windows": result["device_windows"], "summed_device_ms": result["device_ms"],
            "host_launch_calls": submissions(folder)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("observation", type=int, help="Original timeline trial number")
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    source, dest = args.run.resolve(), args.out.resolve()
    verdict = audit.verify(source)
    if not verdict["accepted"] or (source / "candidate.patch").stat().st_size:
        parser.error("Expected an accepted configuration-only experiment")
    original = source / f"{args.observation:03d}-observe"
    before = json.loads((original / "result.json").read_text())
    report = json.loads((source / "report.json").read_text())
    if (before.get("probe") != "timeline" or before["split"] != "dev"
            or before["variant"] != report["tuned"]["variant"] or not before.get("device_windows")):
        parser.error("Expected a successful reference timeline on development traffic")
    task = json.loads((source / "task.json").read_text())
    task.pop("holdout", None)
    target = Target(task, report["plan"]["target"])
    dest.mkdir(parents=True)
    workload = Workload(task, time.monotonic() + 1800)
    with runner.lease(target, dest), tempfile.TemporaryDirectory(dir=dest) as tmp:
        root = Path(tmp) / "engine"
        runner.snapshot(target, root)
        candidate = Variant(root, verdict["selected"])
        after = measure_profile(target, candidate, workload, dest, "dev",
                                before["profile_rate"], probe="timeline")
    if not after.get("device_windows"):
        raise ValueError("No device timeline in the second capture")
    result = {"reference": summary(original, before), "candidate": summary(dest, after)}
    write(dest / "comparison.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

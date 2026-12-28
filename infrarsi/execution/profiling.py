"""Diagnostic execution. Profiled requests never contribute a trial score."""
from pathlib import Path
import shutil
import tempfile

from .. import benchmark, runner, traces
from .metrics import sample_metrics
from ..correctness import state
from ..correctness.generation import check_rows
from ..journal import write


def measure_profile(target, variant, workload, directory, split, rate, probe=None):
    deadline = workload.deadline

    def measure(port):
        result = benchmark.measure(port, workload.task, split, rate, deadline)
        write(directory / "diagnostic.json", result)
        check_rows(result["rows"], "diagnostic", len(workload.task[split]) *
                   workload.task.get("repeat", 1))

    if probe == "runtime":
        params = {**variant.params, **target.adapter.metrics_options}
        with runner.serve(target, variant.root, params, directory, deadline) as port:
            workload.warmup(port, directory)
            with sample_metrics(port, target.adapter.gauges) as gauges:
                measure(port)
        write(directory / "metrics.json", gauges)
        if not gauges["samples"]:
            raise ValueError("No supported /metrics gauges sampled")
        return {"metrics": gauges, "profile": []}

    if probe != "scheduler" and not target.cpu and target.options.get("native_profile", True):
        output = directory / "traces"
        with runner.serve(target, variant.root, variant.params, directory, deadline,
                          traces=output, probe=probe) as port:
            workload.warmup(port, directory)
            with runner.capture(target, port, output, deadline, probe):
                measure(port)
        packages = {k: variant.root / k for k in target.packages}
        analysis = traces.analyze(output, packages, target.sites)
        write(directory / "analysis.json", analysis)
        if not analysis["device_ms"] and not analysis["profile"]:
            raise ValueError("Trace contained neither device work nor engine frames")
        return analysis

    events = directory / "events"
    with tempfile.TemporaryDirectory(dir=directory) as tmp:
        instrumented = Path(tmp) / "profile"
        shutil.copytree(variant.root, instrumented)
        runner.instrument(instrumented, target)
        kinds = state.install(instrumented, target)
        with runner.serve(target, instrumented, variant.params, directory, deadline, events) as port:
            workload.warmup(port, directory)
            for file in events.glob("*.jsonl"):
                file.unlink()
            (events / "states").mkdir()
            measure(port)
    profile = runner.profile_summary(events)
    if not profile:
        raise ValueError("No configured source site was executed")
    return {"profile": profile, "scheduler_state": state.summarize(events, kinds)}

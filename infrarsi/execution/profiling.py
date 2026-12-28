"""Diagnostic execution. Profiled requests never contribute a trial score."""
from pathlib import Path
import shutil
import tempfile

from .. import benchmark, runner, traces
from ..journal import write


def measure_profile(target, variant, workload, directory, split, rate):
    deadline = workload.deadline

    def measure(port):
        result = benchmark.measure(port, workload.task, split, rate, deadline)
        write(directory / "diagnostic.json", result)
        if not all(row.get("correct") for row in result["rows"]):
            raise ValueError("Invalid diagnostic output")

    if not target.cpu and target.options.get("native_profile", True):
        output = directory / "traces"
        with runner.serve(target, variant.root, variant.params, directory, deadline,
                          traces=output) as port:
            workload.warmup(port, directory)
            with runner.capture(target, port, output, deadline):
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
        with runner.serve(target, instrumented, variant.params, directory, deadline, events) as port:
            measure(port)
    profile = runner.profile_summary(events)
    if not profile:
        raise ValueError("No configured source site was executed")
    return {"profile": profile}

"""Standalone state validation on the declared engine, outside optimization scores."""
from pathlib import Path
import tempfile
import time

from .. import runner
from ..correctness.state import boundaries
from ..journal import write
from .profiling import measure_profile
from .variant import Variant
from .workload import Workload


def validate(target, task, dest):
    if not boundaries(target):
        raise ValueError("No native scheduler contract for this target")
    dest.mkdir(parents=True)
    with runner.lease(target, dest), tempfile.TemporaryDirectory(dir=dest) as tmp:
        hours = task.get("budget_per_target", {}).get("device_hours", 24)
        workload = Workload(task, time.monotonic() + hours * 3600 / len(target.devices))
        write(dest / "manifest.json", target.inspect())
        base = Path(tmp) / "base"
        runner.snapshot(target, base)
        workload.capture_reference(target, base, dest, False)
        report = measure_profile(target, Variant(base, target.base), workload, dest, "dev",
                                 workload.rates[0], probe="scheduler")
        write(dest / "state.json", report)
        return report

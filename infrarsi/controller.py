"""Coordinate the experiment lifecycle; delegate policy, measurement and acceptance."""
from copy import deepcopy
from pathlib import Path
import shutil
import tempfile
import time

from . import experience, journal, planning, runner
from .execution.export import export
from .execution.holdout import verify
from .execution.trials import TrialExecutor
from .execution.workload import Workload
from .journal import write
from .search.baseline import tune
from .search.optimizer import search


class Loop:
    def __init__(self, task, target, out):
        self.task = deepcopy(task)
        self.target = target
        self.out = Path(out)
        self.deadline = 0

    def validate(self, optimize):
        self.plan = planning.plan(self.task, self.target, optimize)
        self.memory = experience.snapshot(self.task)
        return self.plan

    def capture_reference(self, base, optimize):
        workload = Workload(self.task, self.deadline)
        workload.capture_reference(self.target, base, self.out, optimize)

    def run(self, optimize, resume=False):
        self.validate(optimize)
        if resume and not self.out.is_dir():
            raise ValueError("Specify an existing experiment with --out")
        self.out.mkdir(parents=True, exist_ok=resume)
        with runner.lease(self.target, self.out), tempfile.TemporaryDirectory(dir=self.out) as tmp:
            manifest = self.target.inspect()
            fingerprint = journal.identity(self.target, manifest, self.task, optimize, self.memory)
            seconds = self.plan["device_hours"] * 3600 / max(1, len(self.target.devices))
            with journal.session(self.out, fingerprint, seconds, resume) as log:
                self.deadline = time.monotonic() + log.deadline - time.time()
                final = log.get("final")
                if final:
                    write(self.out / "report.json", final)
                    return final
                if not resume:
                    write(self.out / "plan.json", self.plan)
                    write(self.out / "manifest.json", manifest)
                base = Path(tmp) / "base"
                runner.snapshot(self.target, base)
                self.target.check_runtime([base] * len(self.target.packages))
                frozen = log.get("task")
                if frozen:
                    self.task = frozen
                else:
                    self.capture_reference(base, optimize)
                    log.put("task", self.task)
                write(self.out / "task.json", self.task)
                workload = Workload(self.task, self.deadline)
                executor = TrialExecutor(self.target, workload, log, self.plan["max_trials"])
                summary = self._experiment(executor, base, manifest, fingerprint, optimize)
                log.put("final", summary)
                write(self.out / "report.json", summary)
                return summary

    def _experiment(self, executor, base, manifest, fingerprint, optimize):
        baseline = tune(executor, base, self.plan)
        tuned = baseline.best
        summary = {"objective": self.task.get("objective", "goodput_rps"),
                   "baseline": baseline.history[0], "tuned": tuned,
                   "identity": fingerprint, "plan": self.plan}
        chosen = tuned if tuned["score"][0] else None
        apply_patch = False
        if optimize:
            scope = experience.scope(manifest, self.task)
            hints = experience.retrieve(self.memory, scope)
            selected, best, history = search(executor, base, baseline, manifest, self.plan, hints)
            verdict = verify(executor, base, tuned, selected)
            summary.update(calibration=baseline.calibration, best_dev=best, verdict=verdict,
                           experience=experience.record(scope, history, verdict, best["trial"],
                                                        fingerprint))
            summary["forecasts"] = [row["forecast"] for row in history if "forecast" in row]
            summary["repairs"] = [{"trial": row.get("result", {}).get("trial"),
                                   "failures": row["failures"],
                                   "root_cause": row["proposal"].get("root_cause")}
                                  for row in history if row.get("failures")]
            if history[-1].get("stopped"):
                summary["stop_reason"] = history[-1]["proposal"]["stop"]
            chosen = {"candidate": best, "tuned": tuned, None: None}[verdict["chosen"]]
            apply_patch = verdict["accepted"] and bool(selected.patch)
            if apply_patch:
                shutil.copyfile(self.out / "candidate.patch", self.out / "accepted.patch")
        summary["trials"] = executor.log.attempts
        if chosen is not None:
            summary["selected_params"] = chosen["params"]
            export(self.target, self.out, chosen["params"], apply_patch)
        return summary

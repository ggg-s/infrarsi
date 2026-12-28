"""Exercise the actual search loop with deterministic device observations."""
import json
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from infrarsi import agent, planning
from infrarsi.adapters import Target, read_task
from infrarsi.search.baseline import Baseline
from infrarsi.search.optimizer import search

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


class ProbeSelection(unittest.TestCase):
    def test_earlier_capture_authorizes_kernel_and_drives_hit_check(self):
        task = read_task(EXAMPLES / "engines.json")
        task.update(rates=[5, 10], agent={"mode": "codex", "rounds": 1})
        for name in task["targets"]:
            with self.subTest(name=name), tempfile.TemporaryDirectory() as tmp:
                self.exercise(task, Target(task, name), Path(tmp))

    def exercise(self, task, target, out):
        base = out / "base"
        package = list(target.packages)[-1]
        (base / package).mkdir(parents=True)
        site = package + "/ops.py:dispatch"
        target.sites = [site]
        (base / package / "ops.py").write_text("def dispatch(x):\n    return x + 0\n")
        log = Mock(out=out, step=2, spent=2)
        log.get.return_value = None
        workload = SimpleNamespace(task=task, deadline=time.monotonic() + 30)
        events = []

        def run(variant, label, profile=False, rate=None, probe=None):
            events.append((label, probe, rate))
            if not profile:
                return {"score": (True, 6), "trial": 6}
            result = {"probe": probe, "profile_rate": rate, "profile": []}
            if probe == "operators":
                result.update(device_ms=1, kernels=[{"name": "op", "jit_site": None,
                              "launch_site": site, "device_ms": 1, "calls": 2}])
            return result

        def decide(settings, root, context):
            observations = context["observations"]
            proposal = {"hypothesis": "TPOT regression at 10 rps", "prediction": "Less device work"}
            if not observations:
                return dict(proposal, action="probe", rate=10, probe="operators")
            if len(observations) == 1:
                choices = {c["probe"]: c["rates"] for c in context["diagnostic_plan"]["choices"]}
                self.assertEqual(choices["operators"], [5])
                return dict(proposal, action="probe", rate=5, probe="runtime")
            self.assertFalse(context["diagnostic_plan"]["choices"])
            self.assertEqual(context["eligible"]["kernel"], [site])
            return dict(proposal, action="kernel", evidence=["parent", "p1", "p2"], source_probe="p1",
                        edits=[{"site": site, "old": "return x + 0", "new": "return x"}],
                        confidence="medium", expected_gain=[.1, .3], bottleneck="dispatch",
                        alternatives="No queue evidence", basis="dominant op")

        best = {"trial": 1, "variant": "parent", "score": (True, 5), "params": target.base,
                "reports": [{"rate": r, "passed": r == 5, "p99_ttft_ms": 20,
                             "p99_tpot_ms": 10 * r, "classes": {}} for r in task["rates"]]}
        executor = SimpleNamespace(log=log, workload=workload, target=target, run=run)
        with patch.object(agent, "codex", side_effect=decide), \
                patch("infrarsi.correctness.replay.verify") as verify:
            child, _, _ = search(executor, base, Baseline(best, [best], {}), {"runtime": {}},
                                 planning.plan(task, target, True), [])
        verify.assert_called_once()
        self.assertIn("return x", child.patch)
        self.assertEqual(events, [("observe", "operators", 10), ("observe", "runtime", 5),
                                  ("hit-check", "operators", 10), ("candidate", None, None)])
        self.assertTrue(json.loads((out / "proposal-0/forecast.json").read_text())["within_range"])

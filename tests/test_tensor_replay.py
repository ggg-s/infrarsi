"""Actual Torch capture -> child process replay -> isolated CPU comparison."""
import importlib.util
from pathlib import Path
import shutil
import sys
import tempfile
import time
import unittest
from types import SimpleNamespace
from unittest.mock import Mock

from infrarsi.adapters import Target, read_task
from infrarsi.correctness import capture, logits, numerical, policy, replay, Violation
from infrarsi.execution.variant import Variant
from infrarsi.execution.workload import Workload

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


@unittest.skipUnless(importlib.util.find_spec("torch"), "Install torch for tensor integration tests")
class TensorReplay(unittest.TestCase):
    def test_model_script_freezes_original_and_rejects_drift(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp).resolve()
            script = out / "produce.py"
            script.write_text("""import json, os, torch
value = json.loads(os.environ["INFRARSI_PARAMS"])["flush-ms"]
torch.save(torch.tensor([[1., value]]), os.environ["INFRARSI_LOGITS"])
""")
            task = read_task(EXAMPLES / "cpu.json")
            task["checks"] = {"model": str(script)}
            target = Target(task, "cpu")
            log = Mock(out=out)
            log.get.return_value = None
            executor = SimpleNamespace(target=target, workload=Workload(task, time.monotonic()+120),
                                       log=log)
            for folder in ("before", "after"):
                (out / folder).mkdir()
            result = logits.verify(executor, Variant(out, target.base), out / "before",
                                   "control", policy.settings(task))
            self.assertEqual(result["top1_flips"], 0)
            log.get.return_value = log.put.call_args.args[1]
            with self.assertRaisesRegex(Violation, "logits changed"):
                logits.verify(executor, Variant(out, {"flush-ms": 0}), out / "after",
                              "candidate", policy.settings(task))

    def test_full_distribution_drift_without_argmax_change(self):
        import torch
        result = logits.compare(torch.tensor([[1., 3.]]), torch.tensor([[2., 3.]]), 1e-4)
        self.assertEqual(result["top1_flips"], 0)
        self.assertFalse(result["passed"])

    def test_numeric_errors_and_output_state(self):
        import torch

        before = torch.tensor([.2, 0., -.2])
        ref = (before, {"state": before.clone()})
        result = numerical.compare(ref, (before + 1e-5, {"state": before}), 1e-4, 0)
        self.assertEqual(result["tensors"], 2)
        for changed in (before + .1, before[:2], before.half(), before * float("nan")):
            with self.assertRaises(numerical.Difference):
                numerical.compare(ref, (before, {"state": changed}), 1e-4, 0)
        with self.assertRaises(numerical.Difference):
            numerical.compare((1,), (1,), 0, 0)

    def test_capture_and_differential_replay(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            original, child = root / "original", root / "child"
            shutil.copytree(EXAMPLES / "cpu_engine", original / "cpu_engine")
            src = original / "cpu_engine/model.py"
            code = src.read_text().replace("def next_token(previous):", """import torch


def lookup(x):
    return x * 2


def next_token(previous):
    lookup(torch.arange(8, dtype=torch.float32)[::2])""")
            src.write_text(code)
            shutil.copytree(original, child)
            task = read_task(EXAMPLES / "cpu.json")
            task["targets"]["cpu"]["python"] = sys.executable
            task.update(repeat=1, correctness={"samples": 1})
            target = Target(task, "cpu")
            deadline = time.monotonic() + 120
            executor = SimpleNamespace(target=target, workload=Workload(task, deadline))
            site = "cpu_engine/model.py:lookup"
            result = capture.collect(executor, Variant(original, target.base), [site], root, 0)
            case, = result["captures"]
            sample = root / "tensors" / case["sample"]
            with (root / "run.log").open("w") as log:
                def check():
                    return replay.run_sample(target, child, sample, site, policy.settings(task),
                                             deadline, log)
                self.assertGreater(check()["tensors"], 0)
                (child / "cpu_engine/model.py").write_text(code.replace("x * 2", "x * 3"))
                with self.assertRaisesRegex(Violation, "tolerance"):
                    check()
                (child / "cpu_engine/model.py").write_text(code.replace(
                    "return x * 2", "y = x * 2\n    x.add_(1e-5)\n    return y"))
                with self.assertRaisesRegex(Violation, "unexpected mutation"):
                    check()

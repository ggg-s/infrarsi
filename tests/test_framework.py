import json
from pathlib import Path
import shutil
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

from infrarsi import agent, audit, evaluation, experience, runner
from infrarsi.adapters import Target, read_task
from infrarsi.controller import Loop


EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


class FrameworkTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.directory = Path(tmp.name)
        self.out = self.directory / "run"
        self.task = read_task(EXAMPLES / "cpu.json")
        shutil.copytree(EXAMPLES / "cpu_engine", self.directory / "cpu_engine")
        self.task.update(root=tmp.name, holdout_pairs=2)
        self.task["agent"]["rounds"] = 1

    def loop(self):
        return Loop(self.task, Target(self.task, "cpu"), self.out)

    def test_plan_engines_and_insufficient_budget(self):
        task = read_task(EXAMPLES / "engines.json")
        for name in task["targets"]:
            plan = Loop(task, Target(task, name), self.out).validate(True)
            self.assertEqual(plan["grid_size"], 9)
            self.assertEqual(plan["budgeted_code_rounds"], 3)
        self.task["budget_per_target"]["max_trials"] = 8
        with self.assertRaisesRegex(ValueError, "at least 9"):
            self.loop().validate(True)

    def test_unstable_control_never_calls_agent(self):
        self.task["holdout"][0]["expected"] = "wrong"
        with patch.object(agent, "propose") as propose, self.assertRaisesRegex(
                RuntimeError, "Unreliable original"):
            self.loop().run(True)
        propose.assert_not_called()
        self.assertFalse(json.loads((self.out / "calibration.json").read_text())["valid"])
        self.assertFalse((self.out / "launch.sh").exists())

    def test_concurrent_precheck_first_and_hidden(self):
        self.task["reference_mode"] = "concurrent"
        self.task["holdout"][0]["expected"] = "incorrect"
        with patch.object(agent, "propose") as propose, self.assertRaisesRegex(
                RuntimeError, "fresh-process holdout precheck"):
            self.loop().run(True)
        propose.assert_not_called()
        self.assertFalse(list(self.out.glob("*-control")))
        result = (self.out / "001-precheck/result.json").read_text()
        self.assertNotIn("another fox", result)

    def test_resume_partial_attempt_and_audit(self):
        # Interrupt after the proposal and hit test, during an already charged trial.
        original = runner.serve

        def stop(*args, **kwargs):
            if args[3].name.endswith("-candidate"):
                raise KeyboardInterrupt()
            return original(*args, **kwargs)

        with patch.object(runner, "serve", side_effect=stop), self.assertRaises(KeyboardInterrupt):
            self.loop().run(True)
        with patch.object(agent, "propose", side_effect=AssertionError("repeated decision")):
            result = self.loop().run(True, resume=True)
        self.assertTrue(result["verdict"]["accepted"])
        self.assertEqual(result["trials"], 12)
        with sqlite3.connect(self.out / "history.sqlite") as db:
            self.assertEqual(db.execute("SELECT COUNT(*) FROM trials WHERE result IS NULL").fetchone()[0], 1)
        self.assertTrue(audit.verify(self.out)["verified"])
        with patch.object(runner, "serve", side_effect=AssertionError("repeated server launch")):
            self.assertEqual(self.loop().run(True, resume=True)["trials"], 12)
        entries = experience.collect(self.directory)["entries"]
        self.assertEqual(entries[0]["outcome"], "validated_sequence")
        self.assertNotIn("prompt", json.dumps(entries))
        path = self.directory / "cpu_engine/model.py"
        path.write_text(path.read_text() + "\n# changed\n")
        with self.assertRaisesRegex(ValueError, "identity changed"):
            self.loop().run(True, resume=True)
        rows = self.out / "001-control/requests-0.json"
        data = json.loads(rows.read_text())
        data["rows"][0]["ttft_ms"] = 10000
        rows.write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError, "Measurement mismatch"):
            audit.verify(self.out)

    def test_duplicate_and_rejected_check(self):
        self.task["agent"]["rounds"] = 2
        self.task["checks"] = {"scheduler": "check.py"}
        (self.directory / "check.py").write_text("raise SystemExit(3)\n")
        original = agent.propose

        def decide(settings, root, evidence, directory):
            if directory.name == "proposal-0":
                value = 3 if evidence["parent"]["params"]["flush-ms"] != 3 else 0
                return {"action": "config", "params": {"flush-ms": value},
                        "hypothesis": "duplicate", "prediction": "skip"}
            self.assertIn("Duplicate", evidence["history"][-1]["rejected"])
            return original(settings, root, evidence, directory)

        with patch.object(agent, "propose", side_effect=decide), self.assertRaisesRegex(
                RuntimeError, "Candidate check failed"):
            self.loop().run(True)
        self.assertFalse(list(self.out.glob("*-candidate")))
        self.assertFalse(json.loads((self.out / "proposal-1/check.json").read_text())["passed"])

    def test_transfer_is_scoped_and_code_free(self):
        src = {"engine": "sglang", "backend": "cuda", "model_type": "qwen3_5",
               "objective": "goodput_rps", "attention": "hybrid"}
        site = "vllm/model_executor/layers/fla/ops/fused_recurrent.py:decode"
        row = {"scope": src, "action": "kernel", "outcome": "unconfirmed",
               "mechanism": experience.mechanism({"edits": [{"site": site}]}),
               "local_speedup_observed": True, "edits": ["never reuse"]}
        target = {**src, "engine": "vllm", "backend": "ascend"}
        hint = experience.retrieve([row], target)[0]
        self.assertEqual(hint["context"], "transfer_probe_only")
        self.assertEqual(hint["mechanism"], "recurrent_attention")
        self.assertNotIn("edits", hint)
        self.assertFalse(experience.retrieve([row], dict(target, objective="p99_ttft_ms")))

    def test_exclusive_controller_even_without_accelerators(self):
        target = Target(self.task, "cpu")
        with runner.lease(target, self.directory):
            with self.assertRaisesRegex(RuntimeError, "Another experiment"):
                with runner.lease(target, self.directory):
                    self.fail("Concurrent writer acquired the same directory")

    def test_invalid_pairs_cannot_become_newly_feasible(self):
        pair = {"reference": {"error": "failed"}, "challenger": {"score": [True, 12]}}
        verdict = evaluation.verdict([pair, pair], True, .03)
        self.assertIsNone(verdict["chosen"])
        self.assertFalse(verdict["accepted"])
        pair["reference"] = {"score": [False, .3]}
        self.assertTrue(evaluation.verdict([pair, pair], True, .03)["accepted"])

    def test_stop_checks_fallback_without_duplicate_challenger(self):
        with patch.object(agent, "propose", return_value={"action": "stop", "stop": "sufficient"}):
            result = self.loop().run(True)
        self.assertEqual(result["verdict"]["chosen"], "tuned")
        self.assertFalse(list(self.out.glob("*-challenger")))
        self.assertEqual(len(list(self.out.glob("*-reference"))), 2)
        self.assertFalse(audit.verify(self.out)["accepted"])

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from infrarsi import agent, audit, relay
from infrarsi.adapters import Target, read_task
from infrarsi.controller import Loop
from infrarsi.correctness import Violation, capture, gate, generation, policy, scores
from infrarsi.execution.variant import Variant
from infrarsi.search import candidates

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def edit(new):
    return {"action": "scheduler", "hypothesis": "Simplify transition", "prediction": "Less CPU work",
            "edits": [{"site": "cpu_engine/model.py:next_token",
                       "old": "counts.most_common(1)[0][0]", "new": new}]}


class Repairs(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name) / "run"
        self.task = read_task(EXAMPLES / "cpu.json")
        self.task.update(agent={"mode": "codex", "rounds": 1}, holdout_pairs=2,
                         correctness={"repairs": 1}, repeat=2)
        self.task["budget_per_target"].update(config_trials=1, max_trials=10)

    def run_loop(self, resume=False):
        return Loop(self.task, Target(self.task, "cpu"), self.out).run(True, resume=resume)

    def test_repair_after_resume_starts_from_original(self):
        with patch.object(agent, "codex", side_effect=[edit('"wrong"'), KeyboardInterrupt]), \
                self.assertRaises(KeyboardInterrupt):
            self.run_loop()
        with patch.object(agent, "codex", return_value=dict(
                edit("max(counts, key=counts.get)"), root_cause="constant replaced correct lookup")) as fix:
            result = self.run_loop(resume=True)
        fix.assert_called_once()
        view = fix.call_args.args[-1]
        self.assertNotIn("another fox", json.dumps(view))
        self.assertNotIn('"wrong"', next(iter(view["sources"].values())))
        self.assertEqual(view["repair"]["failures"][0]["stage"], "warmup")
        self.assertEqual(len(list(self.out.glob("*-hit-check"))), 2)
        candidate, = self.out.glob("*-candidate/verification.json")
        self.assertIn("interleaved", json.loads(candidate.read_text())["checks"])
        self.assertEqual(result["repairs"][0]["trial"], 6)
        self.assertTrue(audit.verify(self.out)["verified"])
        candidate.write_text("{}")
        with self.assertRaisesRegex(ValueError, "Changed verification"):
            audit.verify(self.out)

    def test_forbid_switching_to_config_on_repair(self):
        with patch.object(agent, "codex", side_effect=[edit('"wrong"'), {"action": "config"}]), \
                self.assertRaisesRegex(RuntimeError, "cannot change"):
            self.run_loop()
        self.assertFalse(list(self.out.glob("*-candidate")))

    def test_probe_budget_preserves_holdout(self):
        self.task["budget_per_target"]["max_trials"] = 9
        with patch.object(agent, "codex", return_value=edit('"wrong"')) as decide, \
                self.assertRaisesRegex(RuntimeError, "preserve holdout"):
            self.run_loop()
        decide.assert_called_once()
        self.assertFalse(list(self.out.glob("*-candidate")))

    def test_candidate_only_mismatch_never_scores(self):
        config = dict(action="config", params={"flush-ms": 1}, hypothesis="less waiting",
                      prediction="faster")
        original = gate.validate

        def reject(executor, port, variant, split, label):
            if label == "candidate" and variant.params["flush-ms"] == 1:
                raise Violation("logprobs", "distribution drift", request=0)
            return original(executor, port, variant, split, label)

        with patch.object(agent, "codex", side_effect=[
                config, dict(config, params={"flush-ms": 0}, root_cause="avoid broken branch")]), \
                patch.object(gate, "validate", side_effect=reject):
            self.run_loop()
        failed, passed = sorted(self.out.glob("*-candidate/result.json"))
        self.assertNotIn("score", json.loads(failed.read_text()))
        self.assertTrue(json.loads(passed.read_text())["verification"]["passed"])
        audit.verify(self.out)


class Strategies(unittest.TestCase):
    def test_invalid_policy_and_missing_evidence(self):
        for opt in ({"kernel_mode": "script"}, {"atol": float("nan")}, {"repairs": -1},
                    {"skip": True}, {"min_overlap": 1.1}):
            with self.assertRaises(ValueError):
                policy.settings({"correctness": opt})
        with self.assertRaises(Violation):
            generation.check_rows([{"index": 0, "correct": True}] * 2, "reordered", 2)
        with self.assertRaises(Violation):
            generation.check_rows([], "generation", 2)

    def test_cumulative_checks_on_each_backend(self):
        task = read_task(EXAMPLES / "engines.json")
        for name in task["targets"]:
            target = Target(task, name)
            site = f"{list(target.packages)[-1]}/ops.py:dispatch"
            jit = "kernel.py:compute"
            self.assertEqual(capture.resolve({jit}, {"kernels": [
                {"jit_site": jit, "launch_site": site}]}, target), (site,))
            checks = policy.strategy({"kernel", "scheduler", "config"}, target.cpu, policy.settings(task))
            self.assertTrue({"token_ids", "logprobs", "interleaved", "tensor_replay"} <= set(checks))
            with self.assertRaises(Violation):
                capture.resolve({"unknown/ops.py:op"}, {}, target)

    def test_kernel_cannot_be_downgraded_by_config(self):
        parent = Variant(Path("parent"), {"x": 1}, actions=frozenset({"kernel"}),
                         kernel_sites=("pkg/ops.py:op",), tensor_checked=True)
        child, _ = candidates.materialize(None, parent, {"action": "config", "params": {"x": 2},
            "hypothesis": "faster", "prediction": "higher"}, {"search_space": {"x": [2]}},
            None, 0, False)
        self.assertIn("kernel", child.actions)
        self.assertFalse(child.tensor_checked)
        self.assertEqual(child.kernel_sites, parent.kernel_sites)

    def test_remote_agent_follows_repair_request(self):
        with patch.object(relay, "exchange_once", side_effect=[
                {"action": "scheduler", "_follow_repairs": 1}, {"action": "scheduler",
                 "root_cause": "invalid branch"}]) as send:
            result = relay.relay("gpu", "/job")
        self.assertEqual(result["root_cause"], "invalid branch")
        self.assertEqual(send.call_args.args[1], "/job/repair-1")

"""Adaptive decisions, clean remeasurement and resumable evidence acquisition."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from infrarsi import agent, audit
from infrarsi.adapters import Target, read_task
from infrarsi.controller import Loop

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"

PROBE = {"action": "probe", "probe": "scheduler", "rate": 0,
         "hypothesis": "Repeated work may dominate", "prediction": "Look for repeated inputs"}
CONFIG = {"action": "config", "params": {"flush-ms": 0}, "confidence": "medium",
          "hypothesis": "Flush timer increases TPOT", "prediction": "Lower TPOT",
          "bottleneck": "buffering", "evidence": ["parent"], "expected_gain": [.1, .3],
          "basis": "3 ms delay per token", "alternatives": "Test timer before changing code"}


class AdaptiveLoop(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name) / "out"
        self.task = read_task(EXAMPLES / "cpu.json")
        self.task.update(agent={"mode": "codex", "rounds": 1}, repeat=2, holdout_pairs=2,
                         diagnostics={"mode": "adaptive", "max_probes": 2})
        self.task["budget_per_target"].update(config_trials=1, max_trials=10)

    def loop(self):
        return Loop(self.task, Target(self.task, "cpu"), self.out)

    def test_config_without_profile(self):
        with patch.object(agent, "codex", return_value=CONFIG) as decide:
            report = self.loop().run(True)
        evidence = decide.call_args.args[-1]
        self.assertFalse(evidence["eligible"]["scheduler"])
        self.assertTrue(evidence["inspected_sources"])
        self.assertNotIn("another fox", json.dumps(evidence))
        self.assertFalse(list(self.out.glob("*-observe")))
        self.assertEqual(report["forecasts"][0]["expected_gain"], [.1, .3])
        self.assertIsNotNone(report["forecasts"][0]["observed_dev_gain"])
        audit.verify(self.out)

    def test_resume_after_probe_and_recheck_exact_site(self):
        with patch.object(agent, "codex", side_effect=[PROBE, KeyboardInterrupt]), \
                self.assertRaises(KeyboardInterrupt):
            self.loop().run(True)

        def edit(settings, root, evidence):
            observation, = evidence["observations"]
            self.assertFalse(evidence["diagnostic_plan"]["choices"])
            self.assertEqual(observation["id"], "p1")
            expected = sum(row["tokens"] for row in self.task["dev"]) * self.task["repeat"]
            self.assertEqual(observation["profile"][0]["calls"], expected)
            site, = evidence["eligible"]["scheduler"]
            self.assertIn(site, evidence["sources"])
            return dict(CONFIG, action="scheduler", params={}, source_probe="p1",
                        evidence=["parent", "p1"], edits=[{
                            "site": site, "old": "counts.most_common(1)[0][0]",
                            "new": "max(counts, key=counts.get)"}])

        with patch.object(agent, "codex", side_effect=edit) as decide:
            self.loop().run(True, resume=True)
        self.assertEqual(decide.call_count, 1)
        for label in ("observe", "hit-check"):
            artifact, = self.out.glob(f"*-{label}/result.json")
            result = json.loads(artifact.read_text())
            self.assertEqual((result["probe"], result["profile_rate"]), ("scheduler", 0))
            self.assertNotIn("score", result)
        self.assertTrue((self.out / "proposal-0/comparison.json").exists())
        audit.verify(self.out)

    def test_probe_failure_can_be_followed_by_abstention(self):
        replies = [PROBE, {"action": "stop", "stop": "Insufficient attribution"}]
        with patch.object(agent, "codex", side_effect=replies) as decide, \
                patch("infrarsi.execution.trials.measure_profile", side_effect=ValueError("no hits")):
            report = self.loop().run(True)
        observation, = decide.call_args.args[-1]["observations"]
        self.assertEqual(observation["error"], "no hits")
        self.assertNotIn("eligible", observation)
        self.assertIn("stop_reason", report)
        self.assertFalse(list(self.out.glob("*-candidate")))

    def test_budget_rejects_unavailable_probe_before_execution(self):
        self.task["diagnostics"]["max_probes"] = 0
        with patch.object(agent, "codex", return_value=PROBE), \
                self.assertRaisesRegex(RuntimeError, "over-budget"):
            self.loop().run(True)
        self.assertFalse(list(self.out.glob("*-observe")))

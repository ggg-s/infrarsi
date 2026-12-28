"""Small deterministic examples of process-level inference and audit."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from infrarsi import audit, evaluation
from infrarsi.adapters import read_task, Target
from infrarsi.benchmark import reliability, summarize
from infrarsi.controller import Loop

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


class Reliability(unittest.TestCase):
    def test_sign_and_order_bound(self):
        row = reliability.inference([.07, .04, .05, .06, .09, .08], .03)
        self.assertEqual(row["sign_p"], 1 / 64)
        self.assertEqual(row["lower_bound"], .04)
        self.assertEqual(row["coverage"], 63 / 64)
        self.assertEqual(row["ab_median"], .07)
        self.assertEqual(row["ba_median"], .06)
        row = reliability.inference([.03, .04, .05, .06, .09, .08], .03)
        self.assertEqual(row["sign_p"], 7 / 64)
        self.assertEqual(row["lower_bound"], .03)
        self.assertEqual(reliability.inference(list(range(10)), 2)["lower_bound"], 1)
        with self.assertRaises(ValueError):
            reliability.inference([.1]*5, .03)

    def test_no_invalid_or_infeasible_pairs(self):
        def arm(score):
            return {"score": [True, score]}

        pairs = [{"reference": arm(-100), "challenger": arm(-95)} for _ in range(6)]
        outcome = evaluation.verdict(pairs, True, .03, True)
        self.assertTrue(outcome["accepted"])
        self.assertEqual(outcome["statistics"]["lower_bound"], .05)
        pairs[0]["challenger"] = arm(-97)
        self.assertFalse(evaluation.verdict(pairs, True, .03, True)["accepted"])
        pairs[0]["challenger"] = {"error": "bad output"}
        self.assertFalse(evaluation.verdict(pairs, True, .03, True)["accepted"])
        for pair in pairs:
            pair.update(reference={"score": [False, .8]}, challenger=arm(1))
        self.assertFalse(evaluation.verdict(pairs, True, .03, True)["accepted"])

    def test_median_preserves_slo_failures(self):
        task = {"slo": {"ttft_ms": 50, "tpot_ms": 50, "attainment": 1}}

        def sample(t, seconds):
            row = dict(ttft_ms=t, tpot_ms=3, lag_ms=0, correct=True, **{"class": "short"})
            return summarize(dict(rows=[row], rate=0, elapsed_s=seconds), task)

        rows = [sample(20, 1), sample(30, .5), sample(90, .1)]
        agg = reliability.aggregate(rows)
        self.assertEqual(agg["goodput_rps"], 1)
        self.assertEqual(agg["p99_ttft_ms"], 30)
        self.assertFalse(agg["passed"])
        self.assertEqual(agg["classes"]["short"]["limit_misses"]["ttft_ms"], 1)
        rows[1]["valid"] = False
        with self.assertRaises(ValueError):
            reliability.aggregate(rows)

    def test_precommitment(self):
        task = read_task(EXAMPLES / "qwen35-4b-stable.json")
        for override in ({"statistics": {"windows": 2}}, {"aa_repeats": 2},
                         {"holdout_pairs": 4}, {"holdout_pairs": 7},
                         {"min_gain": float("nan")}, {"statistics": {"windows": True}}):
            with self.assertRaises(ValueError):
                reliability.settings({**task, **override}, True)

    def test_repeated_end_to_end_and_tamper(self):
        task = read_task(EXAMPLES / "cpu.json")
        task.update(statistics={"windows": 3}, aa_repeats=3, holdout_pairs=6, repeat=2)
        task["agent"]["rounds"] = 1
        task["budget_per_target"].update(max_trials=24, config_trials=1)
        with TemporaryDirectory() as tmp:
            out = Path(tmp) / "cpu"
            report = Loop(task, Target(task, "cpu"), out).run(True)
            self.assertEqual(report["verdict"]["statistics"]["pairs"], 6)
            self.assertTrue(audit.verify(out)["verified"])
            path = out / "002-control/requests-0-w1.json"
            data = json.loads(path.read_text())
            data["elapsed_s"] *= 1.01
            path.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError, "Measurement mismatch"):
                audit.verify(out)

"""Regression cases for scoring, adapter selection and patch isolation."""
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from pathlib import Path
import tempfile
import threading
import unittest

from infrarsi import agent, benchmark
from infrarsi.adapters import Target, read_task
from infrarsi.controller import Loop


EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


class MeasurementTests(unittest.TestCase):
    def test_minor_class_and_client_lag(self):
        task = read_task(EXAMPLES / "cpu.json")
        task["slo"]["attainment"] = .9
        row = {"class": "short", "correct": True, "ttft_ms": 20, "tpot_ms": 4, "lag_ms": 0}
        last = {**row, "class": "long", "ttft_ms": 1000}
        obs = {"rows": [row] * 19 + [last], "rate": 10, "elapsed_s": 2.5}
        report = benchmark.summarize(obs, task)
        self.assertFalse(report["passed"])
        self.assertEqual(report["goodput_rps"], 9.5)
        last["lag_ms"] = 900
        with self.assertRaises(ValueError):
            benchmark.score([benchmark.summarize(obs, task)], "goodput_rps")

    def test_wrong_output_cannot_win(self):
        task = read_task(EXAMPLES / "cpu.json")
        bad = {"class": "x", "ttft_ms": 1, "tpot_ms": 0, "lag_ms": 0, "correct": False}
        obs = {"rows": [bad], "rate": 0, "elapsed_s": .001}
        with self.assertRaises(ValueError):
            benchmark.score([benchmark.summarize(obs, task)], "p99_ttft_ms")

    def test_four_launchers(self):
        task = read_task(EXAMPLES / "engines.json")
        for name in task["targets"]:
            with self.subTest(name=name):
                target = Target(task, name)
                cmd = target.command(target.base, 9999)
                ascend = name.endswith("ascend")
                var = "ASCEND_RT_VISIBLE_DEVICES" if ascend else "CUDA_VISIBLE_DEVICES"
                self.assertEqual(target.env([])[var], "0")
                self.assertEqual("vllm_ascend" in target.packages, name == "vllm-ascend")
                self.assertEqual("npu" in cmd, name == "sglang-ascend")
                configs = list(target.configurations())
                self.assertEqual(configs[0], target.base)
                self.assertEqual(len(configs), 9)

    def test_unauthorized_edit_rejected(self):
        with tempfile.TemporaryDirectory() as root:
            change = {"hypothesis": "test", "prediction": "test",
                      "edits": [{"site": "../other.py:example"}]}
            with self.assertRaises(ValueError):
                agent.apply_edits(Path(root), change, set())


class AgentEndpoint(BaseHTTPRequestHandler):
    """Exercise the remote JSON protocol without calling a model provider."""
    def do_POST(self):
        data = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        evidence = json.loads(data["messages"][1]["content"])
        self.server.evidence = evidence
        key = evidence["profile"][0]["site"]
        proposal = {
            "hypothesis": "Repeated transition lookups",
            "prediction": "Faster repeated inference",
            "edits": [{"site": key, "old": "    counts = Counter(",
                       "new": "    cache = next_token.__dict__\n"
                              "    if previous in cache:\n"
                              "        return cache[previous]\n"
                              "    counts = Counter("},
                      {"site": key, "old": "    return counts.most_common(1)[0][0] if counts else \"a\"",
                       "new": "    cache[previous] = counts.most_common(1)[0][0] if counts else \"a\"\n"
                              "    return cache[previous]"}],
        }
        self.send_response(200)
        self.end_headers()
        response = {"choices": [{"message": {"content": json.dumps(proposal)}}]}
        self.wfile.write(json.dumps(response).encode())


class LoopTests(unittest.TestCase):
    def test_http_proposal_clean_replay_and_reference_capture(self):
        task = read_task(EXAMPLES / "cpu.json")
        for row in task["dev"] + task["holdout"]:
            del row["expected"]
        with HTTPServer(("127.0.0.1", 0), AgentEndpoint) as server, tempfile.TemporaryDirectory() as tmp:
            task["agent"] = {"mode": "openai", "model": "test", "rounds": 1,
                             "url": f"http://127.0.0.1:{server.server_port}/v1/chat/completions"}
            task["holdout_pairs"] = 2
            target = Target(task, "cpu")
            out = Path(tmp) / "run"
            src = target.packages["cpu_engine"] / "model.py"
            original = src.read_bytes()
            thread = threading.Thread(target=server.serve_forever)
            thread.start()
            try:
                report = Loop(task, target, out).run(True)
            finally:
                server.shutdown()
                thread.join()
            self.assertEqual(src.read_bytes(), original)
            self.assertNotIn("another fox", json.dumps(server.evidence))
            self.assertEqual(report["verdict"]["chosen"], "candidate")
            self.assertTrue((out / "accepted.patch").is_file())
            self.assertTrue((out / "launch.sh").is_file())

import json
import time
import unittest
from unittest.mock import patch

from infrarsi.correctness import Violation, policy, scores


class ScoreGate(unittest.TestCase):
    def setUp(self):
        self.cfg = policy.settings({})
        self.item = {"prompt": "x", "expected": "response", "tokens": 1}
        self.choice = {"text": "response", "token_ids": [42], "finish_reason": "length",
                       "logprobs": {"token_logprobs": [-.5], "top_logprobs": [{"a": -.5, "b": -1.1}]}}

    def request(self, choice):
        with patch.object(scores.http.client, "HTTPConnection") as http:
            response = http.return_value.getresponse.return_value
            response.status = 200
            response.read.return_value = json.dumps({"choices": [choice]}).encode()
            output = scores.read_scores(1234, {"model": "test"}, self.item, time.monotonic() + 10, 2)
            payload = json.loads(http.return_value.request.call_args.args[2])
            self.assertTrue(payload["return_token_ids"])
            self.assertEqual(payload["logprobs"], 2)
            return output

    def test_same_decoded_text_different_distribution(self):
        expected = self.request(self.choice)
        scores.compare([expected], [expected], self.cfg)
        for change in ({"ids": [41]}, {"finish": "stop"}, {"values": [-.01]},
                       {"top": [{"a": -.5, "c": -1.1}]}, {"top": [{"a": -.5, "b": -2.1}]}):
            with self.assertRaises(Violation):
                scores.compare([expected], [dict(expected, **change)], self.cfg)

    def test_missing_or_bad_data_fails_closed(self):
        for change in ({"logprobs": None}, {"token_ids": []}, {"finish_reason": None},
                       {"logprobs": {"token_logprobs": [float("nan")], "top_logprobs": [{"a": 0}]}}):
            with self.assertRaises(Violation):
                self.request(dict(self.choice, **change))

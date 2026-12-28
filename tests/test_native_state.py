"""Native engine state contracts on lightweight, API-shaped fixtures."""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace as NS
import unittest

from infrarsi.correctness import state, Violation
from infrarsi.correctness.native import ascend, release, sglang, vllm


def decision():
    return NS(num_scheduled_tokens={"new": 4, "old": 1}, total_num_scheduled_tokens=5,
              scheduled_new_reqs=[NS(req_id="new", num_computed_tokens=0, block_ids=([0],))],
              scheduled_cached_reqs=NS(req_ids=["old"]), preempted_req_ids=set())


class VllmState(unittest.TestCase):
    def test_config_inherits_scheduler_verification(self):
        from infrarsi.search.candidates import validate

        child = NS(actions={"scheduler", "config"})
        executor = NS(target=NS(engine="vllm"))
        calls = []

        def run(variant, label, **kwargs):
            calls.append((label, kwargs["probe"]))
            return {"scheduler_state": {"vllm": {"active": 1}}}

        executor.run = run
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            validate(executor, child, "config", set(), {"probe": "scheduler"}, path, 1)
            self.assertEqual(calls, [("state-check", "scheduler")])
            self.assertTrue((path / "state.json").is_file())
            executor.run = lambda *a, **kw: {}
            with self.assertRaisesRegex(Violation, "native scheduler state"):
                validate(executor, child, "config", set(), {}, path, 2)

    def setUp(self):
        self.output = decision()
        block = self.block = NS(block_id=0, ref_cnt=2, is_null=False)
        null = NS(block_id=1, ref_cnt=0, is_null=True)
        pool = NS(blocks=[block, null], null_block=null, get_num_free_blocks=lambda: 0)
        self.manager = NS(block_pool=pool, get_blocks=lambda rid: NS(blocks=([null], [block])))
        self.owner = NS(running=[NS(request_id=key, num_computed_tokens=1)
                                 for key in ("new", "old")], waiting=[], skipped_waiting=[],
                        max_num_running_reqs=2, max_num_scheduled_tokens=5, kv_cache_manager=self.manager)

    def test_shared_blocks_and_null_blocks(self):
        self.assertEqual(vllm.validate(self.owner, self.output)["live_blocks"], 1)
        self.block.ref_cnt = 1
        with self.assertRaisesRegex(ValueError, "reference"):
            vllm.validate(self.owner, self.output)

    def test_release_with_shared_prefix(self):
        after = release.vllm(self.manager, self.owner.running[0])
        with self.assertRaisesRegex(ValueError, "decrement"):
            after()
        self.block.ref_cnt -= 1
        self.assertEqual(after()["released_blocks"], 1)

    def test_queue_and_budget(self):
        self.owner.skipped_waiting = [self.owner.running[0]]
        with self.assertRaisesRegex(ValueError, "multiple queue"):
            vllm.validate(self.owner, self.output)
        self.owner.skipped_waiting = []
        self.owner.max_num_scheduled_tokens = 4
        with self.assertRaisesRegex(ValueError, "capacity"):
            vllm.validate(self.owner, self.output)

    def test_worker_and_scheduler_outputs(self):
        self.assertEqual(ascend.worker(self.output)["tokens"], 5)
        self.output.scheduled_new_reqs[0].block_ids = ([-2],)
        with self.assertRaisesRegex(ValueError, "block ID"):
            ascend.worker(self.output)
        for key, value in (("preempted_req_ids", {"old"}), ("total_num_scheduled_tokens", 8),
                           ("scheduled_cached_reqs", NS(req_ids=["new"]))):
            output = decision()
            setattr(output, key, value)
            with self.assertRaises(ValueError):
                vllm.output_stats(output)


class Table:
    shape = (4, 12)

    def __getitem__(self, key):
        return {(1, 4): 41, (2, 6): 43}[key]


class SrtState(unittest.TestCase):
    def setUp(self):
        self.batch = NS(reqs=[NS(rid="a", kv=NS(req_pool_idx=1)), NS(rid="b", req_pool_idx=2)],
                        req_pool_indices=[1, 2], req_to_token_pool=NS(req_to_token=Table()),
                        seq_lens_cpu=[5, 7], out_cache_loc=[41, 43],
                        forward_mode=NS(is_extend=lambda: False, is_decode=lambda: True))

    def test_decode_ownership(self):
        self.assertEqual(sglang.validate(None, self.batch)["tokens"], 2)
        for attribute, value in [("req_pool_indices", [1, 1]), ("seq_lens_cpu", [0, 1]),
                                 ("out_cache_loc", [41, 41]), ("out_cache_loc", [41, 45])]:
            with self.subTest(attribute=attribute):
                with self.assertRaises(ValueError):
                    sglang.validate(None, NS(**{**vars(self.batch), attribute: value}))

    def test_extend_and_release(self):
        self.batch.forward_mode = NS(is_extend=lambda: True, is_decode=lambda: False)
        self.batch.extend_num_tokens = 3
        with self.assertRaisesRegex(ValueError, "prefill"):
            sglang.validate(None, self.batch)
        req = self.batch.reqs[0]
        pool = NS(free_slots=[])
        after = release.sglang(pool, req)
        req.kv.req_pool_idx = None
        pool.free_slots.append(1)
        self.assertEqual(after()["released_slots"], 1)
        pool.free_slots.append(1)
        with self.assertRaisesRegex(ValueError, "exactly once"):
            after()

    def test_npu_metadata_and_missing_state(self):
        batch = self.batch
        batch.batch_size, batch.input_ids, batch.seq_lens = 2, [1, 2], [5, 7]
        self.assertEqual(ascend.attention(batch)["scheduled"], 2)
        batch.seq_lens_cpu = [6, 7]
        with self.assertRaisesRegex(ValueError, "host sequence"):
            ascend.attention(batch)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "states"
            path.mkdir()
            (path / "0.jsonl").write_text(json.dumps({"kind": "sglang", "scheduled": 1}))
            with self.assertRaisesRegex(Violation, "missing live"):
                state.summarize(path.parent, ["sglang", "ascend_attention"])

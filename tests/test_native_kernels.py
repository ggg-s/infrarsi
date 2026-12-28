import importlib.util
import unittest
from types import SimpleNamespace as NS

from infrarsi.correctness import contracts
from infrarsi.correctness.numerical import Difference


@unittest.skipUnless(importlib.util.find_spec("torch"), "requires torch")
class Oracles(unittest.TestCase):
    def setUp(self):
        import torch
        from infrarsi.correctness.oracles import validate
        self.t = torch
        self.validate = validate

    def check(self, site, args, result, wrong):
        good = (result, args, {})
        metrics = self.validate(site, (args, {}), good, good, .001, .001)
        self.assertNotEqual(metrics["contract"], "generic")
        with self.assertRaises(Difference):
            self.validate(site, (args, {}), good, (wrong, args, {}), .001, .001)

    def test_vllm_linear_drops_unused_module(self):
        t = self.t
        site = "vllm/model_executor/layers/utils.py:default_unquantized_gemm"
        def linear(layer, x, weight, bias=None):
            return t.nn.functional.linear(x, weight, bias)
        fn = NS(default_unquantized_gemm=linear)
        args = (object(), t.ones(2, 3), t.nn.Parameter(t.ones(4, 3)))
        inputs, kwargs = contracts.encode(site, linear, args, {})
        self.assertIsNone(inputs[0])
        logits, args, _ = contracts.invoke(fn, site, inputs, kwargs)
        self.check(site, args, logits, logits + .5)

    def test_srt_weightless_and_npu_residual(self):
        x = self.t.tensor([[3., 4.]])
        eps = 1e-6
        norm = lambda y: y * (y.square().mean(-1, keepdim=True) + eps).rsqrt()
        self.check("sglang/srt/layers/attention/mamba/mamba1.py:rms_normalize",
                   (x, eps), norm(x), x)
        site = "sglang/srt/hardware_backend/npu/ops.py:npu_add_rms_norm_batch_invariant"
        self.check(site, (x, x, self.t.ones(2), eps), (norm(2*x), None, 2*x),
                   (norm(2*x), None, x))

    def test_npu_method_rebuild_and_srt(self):
        t = self.t
        class Rms(t.nn.Module):
            def forward_oot(self, x, residual=None):
                return x * (x.square().mean(-1, keepdim=True) + self.variance_epsilon).rsqrt() * self.weight
            forward_npu = forward_oot

        owner = Rms()
        owner.weight = t.nn.Parameter(t.ones(4))
        owner.variance_epsilon = 1e-6
        x = t.arange(4.)
        for site in ("vllm_ascend/ops/layernorm.py:AscendRMSNorm.forward_oot",
                     "sglang/srt/layers/layernorm.py:RMSNorm.forward_npu"):
            args, kw = contracts.encode(site, Rms.forward_oot, (owner, x), {})
            result, args, _ = contracts.invoke(NS(AscendRMSNorm=Rms, RMSNorm=Rms), site, args, kw)
            self.check(site, args, result, x)

    def test_srt_cuda_variance_width_and_quantization(self):
        t = self.t
        site = "sglang/srt/layers/layernorm.py:RMSNorm.forward_cuda"

        class Rms(t.nn.Module):
            def forward_cuda(self, x, residual=None, post_residual_addition=None, quant_linear=None):
                assert self.use_jit_rmsnorm is False
                return x * self.weight * t.rsqrt(x[..., :1].square() + self.variance_epsilon)

        owner = Rms()
        owner.weight = t.ones(2)
        owner.use_jit_rmsnorm = False
        owner.variance_epsilon = 1e-6
        owner.variance_size_override = 1
        inputs = (owner, t.tensor([[2., 8.]]))
        with self.assertRaisesRegex(ValueError, "quantized"):
            contracts.encode(site, Rms.forward_cuda, inputs, {"quant_linear": object()})
        args, kw = contracts.encode(site, Rms.forward_cuda, inputs, {})
        result, args, _ = contracts.invoke(NS(RMSNorm=Rms), site, args, kw)
        good = (result, args, {})
        stats = self.validate(site, (args, {}), good, good, .001, .001)
        self.assertLess(stats["rms_fp64"], 1e-5)

    def test_gdn_inactive_state_and_collisions(self):
        t = self.t
        site = "vllm/model_executor/layers/fla/ops/fused_recurrent.py:fused_recurrent_gated_delta_rule_packed_decode"
        # One query/key head, two value heads. The second row is padding.
        packed = t.tensor([[1., 1., 2., 4.], [2., 2., 8., 8.]])
        zeros = t.zeros(2, 2)
        states = t.zeros(3, 2, 1, 1)
        inputs = (packed, zeros, zeros, t.zeros(2), t.zeros(2), 1., states,
                  t.zeros(2, 1, 2, 1), t.tensor([1, -1]), False)
        state, out = states.clone(), inputs[7].clone()
        state[1, :, 0, 0] = out[0, 0, :, 0] = t.tensor([1., 2.])
        post = (*inputs[:6], state, out, *inputs[8:])
        good = ((out, state), post, {})
        result = self.validate(site, (inputs, {}), good, good, .001, .001)
        self.assertEqual(result["state_fp64"], 0)
        state[0] = .01
        with self.assertRaisesRegex(Difference, "unrelated"):
            self.validate(site, (inputs, {}), good, good, .001, .001)
        inputs[8][1] = 1
        with self.assertRaisesRegex(Difference, "colliding"):
            self.validate(site, (inputs, {}), good, good, .001, .001)

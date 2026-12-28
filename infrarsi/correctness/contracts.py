"""Replay codecs for real serving entry points. Used by isolated target interpreters."""
import inspect


def family(site):
    package, symbol = site.split(":")
    if package.startswith("vllm/") and symbol == "default_unquantized_gemm":
        return "vllm_linear"
    if package.startswith("vllm/") and symbol == "fused_recurrent_gated_delta_rule_packed_decode":
        return "vllm_gdn"
    if package.startswith("vllm_ascend/") and symbol in (
            "AscendRMSNorm.forward_oot", "AscendGemmaRMSNorm.forward_oot"):
        return "ascend_rms"
    if package.startswith("sglang/") and symbol in ("RMSNorm.forward_npu", "RMSNorm.forward_cuda"):
        return "srt_rms"
    if package.startswith("sglang/") and symbol == "npu_add_rms_norm_batch_invariant":
        return "srt_npu_add_rms"
    if package.startswith("sglang/") and symbol == "rms_normalize":
        return "srt_weightless_rms"
    return "generic"


def plain(tensor):
    import torch
    if isinstance(tensor, torch.Tensor) and type(tensor) is not torch.Tensor:
        return tensor.as_subclass(torch.Tensor)
    return tensor


def encode(site, fn, args, kwargs):
    kind = family(site)
    if kind == "generic":
        return args, kwargs
    bound = inspect.signature(fn).bind(*args, **kwargs)
    bound.apply_defaults()
    if kind in ("ascend_rms", "srt_rms"):
        owner = bound.arguments["self"]
        fields = ("weight", "bias", "variance_epsilon", "bias_loaded", "fp32_residual",
                  "cast_x_before_out_mul", "variance_size_override", "override_orig_dtype",
                  "_quant_linear", "weight_size", "use_weight", "hidden_size",
                  "use_jit_rmsnorm", "has_weight")
        if (getattr(owner, "_quant_linear", None) is not None or
                bound.arguments.get("quant_linear") is not None):
            raise ValueError("quantized RMS needs a task-specific verifier")
        bound.arguments["self"] = {k: plain(getattr(owner, k)) for k in fields if hasattr(owner, k)}
    if kind == "vllm_linear":
        # The default dispatcher ignores layer. Never serialize a whole model.
        bound.arguments["layer"] = None
    return tuple(map(plain, bound.args)), {k: plain(v) for k, v in bound.kwargs.items()}


def invoke(module, site, args, kwargs):
    import torch
    symbol = site.split(":")[1]
    if family(site) in ("ascend_rms", "srt_rms"):
        name, method = symbol.split(".")
        cls = getattr(module, name)
        owner = cls.__new__(cls)
        torch.nn.Module.__init__(owner)
        for key, value in args[0].items():
            setattr(owner, key, value)
        fn = getattr(cls, method)
        args = (owner, *args[1:])
    else:
        fn = getattr(module, symbol)
    result = fn(*args, **kwargs)
    return result, *encode(site, fn, args, kwargs)

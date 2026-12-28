"""Conditional cost models. Keep device work distinct from end-to-end objectives."""
from collections import Counter


def model_context(architecture, devices, params):
    layers = Counter(architecture.get("layer_types") or [])
    result = {"layer_counts": dict(layers), "tensor_parallel_size": max(1, len(devices))}
    kv = architecture.get("num_key_value_heads")
    dim = architecture.get("head_dim")
    count = layers.get("full_attention")
    dtype = params.get("kv-cache-dtype", "auto")
    if dtype == "auto":
        dtype = params.get("dtype", "auto")
    if dtype == "auto":
        dtype = architecture.get("dtype") or architecture.get("torch_dtype")
    size = {"float16": 2, "half": 2, "bfloat16": 2, "float32": 4,
            "fp8": 1, "fp8_e4m3": 1, "fp8_e5m2": 1}.get(dtype)
    if all((kv, dim, count, size)) and not architecture.get("kv_lora_rank"):
        result["full_attention_kv_bytes_per_token"] = 2 * kv * dim * count * size
        result["assumption"] = ("Logical K+V across full attention layers before TP replication, "
                                "excluding recurrent state, allocator and page overhead")
    return result


def opportunities(profile):
    total = profile.get("device_ms")
    if not total:
        return []
    result = []
    for index, kernel in enumerate(profile.get("kernels", [])):
        share = kernel["device_ms"] / total
        result.append({"kernel_index": index, "device_share": round(share, 7),
                       "work_saved_if_10pct_shorter": round(share * .1, 7),
                       "work_saved_if_50pct_shorter": round(share * .5, 7)})
    return result


def decision_context(task, target, manifest, best, calibration):
    spread = calibration.get("relative_range")
    threshold = task.get("min_gain", .03)
    return {"model_cost": model_context(manifest.get("architecture", {}), target.devices,
                                        best["params"]),
            "engine_revisions": {name: item.get("commit") for name, item in
                                 manifest.get("packages", {}).items()},
            "min_gain": threshold, "aa_relative_range": spread,
            "screening_reference": max(threshold, spread or 0),
            "semantics": ("Shares refer to summed device work within one capture. "
                          "Neither additive across probes nor forecasts of SLO or goodput. "
                          "A/A range is descriptive, not a confidence interval.")}

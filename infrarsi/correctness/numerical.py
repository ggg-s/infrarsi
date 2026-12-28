"""Run in the device interpreter. Compare nested outputs and mutated input state."""
import math


class Difference(ValueError):
    def __init__(self, path, reason, **metrics):
        self.details = dict(path=path, reason=reason, **metrics)
        super().__init__(reason)


def compare(reference, actual, atol, rtol, original_inputs=None):
    import torch

    metrics = {"tensors": 0, "max_abs_error": 0., "max_rel_error": 0.,
               "max_mean_abs_error": 0., "min_cosine": 1.}

    def walk(left, right, path, before=None):
        if type(left) is not type(right):
            raise Difference(path, "type changed")
        if isinstance(left, torch.Tensor):
            if left.shape != right.shape or left.dtype != right.dtype or left.stride() != right.stride():
                raise Difference(path, "shape, stride or dtype changed")
            metrics["tensors"] += 1
            if not left.numel():
                return
            if (isinstance(before, torch.Tensor) and torch.equal(before, left)
                    and not torch.equal(before, right)):
                raise Difference(path, "unexpected mutation of read-only input")
            if not (left.is_floating_point() or left.is_complex()):
                if not torch.equal(left, right):
                    raise Difference(path, "integer or boolean tensor changed")
                return
            if not (torch.isfinite(left).all() and torch.isfinite(right).all()):
                raise Difference(path, "non-finite tensor")
            if torch.equal(left, right):
                return  # Immutable weights and unchanged cache rows need no FP64 workspace.
            if left.numel() > (1 << 20):
                axis = max(range(left.ndim), key=left.size)
                for i, pair in enumerate(zip(left.chunk(2, axis), right.chunk(2, axis))):
                    walk(*pair, f"{path}.part{i}")
                metrics["tensors"] -= 2
                return
            dtype = torch.complex128 if left.is_complex() else torch.float64
            a, b = left.to(dtype), right.to(dtype)
            delta = (a - b).abs()
            peak = delta.max().item()
            rel = (delta / a.abs().clamp_min(1e-12)).max().item()
            if not math.isfinite(peak) or not math.isfinite(rel):
                raise Difference(path, "error overflow")
            metrics["max_abs_error"] = max(metrics["max_abs_error"], peak)
            metrics["max_rel_error"] = max(metrics["max_rel_error"], rel)
            metrics["max_mean_abs_error"] = max(metrics["max_mean_abs_error"], delta.mean().item())
            if not a.is_complex():
                norms = a.norm().item() * b.norm().item()
                if norms and math.isfinite(norms):
                    cosine = (a * b).sum().item() / norms
                    metrics["min_cosine"] = min(metrics["min_cosine"], cosine)
            mask = delta > (atol + rtol * a.abs())
            if mask.any():
                raise Difference(path, "tensor tolerance exceeded", max_abs_error=peak,
                                 max_rel_error=rel, mismatches=int(mask.sum()), shape=list(a.shape))
        elif isinstance(left, (tuple, list)):
            if len(left) != len(right):
                raise Difference(path, "length changed")
            for i, pair in enumerate(zip(left, right)):
                previous = before[i] if isinstance(before, (list, tuple)) and i < len(before) else None
                walk(*pair, f"{path}[{i}]", previous)
        elif isinstance(left, dict):
            if left.keys() != right.keys():
                raise Difference(path, "keys changed")
            for i, key in enumerate(left):
                previous = before.get(key) if isinstance(before, dict) else None
                walk(left[key], right[key], f"{path}.field{i}", previous)
        elif isinstance(left, float):
            if not (math.isfinite(left) and math.isfinite(right)) or left != right:
                raise Difference(path, "scalar changed or non-finite")
        elif left != right:
            raise Difference(path, "value changed")

    walk(reference, actual, "output_and_state", (None, *original_inputs) if original_inputs else None)
    if not metrics["tensors"]:
        raise Difference("output_and_state", "no tensor evidence")
    return metrics

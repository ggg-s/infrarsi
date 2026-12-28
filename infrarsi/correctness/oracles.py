"""Extra independent references on CPU, in addition to original/candidate parity."""
import torch

if __package__:
    from .contracts import family
    from .numerical import Difference
else:
    from contracts import family
    from numerical import Difference


def validate(site, inputs, golden, actual, atol, rtol):
    kind = family(site)
    args = inputs[0]
    summary = {"contract": kind}
    if kind == "generic":
        return summary

    def check(ref, left, right, label):
        if left.shape != ref.shape or right.shape != ref.shape or not torch.isfinite(ref).all():
            raise Difference(label, "invalid oracle reference or shape")
        error = (right.double() - ref).abs()
        original = (left.double() - ref).abs()
        if (error > original + atol + rtol * ref.abs()).any():
            raise Difference(label, "regression relative to independent reference")
        summary[label] = max(summary.get(label, 0.), error.max().item() if ref.numel() else 0.)

    if kind == "vllm_linear":
        _, x, weight, bias = args
        for start in range(0, weight.shape[0], 2048):
            rows = slice(start, start + 2048)
            y = torch.nn.functional.linear(x.double(), weight[rows].double(),
                                           None if bias is None else bias[rows].double())
            check(y, golden[0][..., rows], actual[0][..., rows], "linear_fp64")
    elif kind == "vllm_gdn":
        packed, a, b, log_a, dt, scale, state, _, indices, normalize = args
        ids = indices.long().reshape(-1)
        active = ids[ids >= 0]
        if (len(ids) != packed.shape[0] or (active >= len(state)).any() or
                len(active.unique()) != len(active)):
            raise Difference("gdn", "invalid or colliding state indices")
        _, hv, v, k = state.shape
        width = (packed.shape[-1] - hv * v) // 2
        q, key, value = packed.double().split([width, width, hv * v], dim=-1)
        def expand(x):
            x = x.view(len(ids), -1, k)
            if normalize:
                x = x * torch.rsqrt(x.square().sum(-1, keepdim=True) + 1e-6)
            return x.repeat_interleave(hv // x.shape[1], dim=1)
        q, key = expand(q) * scale, expand(key)
        gate = (-log_a.double().exp() * torch.nn.functional.softplus(a.double() + dt.double())).exp()
        old = state[active].double() * gate[ids >= 0, :, None, None]
        key = key[ids >= 0]
        delta = value.view(len(ids), hv, v)[ids >= 0] - (old * key.unsqueeze(-2)).sum(-1)
        # The packed kernel rounds sigmoid to the gate dtype before the update.
        beta = b.sigmoid().double()[ids >= 0]
        new = old + (delta * beta[..., None]).unsqueeze(-1) * key.unsqueeze(-2)
        out = packed.new_zeros((len(ids), hv, v), dtype=torch.float64)
        out[ids >= 0] = (new * q[ids >= 0].unsqueeze(-2)).sum(-1)
        check(out[:, None], golden[1][7], actual[1][7], "decode_fp64")
        check(new, golden[1][6][active], actual[1][6][active], "state_fp64")
        untouched = torch.ones(len(state), dtype=torch.bool)
        untouched[active] = False
        if not torch.equal(state[untouched], actual[1][6][untouched]):
            raise Difference("gdn", "unrelated recurrent state modified")
    else:
        bias = None
        if kind == "srt_weightless_rms":
            x, eps = args
            residual, weight = None, 1.
        elif kind == "srt_npu_add_rms":
            x, residual, weight, eps = args
        else:
            fields, x, residual = args[:3]
            weight, eps = fields["weight"].double(), fields["variance_epsilon"]
            if "Gemma" in site:
                weight = weight + 1
            if fields.get("bias_loaded") or (kind == "ascend_rms" and residual is not None):
                bias = fields.get("bias")
        z = x.double()
        if residual is not None:
            z = z + residual.double()
            if kind == "srt_rms" and len(args) > 3 and args[3] is not None:
                z = z + args[3].double()
            check(z, golden[0][-1], actual[0][-1], "residual_fp64")
        variance_input = z
        if kind == "srt_rms" and site.endswith(".forward_cuda"):
            size = fields.get("variance_size_override")
            if size is not None:
                if not 0 < size <= z.shape[-1]:
                    raise Difference("rms", "invalid variance width")
                variance_input = z[..., :size]
        ref = z * torch.rsqrt(variance_input.square().mean(-1, keepdim=True) + eps) * weight
        if bias is not None:
            ref = ref + bias.double()
        check(ref, golden[0] if residual is None else golden[0][0],
              actual[0] if residual is None else actual[0][0], "rms_fp64")
    return summary

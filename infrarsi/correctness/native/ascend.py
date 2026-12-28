"""Check actual NPU dispatch inputs on the SRT and vllm-ascend paths."""
from .sglang import vector
from .vllm import output_stats


def worker(output):
    stats = output_stats(output)
    for request in output.scheduled_new_reqs:
        if request.num_computed_tokens < 0:
            raise ValueError("negative NPU prefix length")
        if any(idx < 0 for group in request.block_ids for idx in group):
            raise ValueError("negative block ID on NPU worker")
    return stats


def attention(batch):
    size = batch.batch_size
    if not size:
        return {"scheduled": 0, "tokens": 0}
    lengths = vector(batch.seq_lens)
    if len(lengths) != size or min(lengths) < 0:
        raise ValueError("Ascend sequence metadata mismatch")
    host = getattr(batch, "seq_lens_cpu", None)
    if host is not None and vector(host) != lengths:
        raise ValueError("Ascend device and host sequence lengths differ")
    slots = vector(batch.req_pool_indices)
    if len(slots) != size:
        raise ValueError("Ascend request indices mismatch")
    return {"scheduled": size, "tokens": len(batch.input_ids)}

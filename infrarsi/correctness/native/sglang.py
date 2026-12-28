"""Check SRT batch identity, request pool slots and token allocator writes."""


def vector(values):
    return values.detach().cpu().tolist() if hasattr(values, "detach") else list(values)


def validate(owner, batch):
    if not batch.reqs:
        return {"scheduled": 0, "tokens": 0}
    ids = [req.rid for req in batch.reqs]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate SRT request ID")
    slots = getattr(batch, "req_pool_indices_cpu", None)
    if slots is None:
        slots = batch.req_pool_indices
    slots = vector(slots)
    pool = batch.req_to_token_pool
    if (len(slots) != len(ids) or len(slots) != len(set(slots)) or
            any(i < 0 or i >= pool.req_to_token.shape[0] for i in slots)):
        raise ValueError("invalid or aliased request pool slots")
    if any(getattr(req, "kv", req).req_pool_idx != slot
           for req, slot in zip(batch.reqs, slots)):
        raise ValueError("request-to-pool ownership mismatch")
    lengths = vector(batch.seq_lens_cpu if batch.seq_lens_cpu is not None else batch.seq_lens)
    if len(lengths) != len(ids) or any(n <= 0 or n > pool.req_to_token.shape[1] for n in lengths):
        raise ValueError("SRT sequence length outside token table")
    writes = vector(batch.out_cache_loc)
    if len(set(writes)) != len(writes) or any(i < 0 for i in writes):
        raise ValueError("colliding or invalid KV writes")
    if batch.forward_mode.is_extend() and len(writes) != batch.extend_num_tokens:
        raise ValueError("prefill token and KV write counts differ")
    if batch.forward_mode.is_decode() and not getattr(batch, "spec_info", None):
        if len(writes) != len(slots):
            raise ValueError("decode needs one KV write per sequence")
        # Read the relevant cells only. Never copy the request table to host.
        for slot, length, location in zip(slots, lengths, writes):
            if int(pool.req_to_token[slot, length - 1]) != location:
                raise ValueError("decode KV location does not match request table")
    return {"scheduled": len(slots), "tokens": len(writes), "max_seq_len": max(lengths)}

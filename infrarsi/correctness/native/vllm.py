"""Inspect vLLM V1 scheduler decisions at the scheduler/worker boundary."""


def output_stats(output):
    counts = output.num_scheduled_tokens
    total = output.total_num_scheduled_tokens
    if any(type(n) is not int or n <= 0 for n in counts.values()) or sum(counts.values()) != total:
        raise ValueError("inconsistent scheduled token counts")
    new = [r.req_id for r in output.scheduled_new_reqs]
    cached = list(output.scheduled_cached_reqs.req_ids)
    admitted = new + cached
    if len(set(admitted)) != len(admitted) or set(admitted) != set(counts):
        raise ValueError("new and cached request IDs do not partition scheduled work")
    preempted = set(getattr(output, "preempted_req_ids", None) or ())
    if preempted.intersection(counts):
        raise ValueError("preempted request still scheduled")
    return {"scheduled": len(counts), "tokens": total, "preemptions": len(preempted)}


def validate(owner, output):
    stats = output_stats(output)
    running = [r.request_id for r in owner.running]
    waiting = [r.request_id for q in (owner.waiting, getattr(owner, "skipped_waiting", ()))
               for r in q]
    if len(set(running + waiting)) != len(running) + len(waiting):
        raise ValueError("request occupies multiple queue slots")
    if (len(running) > owner.max_num_running_reqs or
            stats["tokens"] > owner.max_num_scheduled_tokens):
        raise ValueError("scheduler capacity exceeded")
    if not set(output.num_scheduled_tokens).issubset(running):
        raise ValueError("dispatched request is not running")
    manager = owner.kv_cache_manager
    pool = manager.block_pool
    free = pool.get_num_free_blocks()
    if not 0 <= free <= len(pool.blocks):
        raise ValueError("KV pool free count out of bounds")
    refs = {}
    for req in owner.running:
        if req.num_computed_tokens < 0:
            raise ValueError("negative computed token count")
        for group in manager.get_blocks(req.request_id).blocks:
            for block in group:
                if getattr(block, "is_null", False) or block is getattr(pool, "null_block", None):
                    continue
                idx = block.block_id
                if not 0 <= idx < len(pool.blocks) or pool.blocks[idx] is not block:
                    raise ValueError("foreign KV block")
                refs[idx] = refs.get(idx, 0) + 1
                if block.ref_cnt < refs[idx]:
                    raise ValueError("KV reference count below active owners")
    stats.update(running=len(running), waiting=len(waiting), live_blocks=len(refs), free_blocks=free)
    return stats

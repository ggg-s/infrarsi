"""Check ownership before and after deallocation without retaining request data."""


def vllm(manager, request):
    owned = {}
    for group in manager.get_blocks(request.request_id).blocks:
        for block in group:
            if getattr(block, "is_null", False) or block is manager.block_pool.null_block:
                continue
            old = owned.get(block.block_id, (block, block.ref_cnt))[1]
            owned[block.block_id] = (block, old - 1)

    def check():
        if any(expected < 0 or block.ref_cnt != expected for block, expected in owned.values()):
            raise ValueError("incorrect KV reference decrement on release")
        return {"scheduled": int(bool(owned)), "released_blocks": len(owned)}
    return check


def sglang(pool, request):
    state = getattr(request, "kv", request)
    slot = state.req_pool_idx
    available = slot in pool.free_slots

    def check():
        if available or state.req_pool_idx is not None or pool.free_slots.count(slot) != 1:
            raise ValueError("SRT request pool slot not released exactly once")
        return {"scheduled": 1, "released_slots": 1}
    return check

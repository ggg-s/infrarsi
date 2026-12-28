"""Union of recorded device intervals per file and PID, across stream IDs."""
from collections import defaultdict


def activity(events, submissions=None):
    groups = defaultdict(list)
    for _, dur, _, _, endpoint in events:
        (pid, _), start = endpoint
        if dur > 0:
            groups[pid].append((start, start + dur, (submissions or {}).get(endpoint)))
    result = []
    for pid, intervals in groups.items():
        intervals.sort(key=lambda x: x[:2])
        start = end = intervals[0][0]
        linked = pre_submit = gaps = 0
        covered = largest_gap = 0
        for left, right, submitted in intervals:
            if left > end:
                gaps += 1
                if submitted is not None and submitted <= left:
                    linked += left - end
                    pre_submit += max(0, submitted - end)
            largest_gap = max(largest_gap, left - end)
            covered += max(0, right - max(end, left))
            end = max(end, right)
        if end > start:
            result.append({"pid": pid, "events": len(intervals),
                           "span_ms": round((end - start) / 1000, 5),
                           "gaps": gaps, "linked_gap_ms": round(linked / 1000, 5),
                           "before_submit_ms": round(pre_submit / 1000, 5),
                           "after_submit_ms": round((linked - pre_submit) / 1000, 5),
                           "unknown_gap_ms": round((end - start - covered - linked) / 1000, 5),
                           "covered_ms": round(covered / 1000, 5),
                           "uncovered_fraction": round(1 - covered / (end - start), 6),
                           "largest_gap_ms": round(largest_gap / 1000, 5)})
    return result

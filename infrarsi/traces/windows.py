"""Union of recorded device intervals per file and PID, across stream IDs."""
from collections import defaultdict


def activity(events):
    groups = defaultdict(list)
    for _, dur, _, _, ((pid, _), start) in events:
        if dur > 0:
            groups[pid].append((start, start + dur))
    result = []
    for pid, intervals in groups.items():
        intervals.sort()
        start = end = intervals[0][0]
        covered = largest_gap = 0
        for left, right in intervals:
            largest_gap = max(largest_gap, left - end)
            covered += max(0, right - max(end, left))
            end = max(end, right)
        if end > start:
            result.append({"pid": pid, "events": len(intervals),
                           "span_ms": round((end - start) / 1000, 5),
                           "covered_ms": round(covered / 1000, 5),
                           "uncovered_fraction": round(1 - covered / (end - start), 6),
                           "largest_gap_ms": round(largest_gap / 1000, 5)})
    return result

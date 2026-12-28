"""Greedy inference on a stationary bigram corpus."""
from collections import Counter


CORPUS = ("a red fox runs past a blue bird flies past " * 3000).split()
PAIRS = tuple(zip(CORPUS, CORPUS[1:]))


def next_token(previous):
    counts = Counter(right for left, right in PAIRS if left == previous)
    return counts.most_common(1)[0][0] if counts else "a"

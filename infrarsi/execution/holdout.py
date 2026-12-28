"""Rebuild from clean sources and evaluate only the sealed selection."""
from dataclasses import replace
import os
import shutil
import subprocess

from .. import evaluation, patches
from .variant import Variant


def verify(executor, base, tuned, selected):
    task = executor.workload.task
    out = executor.log.out
    threshold = task.get("min_gain", .03)
    repeats = task.get("holdout_pairs", 3)
    reference = Variant(base, tuned["params"])
    (out / "candidate.patch").write_text(selected.patch)
    if reference.identity == selected.identity:
        pairs = [{"reference": executor.run(reference, "reference", split="holdout")}
                 for _ in range(repeats)]
        return evaluation.verdict(pairs, False, threshold)

    clean = base.parent / "clean"
    shutil.copytree(base, clean)
    if selected.patch:
        subprocess.run(["git", "apply", "--no-index", "-"], cwd=clean,
                       env={**os.environ, "GIT_CEILING_DIRECTORIES": str(base.parent)},
                       input=selected.patch, text=True, check=True)
        if patches.diff(base, clean, selected.sites) != selected.patch:
            raise RuntimeError("Patch reconstruction mismatch")
    order = [("reference", reference), ("challenger", replace(selected, root=clean))]
    pairs = []
    for index in range(repeats):
        pair = {}
        for label, variant in (order if index % 2 == 0 else reversed(order)):
            pair[label] = executor.run(variant, label, split="holdout")
        pairs.append(pair)
    return evaluation.verdict(pairs, True, threshold, bool(task.get('statistics')))

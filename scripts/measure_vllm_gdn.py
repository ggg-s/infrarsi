"""Paired CUDA graph timing on a trusted local vLLM packed decode capture."""
import argparse
import importlib.util
import json
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
import tempfile

import torch
from vllm.model_executor.layers.fla.ops import fused_recurrent as reference


def patched_file(workdir, patch):
    relative = Path("vllm/model_executor/layers/fla/ops/fused_recurrent.py")
    target = workdir / relative
    target.parent.mkdir(parents=True)
    shutil.copyfile(reference.__file__, target)
    subprocess.run(["git", "apply", "--no-index", "-"], input=patch.read_bytes(),
                   cwd=workdir, check=True)
    name = reference.__package__ + ".rsi_gdn_trial"
    spec = importlib.util.spec_from_file_location(name, target)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def measure(sample, modules, count, pairs):
    def tensors():
        args, kwargs = torch.load(sample / "inputs.pt", weights_only=True)
        if kwargs or len(args) != 10:
            raise ValueError("Expected an InfraRSI packed decode capture")
        return args

    args = tensors()
    state = args[6].clone()
    expected = torch.load(sample / "golden.pt", weights_only=True)[1]
    graphs = []
    for module in modules:
        fn = module.fused_recurrent_gated_delta_rule_packed_decode
        args[6].copy_(state)
        args[7].fill_(float("nan"))
        fn(*args)
        if not all(torch.equal(args[i], expected[i]) for i in (6, 7)):
            raise ValueError("One-step output or recurrent state differs from recorded result")
        for _ in range(10):
            fn(*args)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            for _ in range(count):
                fn(*args)
        graphs.append(graph)

    def time_graph(graph):
        args[6].copy_(state)
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        graph.replay()
        end.record()
        end.synchronize()
        return start.elapsed_time(end) * 1000 / count

    for graph in graphs:
        time_graph(graph)
    times = []
    for i in range(pairs):
        row = [None, None]
        for j in ([0, 1] if i % 2 == 0 else [1, 0]):
            row[j] = time_graph(graphs[j])
        times.append(row)
    gains = [(a - b) / a for a, b in times]
    return dict(sample=sample.name, shape=list(args[0].shape), dtype=str(args[0].dtype),
                original_us=statistics.median(a for a, b in times),
                candidate_us=statistics.median(b for a, b in times),
                median_time_saved=statistics.median(gains), wins=sum(g > 0 for g in gains),
                exact_single_step=True, pairs_us=times)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tensors", type=Path)
    parser.add_argument("patch", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    samples = sorted(args.tensors.glob("site-*-*"))
    if not samples:
        raise ValueError("No captures")
    with tempfile.TemporaryDirectory() as tmp, torch.cuda.stream(torch.cuda.Stream()):
        modules = reference, patched_file(Path(tmp), args.patch)
        data = dict(repetitions=64, pairs=30, gpu=torch.cuda.get_device_name(),
                    samples=[measure(sample, modules, 64, 30) for sample in samples])
    args.out.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()

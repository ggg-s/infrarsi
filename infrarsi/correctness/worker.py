"""Replay and compare run in different processes with different import paths."""
import importlib
import json
from pathlib import Path
import sys

import torch


def replay(sample, site, backend, output):
    if backend == "ascend":
        import torch_npu  # noqa: F401

    file, symbol = site.split(":")
    module = importlib.import_module(file[:-3].replace("/", "."))
    if Path(module.__file__).resolve() != Path(file).resolve():
        raise ValueError("Replay imported the wrong engine package")
    from contracts import invoke
    args, kwargs = torch.load(sample / "inputs.pt", weights_only=True)
    with torch.inference_mode():
        result = invoke(module, site, args, kwargs)
    if backend != "cpu":
        (torch.npu if backend == "ascend" else torch.cuda).synchronize()
    torch.save(result, output)


def main():
    mode, directory, site, backend, path, atol, rtol = sys.argv[1:]
    sample, output = Path(directory), Path(path)
    if mode == "replay":
        replay(sample, site, backend, output)
        return
    from numerical import compare, Difference

    def load(filename):
        return torch.load(filename, map_location="cpu", weights_only=True)

    try:
        from oracles import validate
        golden, actual, inputs = load(sample / "golden.pt"), load(output), load(sample / "inputs.pt")
        metrics = compare(golden, actual, float(atol), float(rtol), inputs)
        metrics.update(validate(site, inputs, golden, actual, float(atol), float(rtol)))
        print(json.dumps({"passed": True, **metrics}, allow_nan=False))
    except Difference as exc:
        print(json.dumps({"passed": False, **exc.details}, allow_nan=False))


if __name__ == "__main__":
    main()

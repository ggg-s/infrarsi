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
    fn = getattr(module, symbol)
    args, kwargs = torch.load(sample / "inputs.pt", weights_only=True)
    with torch.inference_mode():
        result = fn(*args, **kwargs)
    if backend != "cpu":
        (torch.npu if backend == "ascend" else torch.cuda).synchronize()
    torch.save((result, args, kwargs), output)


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
        metrics = compare(load(sample / "golden.pt"), load(output), float(atol), float(rtol),
                          load(sample / "inputs.pt"))
        print(json.dumps({"passed": True, **metrics}, allow_nan=False))
    except Difference as exc:
        print(json.dumps({"passed": False, **exc.details}, allow_nan=False))


if __name__ == "__main__":
    main()

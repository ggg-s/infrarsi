"""Copied into an ORIGINAL engine snapshot, never installed in the serving package."""
from functools import wraps
import os
from pathlib import Path


def capture(index, site):
    from _infrarsi_contracts import encode
    def decorate(fn):
        @wraps(fn)
        def record(*args, **kwargs):
            root = Path(os.environ["INFRARSI_CAPTURE"])
            if not (root / "active").exists():
                return fn(*args, **kwargs)
            for sample in range(int(os.environ["INFRARSI_SAMPLE_COUNT"])):
                path = root / f"site-{index}-{sample}"
                try:
                    path.mkdir()
                except FileExistsError:
                    continue
                import torch

                torch.save(encode(site, fn, args, kwargs), path / "inputs.pt")
                result = fn(*args, **kwargs)
                torch.save((result, *encode(site, fn, args, kwargs)), path / "golden.pt")
                (path / "complete").touch()
                return result
            return fn(*args, **kwargs)
        return record
    return decorate

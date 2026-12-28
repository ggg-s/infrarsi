"""A package snapshot with its cumulative edits and launch parameters."""
from dataclasses import dataclass
from pathlib import Path

from ..journal import digest


@dataclass(frozen=True)
class Variant:
    root: Path
    params: dict
    patch: str = ""
    sites: frozenset = frozenset()

    actions: frozenset = frozenset({"config"})
    kernel_sites: tuple = ()
    tensor_checked: bool = False

    @property
    def identity(self):
        return digest([self.params, digest(self.patch)])

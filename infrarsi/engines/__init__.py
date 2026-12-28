"""Built-in engine adapters. Each module implements the Engine interface."""
from pathlib import Path
from typing import Optional, Protocol

from . import cpu, sglang, vllm


class Engine(Protocol):
    parameters: set
    scheduler: Optional[str]
    backends: tuple

    def addon(self, backend: str, options: dict) -> Optional[str]: ...
    def launch(self, model: str, backend: str, count: int) -> list: ...
    def profile(self, directory: Path, options: dict) -> tuple: ...


REGISTRY: dict[str, Engine] = {"cpu_engine": cpu, "sglang": sglang, "vllm": vllm}

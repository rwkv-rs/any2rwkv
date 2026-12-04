"""Current/next hidden states and the first layer's values for RWKV value residuals."""

from __future__ import annotations

from pathlib import Path
from tempfile import NamedTemporaryFile

import torch
from safetensors import safe_open
from safetensors.torch import save_file


class LastLayerCache:
    def __init__(self, directory: str | Path, rank: int = 0):
        self.directory = Path(directory)
        self.rank = rank
        self.directory.mkdir(parents=True, exist_ok=True)

    def path(self, generation: str) -> Path:
        return self.directory / f"rank_{self.rank:02d}_{generation}.safetensors"

    def load(self, generation: str = "current") -> torch.Tensor:
        with safe_open(self.path(generation), framework="pt", device="cpu") as tensors:
            return tensors.get_tensor("hidden")

    def load_v_first(self, generation: str = "current") -> torch.Tensor | None:
        with safe_open(self.path(generation), framework="pt", device="cpu") as tensors:
            return tensors.get_tensor("v_first") if "v_first" in tensors.keys() else None

    def store(self, hidden: torch.Tensor, generation: str = "next", *, v_first=None) -> None:
        tensors = {"hidden": hidden}
        if v_first is not None:
            tensors["v_first"] = v_first
        destination = self.path(generation)
        with NamedTemporaryFile(dir=self.directory, delete=False) as temporary:
            path = Path(temporary.name)
        try:
            save_file(
                {
                    name: value.detach().to(device="cpu", copy=True).contiguous()
                    for name, value in tensors.items()
                },
                path.as_posix(),
            )
            path.replace(destination)
        finally:
            path.unlink(missing_ok=True)

    def advance(self) -> None:
        self.path("next").replace(self.path("current"))


__all__ = ["LastLayerCache"]

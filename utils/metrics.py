import torch
from collections.abc import Mapping
from dataclasses import dataclass
from numbers import Real
from typing import Any


@dataclass(frozen=True)
class DiscreteHistogram:
    """Counts for consecutive integer bins, with optional names for those bins."""

    counts: tuple[int, ...]
    labels: tuple[str, ...] | None = None

    def __post_init__(self) -> None:
        if self.labels is not None and len(self.labels) != len(self.counts):
            raise ValueError(
                "Discrete histogram labels must match the number of bins."
            )


@dataclass(frozen=True)
class MultilineValues:
    """A snapshot of labeled scalar values ready to plot together."""

    values: torch.Tensor
    labels: tuple[str, ...]

    def __post_init__(self) -> None:
        if self.values.shape != (len(self.labels),):
            raise ValueError(
                "Multiline labels must match the number of values."
            )


def scalar_metrics(info: Mapping[str, Any]) -> dict[str, float]:
    """Return numeric scalar entries and ignore structured diagnostics."""

    metrics: dict[str, float] = {}

    for name, value in info.items():

        if isinstance(value, torch.Tensor):
            if value.numel() == 1:
                metrics[name] = float(value.detach().item())

        elif isinstance(value, Real) and not isinstance(value, bool):
            metrics[name] = float(value)

    return metrics


def scalar_value(value: Any) -> float | None:

    if isinstance(value, torch.Tensor):
        if value.numel() != 1:
            raise ValueError(
                f"{value!r} must be scalar."
            )
        return float(value.detach().item())
        
    if isinstance(value, Real) and not isinstance(value, bool):
        return float(value)

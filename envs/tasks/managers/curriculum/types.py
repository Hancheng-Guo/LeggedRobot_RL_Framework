import torch
from typing import Any, Protocol, runtime_checkable
from dataclasses import dataclass, field
from collections.abc import Callable, Mapping


@dataclass(frozen=True)
class ContinuousDimensionConfig:
    min_value: float
    max_value: float
    num_cell: int
    dim: int = 1


@dataclass(frozen=True)
class DiscreteDimensionConfig:
    # Providers may name numeric choices for diagnostics.
    values: tuple[float, ...]
    labels: tuple[str, ...] | None = None


CurriculumDimensionConfig = ContinuousDimensionConfig | DiscreteDimensionConfig
CurriculumCellFilter = Callable[
    [dict[str, torch.Tensor], dict[str, torch.Tensor]], dict[str, torch.Tensor]
]


@dataclass(frozen=True)
class CurriculumSpaceConfig:
    """One manager's contribution, before joint cells are constructed."""
    dimensions: dict[str, CurriculumDimensionConfig]
    filters: tuple[CurriculumCellFilter, ...] = ()
    source_config: dict[str, Any] = field(default_factory=dict)
    persistent_assignments: bool = False


CurriculumSpaceConfigs = dict[str, CurriculumSpaceConfig]


@dataclass(frozen=True)
class CurriculumAxis:
    """Display labels and one bin index for each joint cell."""

    labels: tuple[str, ...]
    cell_bins: torch.Tensor


@dataclass(frozen=True)
class CurriculumSpace:
    """Joint candidate intervals built from manager-owned descriptions."""
    dimension_names: tuple[str, ...]
    term_slices: dict[str, slice]
    cell_starts: torch.Tensor
    cell_interval: torch.Tensor
    # Opaque source configuration participates in checkpoint compatibility checks.
    source_config: dict[str, Any] = field(default_factory=dict)
    persistent_assignments: bool = False
    axes: dict[str, CurriculumAxis] = field(default_factory=dict)


class CurriculumSpaceProvider(Protocol):

    @classmethod
    def get_curriculum_space_config(
        cls, config: Mapping[str, Any] | None,
    ) -> CurriculumSpaceConfigs:
        ...


@runtime_checkable
class CurriculumTermProvider(Protocol):

    def get_term(self, name: str) -> Any:
        ...


@runtime_checkable
class CurriculumSampler(Protocol):

    def get_bounds(
        self,
        dimension: str,
        env_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        ...

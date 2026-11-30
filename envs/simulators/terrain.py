"""Backend-neutral terrain geometry and physical application interfaces.

Sampling configuration, allocation and spawn policy belong to task randomization
terms. This module contains no task dependencies or simulator engine imports.
"""
from __future__ import annotations

import math
import torch
from dataclasses import dataclass
from collections.abc import Sequence
from typing import Protocol, TypeAlias, runtime_checkable

from utils import RuntimeContext


TerrainRegionKey: TypeAlias = tuple[str, float, int]


class TerrainCatalog(Protocol):
    """The task supplies geometry for each prebuildable sampling condition."""

    @property
    def conditions(self) -> tuple[tuple[str, float], ...]: ...
    def patch(self, runtime_seed: int, key: TerrainRegionKey) -> TerrainPatch: ...


@dataclass(frozen=True)
class TerrainGeometry:
    """Collision grid dimensions and an optional source of prebuildable patches."""

    patch_size: tuple[float, float]
    grid_shape: tuple[int, int]  # rows (y), columns (x)
    height_bound: float
    catalog: TerrainCatalog | None = None
    platform_capacity: int | None = None

    def __post_init__(self):
        if (
            len(self.patch_size) != 2
            or any(not math.isfinite(v) or v <= 0 for v in self.patch_size)
            or len(self.grid_shape) != 2
            or any(isinstance(n, bool) or not isinstance(n, int) or n < 2 for n in self.grid_shape)
            or not math.isfinite(2 * self.height_bound)
            or self.height_bound <= 0
        ):
            raise ValueError("Invalid terrain collision geometry dimensions or bounds.")
        if self.platform_capacity is not None and (
            type(self.platform_capacity) is not int
            or self.platform_capacity <= 0
        ):
            raise ValueError("Terrain platform capacity must be a positive integer.")


    def validate_platforms(
        self,
        platforms: tuple[tuple[float, float, float], ...],
    ) -> None:
        if not platforms:
            return
        if self.platform_capacity is None or len(platforms) > self.platform_capacity:
            raise ValueError("Platform count exceeds collision capacity.")
        prev_x, prev_y = (length / 2 for length in self.patch_size)
        for hx, hy, top in platforms:
            if not (0 < hx < prev_x and 0 < hy < prev_y and abs(top) <= self.height_bound):
                raise ValueError("Invalid nested terrain platform.")
            prev_x, prev_y = hx, hy


@dataclass(frozen=True)
class TerrainSpawnGeometry:
    """Backend-measured reset pose and collision AABB relative to the root.

    These are physical measurements. Safe-area validation, clearance and random
    spawn choices belong to the task randomization term.
    """
    origin: tuple[float, float, float]
    root_position: tuple[float, float, float]
    collision_lower: tuple[float, float, float]
    collision_upper: tuple[float, float, float]


@dataclass(frozen=True)
class TerrainPatch:
    """Local metre coordinates, centred at zero; rows=y, columns=x.

    Grid patches split each cell on its lower-left to upper-right diagonal.
    Extra platforms replace that surface with a level outer ring and nested
    rectangular treads. Height queries follow the active collision surface.
    Sampling and spawn rules belong to the task.
    """

    x: tuple[float, ...]
    y: tuple[float, ...]
    heights: tuple[tuple[float, ...], ...]
    # Local half-width, half-length and top elevation, from outermost to innermost.
    extra_platform: tuple[tuple[float, float, float], ...] = ()


class TerrainBackend(Protocol):
    context: RuntimeContext
    num_envs: int

    def get_terrain_spawn_geometry(self) -> TerrainSpawnGeometry: ...
    def apply_terrain(self, env_ids_tensor: torch.Tensor, patches: Sequence[TerrainPatch]) -> None: ...
    def set_root_positions(self, env_ids_tensor: torch.Tensor, positions: torch.Tensor) -> None: ...
    def get_ground_bounds(self, env_ids: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor] | None: ...
    def get_ground_heights(self, xy: torch.Tensor, env_ids: torch.Tensor | None = None) -> torch.Tensor: ...
    def capture_reset_state(self, env_ids_tensor: torch.Tensor) -> object: ...
    def restore_reset_state(self, state: object) -> None: ...


@runtime_checkable
class StaticTerrainBackend(Protocol):
    """Optional interface for selecting regions on a prebuilt map."""

    def get_terrain_layout(self) -> tuple[int, tuple[int, int], float]: ...
    def get_terrain_patch(self, key: TerrainRegionKey) -> TerrainPatch: ...
    def select_terrain(self, env_ids_tensor: torch.Tensor, keys: Sequence[TerrainRegionKey]) -> None: ...

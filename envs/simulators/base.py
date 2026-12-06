import torch
import numpy as np
from pathlib import Path
from contextlib import AbstractContextManager, ExitStack
from typing import Any
from copy import deepcopy
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence

from .terrain import TerrainPatch, TerrainSpawnGeometry
from .state import SimulatorState, SimulatorStateManager
from .utils import ModelContext
from utils import RuntimeContext


class BaseSimulator(ABC):

    SUPPORTED_RENDER_MODES = frozenset(("human", "rgb_array"))
    SUPPORTS_CONCURRENT_INSTANCES = True
    FOOT_CONTACT_FORCE_THRESHOLD: float = 15.0

    def __init__(
        self,
        context: RuntimeContext
    ) -> None:

        self.context = context
        self.num_envs: int
        self.model_path: Path
        self.sim_dt: float
        self.frame_skip: int
        self.render_mode: str | None
        self.model_context: ModelContext
        self.simulator_state_manager: SimulatorStateManager
        self._simulator_state_manager_config: dict[str, Any] = {}


    def _get_simulator_state_manager_config(
        self,
        config: Mapping[str, object] | None,
        *,
        replace_config: bool,
    ) -> dict[str, Any]:

        if config is None:
            return {} if replace_config else self._simulator_state_manager_config
        if not isinstance(config, Mapping) or set(config) - {"terms"}:
            raise ValueError("simulator_state_manager_config accepts only 'terms'.")
        return deepcopy(dict(config))


    def _build_simulator_state_manager(
        self,
        simulator_state_manager_config: dict[str, Any],
    ) -> None:

        manager = SimulatorStateManager(
            num_envs=self.num_envs,
            context=self.context,
            model_context=self.model_context,
            simulator=self,
            **simulator_state_manager_config,
        )
        with ExitStack() as cleanup:
            cleanup.callback(self.close)
            cleanup.callback(manager.close)
            self._release_simulator_state_manager()
            self.simulator_state_manager = manager
            self.model_context = manager.model_context
            self._simulator_state_manager_config = simulator_state_manager_config
            cleanup.pop_all()


    def _release_simulator_state_manager(self) -> None:
        manager = getattr(self, "simulator_state_manager", None)
        if manager is not None:
            del self.simulator_state_manager
            manager.close()


    def checkpoint_state_dict(self) -> dict[str, Any]:
        return self.simulator_state_manager.checkpoint_state_dict()


    def validate_checkpoint_state_dict(
        self,
        state: Mapping[str, Any],
    ) -> None:
        self.simulator_state_manager.validate_checkpoint_state_dict(state)


    def load_checkpoint_state_dict(
        self,
        state: Mapping[str, Any],
    ) -> None:
        self.simulator_state_manager.load_checkpoint_state_dict(state)


    def playback_state_dict(
        self,
        env_index: int,
    ) -> dict[str, Any]:
        return self.simulator_state_manager.playback_state_dict(env_index)


    def state_reset_transaction(
        self, env_ids: torch.Tensor | None = None,
    ) -> AbstractContextManager[None]:
        return self.simulator_state_manager.reset_transaction(env_ids)


    def query_ground_rays(
        self,
        origins: torch.Tensor,
        directions: torch.Tensor,
        max_distance: float,
        env_ids: torch.Tensor | None,
    ) -> torch.Tensor:
        raise NotImplementedError("This backend does not provide ground ray queries.")


    def query_robot_rays(
        self,
        origins: torch.Tensor,
        directions: torch.Tensor,
        max_distance: float,
        env_ids: torch.Tensor | None,
    ) -> torch.Tensor:
        raise NotImplementedError("This backend does not provide robot ray queries.")


    @abstractmethod
    def config_update(
        self,
        num_envs: int | None = None,
        model_path: Path | str | None = None,
        sim_dt: float | None = None,
        frame_skip: int | None = None,
        render_mode: str | None = None,
        *args, **kwargs
    ) -> None:
        raise NotImplementedError


    @abstractmethod
    def _build_model_context(self) -> None:
        raise NotImplementedError


    @property
    def control_dt(self) -> float:
        return (self.sim_dt * self.frame_skip)


    @property
    def playback_env_index(self) -> int:
        return 0


    @property
    def active_render_mode(self) -> str | None:
        return self.render_mode


    def has_playback_render_mode(self) -> bool:
        return self.render_mode is not None


    def get_ground_bounds(
        self,
        env_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        """Random terrain xy lower/upper bounds [env, 2]; None without a finite patch."""
        return None


    def get_ground_heights(
        self,
        xy: torch.Tensor,
        env_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Sample world-frame ground z for [env, sample, xy] query points.

        A subset query uses rows in the same order as ``env_ids``. Backends
        override this when their ground is not the z=0 plane.
        """
        if xy.ndim != 3 or xy.shape[-1] != 2:
            raise ValueError("Ground queries must have shape [env, sample, 2].")
        expected = self.num_envs if env_ids is None else env_ids.numel()
        if xy.shape[0] != expected:
            raise ValueError("Ground query rows must match the selected environments.")
        return torch.zeros(xy.shape[:2], dtype=xy.dtype, device=xy.device)


    def _get_ground_state(
        self,
        qpos: torch.Tensor,
        geom_xpos: torch.Tensor,
        env_ids: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:

        bounds = self.get_ground_bounds(env_ids)
        if bounds is None:
            return {}

        base_xy = qpos[:, self.model_context.base_pos_qpos_ids[:2]]
        foot_xy = geom_xpos[:, self.model_context.foot_geom_ids, :2]
        xy = torch.cat((base_xy[:, None, :], foot_xy), dim=1)
        lower, upper = bounds
        finite = torch.isfinite(xy).all(dim=(1, 2))
        in_bounds = (torch.isfinite(xy) & (xy >= lower[:, None]) & (xy <= upper[:, None])).all(dim=(1, 2))
        heights = xy.new_zeros(xy.shape[:2])
        if torch.any(finite):
            env_ids_tensor = (torch.arange(self.num_envs, device=xy.device)
                              if env_ids is None else env_ids)
            heights[finite] = self.get_ground_heights(xy[finite], env_ids_tensor[finite])
        valid = finite & torch.isfinite(heights).all(dim=1)
        heights = torch.where(valid[:, None], heights, 0.)
        return {
            "base_ground_height": heights[:, 0],
            "foot_ground_heights": heights[:, 1:],
            "ground_valid": valid,
            "terrain_in_bounds": in_bounds,
        }


    def get_terrain_spawn_geometry(self) -> TerrainSpawnGeometry:
        """Report physical reset bounds; the environment chooses safe spawns."""
        raise NotImplementedError("This backend does not expose terrain reset geometry.")


    def apply_terrain(
        self,
        env_ids_tensor: torch.Tensor,
        patches: Sequence[TerrainPatch],
    ) -> None:
        """Install supplied geometry without sampling or resetting robot state."""
        raise NotImplementedError("This backend cannot apply geometric terrain yet.")


    def set_root_positions(
        self,
        env_ids_tensor: torch.Tensor,
        positions: torch.Tensor,
    ) -> None:
        """Apply world positions chosen by the environment, preserving joints."""
        raise NotImplementedError("This backend cannot apply supplied root positions yet.")


    def capture_reset_state(self, env_ids_tensor: torch.Tensor) -> object:
        """Capture backend-owned physical state for a recoverable reset failure."""
        raise NotImplementedError("This backend cannot snapshot a terrain reset yet.")


    def restore_reset_state(self, state: object) -> None:
        raise NotImplementedError("This backend cannot restore a terrain reset yet.")


    def prepare_playback(
        self,
        render_mode: str | None = None
    ) -> None:
        """Prepare simulator-specific playback resources, if needed."""


    def is_playback_open(self) -> bool:
        return True


    def terminate_playback(self) -> None:
        """Release simulator-specific playback resources, if any."""


    def _tensor(
        self,
        values: Any
    ) -> torch.Tensor:

        return torch.as_tensor(
            values,
            dtype=self.context.dtype,
            device=self.context.device,
        )


    def _index_tensor(
        self,
        values: Any
    ) -> torch.Tensor:

        return torch.as_tensor(
            values,
            dtype=torch.long,
            device=self.context.device,
        )


    @abstractmethod
    def reset(
        self,
        env_ids: torch.Tensor | None = None,
    ) -> None:
        raise NotImplementedError


    @abstractmethod
    def step(
        self,
        action: torch.Tensor,
    ) -> None:
        raise NotImplementedError


    @abstractmethod
    def render(
        self,
    ) -> np.ndarray | None:
        raise NotImplementedError


    @abstractmethod
    def close(
        self,
    ) -> None:
        raise NotImplementedError

    @abstractmethod
    def get_state(
        self,
        env_ids: torch.Tensor | None = None,
    ) -> SimulatorState:
        """Return simulator state for all or selected environments.

        Implementations may return views backed by reusable internal buffers.
        A returned tensor is guaranteed to remain valid only until the next
        state read that reuses the same buffer. Callers must clone values that
        need to outlive that boundary.
        """
        raise NotImplementedError

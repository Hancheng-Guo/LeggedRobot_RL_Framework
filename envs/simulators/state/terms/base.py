from __future__ import annotations

import torch
from abc import ABC, abstractmethod
from collections.abc import Mapping

from ..frame_buffer import SensorFrameBuffer
from ..state import SimulatorState
from utils import CheckpointStateOwner


class BaseSimulatorStateTerm(CheckpointStateOwner, ABC):

    required_capabilities: frozenset[str] = frozenset()
    output_shapes: dict[str, tuple[int, ...]]
    frame_buffer: SensorFrameBuffer | None = None


    def output_metadata(self) -> dict[str, object]:
        """Describe the layout and meaning of this term's outputs."""
        return {}


    def __init__(
        self,
        name: str,
        **kwargs,
    ) -> None:
        self.name = name


    def capture_frame(self) -> None:
        """Collect a scheduled frame after the backend reaches its physics tick."""
        raise NotImplementedError


    @abstractmethod
    def compute(
        self,
        state: SimulatorState,
        env_ids: torch.Tensor | None,
    ) -> Mapping[str, torch.Tensor | None]:
        """Return values for fields declared in output_shapes."""
        raise NotImplementedError


    def close(self) -> None:
        """Release resources associated with the current simulator scene."""
        pass

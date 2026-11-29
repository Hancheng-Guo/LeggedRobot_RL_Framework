"""Per-environment ring of timestamped sensor frames, indexed in physics ticks."""
import torch
from collections.abc import Mapping
from fractions import Fraction
from math import ceil, floor, isfinite
from types import SimpleNamespace

from utils import RuntimeContext


class SensorFrameBuffer:

    def __init__(
        self,
        num_envs: int,
        context: RuntimeContext,
        fields: Mapping[str, tuple[tuple[int, ...], torch.dtype]],
        *,
        sim_dt: float,
        sample_dt: float,
        delay: float = 0.,
        max_age: float | None = None,
    ) -> None:

        for name, value in (
            ("sim_dt", sim_dt), ("sample_dt", sample_dt),
            ("delay", delay), ("max_age", max_age)
        ):
            if name == "max_age" and value is None:
                continue
            if (
                isinstance(value, bool)
                or not isinstance(value, (float, int))
                or not isfinite(value)
                or value < 0
            ):
                raise ValueError(
                    f"Sensor timing {name} must be a finite nonnegative duration "
                    "in seconds."
                )
        if sim_dt <= 0 or sample_dt < sim_dt:
            raise ValueError("Sensor timing requires sample_dt >= sim_dt > 0.")

        self.sample_dt = sample_dt
        self.delay = delay
        self.max_age = max_age

        # Convert decimal configuration once. Deadlines stay anchored at time zero.
        tick_duration = Fraction(str(sim_dt))
        self._period_ticks = Fraction(str(sample_dt)) / tick_duration
        self._delay_ticks = ceil(Fraction(str(delay)) / tick_duration)
        self._max_age_ticks = (
            None if max_age is None
            else floor(Fraction(str(max_age)) / tick_duration)
        )
        # Adjacent captures can be only floor(period) ticks apart.
        self.slots = 1 + ceil(Fraction(self._delay_ticks, floor(self._period_ticks)))

        shape = (num_envs, self.slots)
        self.env_ids = torch.arange(num_envs, device=context.device)
        self.captured = torch.full(shape, -1, dtype=torch.long, device=context.device)
        self.available = torch.full_like(self.captured, -1)
        # Named tensors can also be addressed by declarative checkpoint field paths.
        self.fields = SimpleNamespace(**{
            key: torch.zeros((*shape, *size), dtype=dtype, device=context.device)
            for key, (size, dtype) in fields.items()
        })

        self.tick = 0


    @property
    def steps_until_capture(self) -> int:
        next_frame = self.tick // self._period_ticks + 1
        return ceil(next_frame * self._period_ticks) - self.tick


    def advance(
        self,
        steps: int,
    ) -> bool:
        """Advance a physics batch and report whether it ends at a capture tick."""
        capture_due = (steps == self.steps_until_capture)
        self.tick += steps
        return capture_due


    def store(
        self,
        ids: torch.Tensor,
        values: Mapping[str, torch.Tensor],
    ) -> None:
        slot = self.tick // self._period_ticks % self.slots
        for key, value in values.items():
            getattr(self.fields, key)[ids, slot] = value
        self.captured[ids, slot] = self.tick
        self.available[ids, slot] = self.tick + self._delay_ticks


    def latest(
        self,
        ids: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        captured = self.captured[ids]
        eligible = self.available[ids] <= self.tick
        timestamp, slot = torch.where(eligible, captured, -1).max(dim=1)
        fresh = timestamp >= 0
        if self._max_age_ticks is not None:
            fresh &= self.tick - timestamp <= self._max_age_ticks
        return slot, fresh


    def tensors(self) -> dict[str, torch.Tensor]:
        return {
            "captured": self.captured,
            "available": self.available,
            **vars(self.fields),
        }


    def clear(
        self,
        ids: torch.Tensor | None,
    ) -> None:
        rows = slice(None) if ids is None else ids
        self.captured[rows] = -1
        self.available[rows] = -1
        for value in vars(self.fields).values():
            value[rows] = 0

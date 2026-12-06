import torch
from collections.abc import Iterator, Mapping
from contextlib import ExitStack, contextmanager
from dataclasses import replace
from typing import Any

from . import SimulatorState
from .terms import BaseSimulatorStateTerm, get_simulator_state_term_class
from ..utils import ModelContext
from ...reset import ResetRollbackError
from utils import CheckpointStateManager, RuntimeContext


class SimulatorStateManager(CheckpointStateManager):

    @classmethod
    def validate_config(
        cls,
        *,
        unavailable_capabilities: Mapping[str, str],
        terms: Mapping[str, object] | None = None,
    ) -> None:
        for name, term_class, _ in cls._term_configs(terms):
            required = term_class.required_capabilities
            unavailable = required.intersection(unavailable_capabilities)
            if unavailable:
                reasons = " ".join(
                    unavailable_capabilities[key] for key in sorted(unavailable)
                )
                raise ValueError(
                    f"Simulator state term '{name}' cannot be enabled. {reasons}"
                )


    @staticmethod
    def _term_configs(
        terms: Mapping[str, object] | None,
    ) -> Iterator[tuple[str, type[BaseSimulatorStateTerm], Mapping[str, object]]]:
        if terms is not None and not isinstance(terms, Mapping):
            raise TypeError("Simulator state 'terms' must be a mapping.")
        for name, params in (terms or {}).items():
            if params is not None and not isinstance(params, Mapping):
                raise TypeError(f"Simulator state term '{name}' must be a mapping.")
            yield name, get_simulator_state_term_class(name), params or {}


    def __init__(
        self,
        num_envs: int,
        context: RuntimeContext,
        model_context: ModelContext,
        terms: Mapping[str, object] | None = None,
        **term_dependencies: Any,
    ) -> None:

        self.num_envs = num_envs
        self._closed = False
        self.terms: dict[str, BaseSimulatorStateTerm] = {}
        with ExitStack() as cleanup:
            cleanup.callback(self.close)
            self._build_terms(context, model_context, terms, **term_dependencies)
            self._timed_terms = [
                (term, term.frame_buffer) for term in self.terms.values()
                if term.frame_buffer is not None
            ]
            self.model_context = replace(
                model_context,
                state_term_output_shapes={
                    name: dict(term.output_shapes)
                    for name, term in self.terms.items()
                },
                state_term_output_metadata={
                    name: metadata
                    for name, term in self.terms.items()
                    if (metadata := term.output_metadata())
                },
            )
            cleanup.pop_all()


    def _build_terms(
        self,
        context: RuntimeContext,
        model_context: ModelContext,
        terms: Mapping[str, object] | None,
        **term_dependencies: Any,
    ) -> None:
        output_names: set[str] = set()
        for name, term_class, params in self._term_configs(terms):
            term = term_class(
                name, context=context, model_context=model_context,
                **params, **term_dependencies,
            )
            self.terms[name] = term
            duplicates = output_names & term.output_shapes.keys()
            if duplicates:
                raise ValueError(
                    f"Simulator state term '{name}' declares "
                    f"duplicate fields {sorted(duplicates)}."
                )
            output_names.update(term.output_shapes)


    @property
    def has_timed_terms(self) -> bool:
        return bool(self._timed_terms)


    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        with ExitStack() as cleanup:
            for term in self.terms.values():
                cleanup.callback(term.close)


    def _require_active(self) -> None:
        if self._closed:
            raise RuntimeError("The simulator state manager is closed.")


    def physics_batches(
        self,
        steps: int,
    ) -> Iterator[int]:
        """Advance physics up to each sensor deadline before taking its measurement."""

        self._require_active()
        while steps:
            batch = min(
                (buffer.steps_until_capture for _, buffer in self._timed_terms),
                default=steps,
            )
            batch = min(batch, steps)
            yield batch
            self._require_active()
            steps -= batch
            for term, buffer in self._timed_terms:
                if buffer.advance(batch):
                    term.capture_frame()


    def reset(
        self,
        env_ids: torch.Tensor | None,
    ) -> None:
        self._require_active()
        for _, buffer in self._timed_terms:
            buffer.clear(env_ids)


    @contextmanager
    def reset_transaction(
        self,
        env_ids: torch.Tensor | None,
    ) -> Iterator[None]:
        """Retain only the rows that may change during this reset."""

        self._require_active()
        rows = slice(None) if env_ids is None else env_ids
        snapshots = [
            (value, value[rows].clone())
            for _, buffer in self._timed_terms
            for value in buffer.tensors().values()
        ]
        try:
            yield
        except BaseException as error:
            failures = []
            for value, saved in snapshots:
                try:
                    value[rows] = saved
                except BaseException as rollback_error:
                    failures.append(rollback_error)
            if failures:
                raise ResetRollbackError(
                    "Sensor reset rollback failed", [error, *failures]
                )
            raise


    def assemble(
        self,
        env_ids: torch.Tensor | None,
        **state_fields: torch.Tensor,
    ) -> SimulatorState:
        self._require_active()
        state = SimulatorState(**state_fields)
        term_values: dict[str, torch.Tensor | None] = {}
        for term in self.terms.values():
            term_value = term.compute(state, env_ids)
            term_values.update(term_value)
        state.term_values = term_values
        return state

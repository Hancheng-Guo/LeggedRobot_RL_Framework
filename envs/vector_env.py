import torch
import numpy as np
from typing import Any
from collections.abc import Mapping
from contextlib import ExitStack
from copy import deepcopy

from .base import BaseEnv
from .reset import ResetRollbackError
from .simulators import SIM_TYPE_MAP, BaseSimulator
from .simulators.utils import ModelContext
from .tasks import TASK_TYPE_MAP, BaseTaskLogic
from .tasks.utils import TaskStepResult
from utils import Component, RuntimeContext, load_yaml, update_attributes


_PLAYBACK_LOCAL_ATTRIBUTES = frozenset({
    "_playback_environment",
    "close",
    "config_update",
    "prepare_playback",
    "terminate_playback",
})


class VectorEnv(BaseEnv):

    def __getattribute__(self, name: str) -> Any:
        """Route environment access to the temporary playback instance."""
        if name in _PLAYBACK_LOCAL_ATTRIBUTES:
            return object.__getattribute__(self, name)

        try:
            temporary = object.__getattribute__(self, "_playback_environment")
        except AttributeError:
            temporary = None
        if temporary is not None:
            return getattr(temporary, name)
        return object.__getattribute__(self, name)


    def __setattr__(self, name: str, value: Any) -> None:
        playback = object.__getattribute__(self, "__dict__").get(
            "_playback_environment"
        )
        if playback is not None and name != "_playback_environment":
            raise RuntimeError(
                "Cannot modify the original environment during playback."
            )
        object.__setattr__(self, name, value)


    def __delattr__(self, name: str) -> None:
        playback = object.__getattribute__(self, "__dict__").get(
            "_playback_environment"
        )
        if playback is not None:
            raise RuntimeError(
                "Cannot delete attributes of the original environment "
                "during playback."
            )
        object.__delattr__(self, name)


    def __init__(
        self,
        context: RuntimeContext,
    ) -> None:

        self.context = context
        self.simulator: BaseSimulator
        self.task: BaseTaskLogic
        self._playback_environment: BaseEnv | None = None
        self._component: Component | None = None
        self._task_config: dict[str, Any] = {}
        self._simulator_requirement_keys: set[str] = set()

        self.num_envs: int
        self.max_episode_steps: int
        self.current_episode_steps: torch.Tensor


    def config_update(
        self,
        component: Component,
        num_envs: int | None = None,
        max_episode_steps: int | None = None,
    ) -> None:

        if self._playback_environment is not None:
            raise RuntimeError(
                "Cannot reconfigure the environment during playback."
            )

        with ExitStack() as cleanup:
            cleanup.callback(self.close)
            update_attributes(
                self,
                num_envs=num_envs,
                max_episode_steps=max_episode_steps,
            )
            self._prepare_task(component=component)
            self._build_simulator(component=component)
            self.current_episode_steps = torch.zeros(
                self.num_envs,
                dtype=torch.long,
                device=self.context.device,
            )
            self._build_task(
                component=component,
                model_context=self.simulator.model_context,
            )
            cleanup.pop_all()

        previous = self._component
        self._component = component if previous is None else Component(
            runner=component.runner or previous.runner,
            algorithm=component.algorithm or previous.algorithm,
            policy=component.policy or previous.policy,
            environment=component.environment or previous.environment,
            simulator=component.simulator or previous.simulator,
            task=component.task or previous.task,
        )


    @property
    def supports_concurrent_instances(self) -> bool:
        return self.simulator.SUPPORTS_CONCURRENT_INSTANCES


    @property
    def render_mode(self) -> str | None:
        return self.simulator.active_render_mode


    def has_playback_render_mode(self) -> bool:
        return self.simulator.has_playback_render_mode()


    def prepare_playback(
        self,
        render_mode: str | None = None
    ) -> None:

        if self._playback_environment is not None:
            raise RuntimeError("Playback is already prepared.")
        if self.supports_concurrent_instances:
            self._playback_environment = self._create_playback_environment()
        try:
            self.simulator.prepare_playback(render_mode)
        except BaseException:
            if self._playback_environment is not None:
                self.terminate_playback()
            raise


    def _create_playback_environment(self) -> BaseEnv:

        if self._component is None:
            raise RuntimeError("Playback configuration is unavailable.")

        temporary = type(self)(context=self.context)
        try:
            temporary.config_update(
                component=self._component,
                num_envs=1,
                max_episode_steps=self.max_episode_steps,
            )
            state = {
                "task": self.task.playback_state_dict(self.playback_env_index),
            }
            simulator_state = self.simulator.playback_state_dict(self.playback_env_index)
            if simulator_state:
                state["simulator"] = simulator_state
            temporary.load_checkpoint_state_dict(state)
            temporary.set_training_mode(False)
        except BaseException:
            temporary.close()
            raise
        return temporary


    def terminate_playback(self) -> None:
        temporary = self._playback_environment
        self._playback_environment = None
        with ExitStack() as cleanup:
            if temporary is not None:
                cleanup.callback(temporary.close)
            environment = self if temporary is None else temporary
            simulator = getattr(environment, "simulator", None)
            if simulator is not None:
                simulator.terminate_playback()


    def set_playback_command_source(
        self,
        source: Any | None,
        fixed_commands: Mapping[str, tuple[float, ...]] | None = None,
    ) -> None:
        
        manager = self.task.command_manager
        if source is None:
            manager.deactivate_playback_commands()
        else:
            manager.activate_playback_commands(
                source=source,
                env_index=self.playback_env_index,
                fixed_commands=fixed_commands,
            )


    def is_playback_open(self) -> bool:
        return self.simulator.is_playback_open()


    @property
    def playback_env_index(self) -> int:
        return self.simulator.playback_env_index


    def _build_simulator(
        self,
        component: Component
    ) -> None:

        requirements = self.task.get_simulator_requirements()
        previous = getattr(self, "simulator", None)
        simulator = previous
        previous_requirement_keys = self._simulator_requirement_keys
        sim_type = None
        sim_config = {}

        if component.simulator is not None:
            sim_type_name = component.simulator.type
            if sim_type_name not in SIM_TYPE_MAP:
                raise ValueError(f"Invalid simulator type: {sim_type_name!r}.")
            sim_type = SIM_TYPE_MAP[sim_type_name]
            sim_config = load_yaml(component.simulator.config)

        with ExitStack() as cleanup:
            if sim_type is not None and not isinstance(simulator, sim_type):
                if previous is not None:
                    del self.simulator
                    previous.close()
                simulator = sim_type(context=self.context)
                cleanup.callback(simulator.close)
                previous_requirement_keys = set()
            elif simulator is None:
                raise RuntimeError("simulator instance is required.")

            released = {
                key: None for key in previous_requirement_keys
                if key not in requirements
            }
            simulator.config_update(
                component=component,
                num_envs=self.num_envs,
                **sim_config,
                **released,
                **requirements,
            )
            if simulator is not previous:
                self.simulator = simulator
            self._simulator_requirement_keys = set(requirements)
            cleanup.pop_all()


    def _prepare_task(
        self,
        component: Component,
    ) -> None:
        """Resolve task/config once and prepare requirements without model metadata."""

        if component.task is not None:
            task_name = component.task.type
            if task_name not in TASK_TYPE_MAP:
                raise ValueError(f"Invalid task type: {task_name!r}.")
            task_type = TASK_TYPE_MAP[task_name]
            if not hasattr(self, "task") or not isinstance(self.task, task_type):
                self.task = task_type(context=self.context)
            self._task_config = load_yaml(component.task.config)
        elif not hasattr(self, "task") or self.task is None:
            raise RuntimeError("task instance is required.")
        self.task.prepare(config=deepcopy(self._task_config))


    def _build_task(
        self,
        component: Component,
        model_context: ModelContext,
    ) -> None:
        """Configure the prepared task and bind its simulator-dependent resources."""

        self.task.config_update(
            component=component,
            num_envs=self.num_envs,
            model_context=model_context,
            **deepcopy(self._task_config),
        )
        self.task.bind(simulator=self.simulator)


    def checkpoint_state_dict(self) -> dict[str, Any]:
        """Save task and simulator checkpoint data between episodes."""

        state = {
            "task": self.task.checkpoint_state_dict()
        }
        simulator = getattr(self, "simulator", None)
        if simulator is not None:
            simulator_state = simulator.checkpoint_state_dict()
            if simulator_state:
                state["simulator"] = simulator_state
        return state


    def set_training_mode(self, training: bool) -> None:
        self.task.set_training_mode(training)


    def load_checkpoint_state_dict(
        self,
        state: Mapping[str, Any],
    ) -> None:

        if not isinstance(state, Mapping):
            raise TypeError("Environment checkpoint must be a mapping.")
        if "task" not in state or set(state) - {"task", "simulator"}:
            raise ValueError(
                "Vector environment checkpoint must contain task state."
            )

        simulator_state = state.get("simulator", {})
        simulator = getattr(self, "simulator", None)
        if simulator is not None:
            simulator.validate_checkpoint_state_dict(simulator_state)
        elif "simulator" in state:
            raise ValueError(
                "A simulator must be configured to restore simulator checkpoint state."
            )

        self.task.load_checkpoint_state_dict(state["task"])
        if simulator is not None and simulator_state:
            simulator.load_checkpoint_state_dict(simulator_state)


    def _reset_envs(
        self,
        env_ids: torch.Tensor | None,
    ) -> torch.Tensor:

        simulator = self._require_simulator()
        try:
            with simulator.state_reset_transaction(env_ids):
                return self._reset_task_and_simulator(simulator, env_ids)
        except ResetRollbackError as error:
            # Some state may have been committed or restored only in part.
            try:
                self.close()
            except BaseException as close_error:
                raise BaseExceptionGroup(
                    "Reset and scene cleanup failed", [error, close_error],
                ) from error
            raise


    def _reset_task_and_simulator(
        self,
        simulator: BaseSimulator,
        env_ids: torch.Tensor | None,
    ) -> torch.Tensor:

        rows = slice(None) if env_ids is None else env_ids
        previous_steps = self.current_episode_steps[rows].clone()
        committing = False
        try:
            self.task.before_simulator_reset(env_ids)
            simulator.reset(env_ids)
            self.task.after_simulator_reset(env_ids)
            self.task.reset(env_ids)
            self.current_episode_steps[rows] = 0
            task_context = self.task.build_task_context(
                state=simulator.get_state(env_ids),
                episode_step=self.current_episode_steps[rows],
                step_dt=simulator.control_dt,
                env_ids=env_ids,
            )
            obs, _ = self.task.compute_observation(task_context, env_ids=env_ids)
            committing = True
            self.task.commit_simulator_reset(env_ids)
        except BaseException as error:
            self.current_episode_steps[rows] = previous_steps
            try:
                self.task.abort_simulator_reset(env_ids)
            except BaseException as rollback_error:
                raise ResetRollbackError(
                    "Simulator reset and rollback failed",
                    [error, rollback_error]
                )
            if committing:
                raise ResetRollbackError(
                    "Simulator reset commit did not finish",
                    [error]
                )
            raise
        return obs


    def reset(self) -> torch.Tensor:
        return self._reset_envs(None)


    def _reset_done_envs(
        self,
        obs: torch.Tensor,
        terminated: torch.Tensor,
        truncated: torch.Tensor,
    ) -> torch.Tensor:

        done = terminated | truncated
        if not torch.any(done):
            return obs

        # nonzero returns ascending IDs for this 1-D mask; all reset hooks share this order.
        env_ids_tensor = torch.nonzero(done, as_tuple=False).squeeze(-1)
        reset_obs = self._reset_envs(env_ids_tensor)
        next_obs = obs.clone()
        next_obs[env_ids_tensor] = reset_obs

        return next_obs


    def step(
        self,
        action: torch.Tensor,
    ) -> tuple[
        torch.Tensor, torch.Tensor, torch.Tensor,
        torch.Tensor, torch.Tensor, dict[str, Any],
    ]:

        simulator = self._require_simulator()
        pre_step_info = self.task.pre_step()
        control, action_info = self.task.process_action(action)

        # Stepping and collecting its state form one transition. Discard the
        # scene if physics or a scanner fails before the state is available.
        try:
            simulator.step(control)
            state = simulator.get_state()
        except BaseException:
            self.close()
            raise

        self.current_episode_steps += 1
        state_info = {
            f"state/{name}": value
            for name, value in state.as_dict().items()
        }
        task_context = self.task.build_task_context(
            state=state,
            episode_step=self.current_episode_steps,
            step_dt=simulator.control_dt,
        ) # old_command, action, last_action

        self.task.update_task_state(task_context)
        reward, reward_info = self.task.compute_reward(task_context)
        scaled_reward = reward * simulator.control_dt
        terminated, terminated_info = self.task.check_terminated(task_context)
        truncated = (self.current_episode_steps >= self.max_episode_steps)

        step_result = TaskStepResult(
            reward=scaled_reward,
            terminated=terminated,
            truncated=truncated,
        )
        post_step_info = self.task.post_step(task_context, step_result)

        next_task_context = self.task.build_task_context(
            state=state,
            episode_step=self.current_episode_steps,
            step_dt=self.simulator.control_dt,
        ) # new_command, action, last_action

        transition_next_obs, obs_info = self.task.compute_observation(next_task_context)

        next_obs = self._reset_done_envs(
            transition_next_obs,
            terminated,
            truncated,
        )

        task_info = self.task.collect_metrics()

        info = (
            pre_step_info
            | action_info
            | post_step_info
            | obs_info
            | reward_info
            | terminated_info
            | state_info
            | task_info
        )

        return (
            next_obs,
            transition_next_obs,
            scaled_reward,
            terminated,
            truncated,
            info,
        )


    def close(self) -> None:
        owned = object.__getattribute__(self, "__dict__")
        simulator = owned.pop("simulator", None)
        owned.pop("task", None)
        with ExitStack() as cleanup:
            if simulator is not None:
                cleanup.callback(simulator.close)
            if self._playback_environment is not None:
                self.terminate_playback()


    def render(self) -> np.ndarray | None:
        return self._require_simulator().render()


    def _require_simulator(self) -> BaseSimulator:
        simulator = getattr(self, "simulator", None)
        if simulator is None:
            raise RuntimeError(
                "Configure the environment before using its simulator."
            )
        return simulator


    @property
    def render_fps(self) -> float:
        return 1.0 / self.simulator.control_dt


    @property
    def action_dim(self) -> int:
        return self.task.action_manager.input_dim


    @property
    def observation_dim(self) -> int:
        return self.task.observation_dim


    @property
    def observation_slices(self) -> dict[str, slice]:
        return self.task.observation_slices
    

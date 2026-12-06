from __future__ import annotations

import warnings
import time
import random
import torch
import numpy as np
from contextlib import ExitStack
from copy import deepcopy
from datetime import datetime
from pathlib import Path
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING, Any

from .base import BaseRunner
from .types import RestoreMode, TrainResult, TrainStopReason
from .callbacks import CALLBACK_TYPE_MAP, BaseCallback, StageCallback
from .utils import TrackingSpec, parse_tracking_specs, load_human_ros2_config
from envs import ENV_TYPE_MAP, BaseEnv
from rl.algorithms import ALG_TYPE_MAP, OnPolicyAlgorithm
from utils import (
    Component,
    RuntimeContext,
    atomic_save,
    get_logger,
    load_yaml,
    update_attributes,
)


if TYPE_CHECKING:
    from runners.utils.frames import VideoFormat, VideoFormats


LOGGER = get_logger("on_policy")


class OnPolicyRunner(BaseRunner):

    def __init__(
        self,
        context: RuntimeContext,
    ) -> None:

        self.context = context
        self.environment: BaseEnv
        self.algorithm: OnPolicyAlgorithm
        self.stage_index: int | None = None
        self._component: Component | None = None
        self._callback_configs: Sequence[str | Mapping[str, Any]] | None = None
        self._pending_checkpoint_payload: Mapping[str, Any] | None = None
        self._pending_callback_states: Sequence[Mapping[str, Any]] | None = None
        self._environment_checkpoint_restored = False
        self._checkpoint_callback_snapshot: list[dict[str, Any]] | None = None
        self._checkpoint_environment_snapshot: dict[str, Any] | None = None
        self._pending_rng_state: dict[str, Any] | None = None
        self._checkpoint_rng_snapshot: dict[str, Any] | None = None
        self.tracking_specs: tuple[TrackingSpec, ...] = ()
        
        self.current_iteration = -1

        self.max_iterations: int
        self.rollout_length: int
        self.rollout_length_history_size = 50
        self._recent_rollout_lengths: deque[int] = deque(
            [0] * self.rollout_length_history_size,
            maxlen=self.rollout_length_history_size,
        )
        self._environment_rollout_lengths: torch.Tensor
        self.callbacks: list[BaseCallback] = []
        self.stop_callback: list[BaseCallback] = []


    def config_update(
        self,
        component: Component, 
        max_iterations: int | None = None,
        rollout_length: int | None = None,
        rollout_length_history_size: int | None = None,
        callbacks: Sequence[str | Mapping[str, Any]] | None = None,
        playback: Sequence[Mapping[str, Any]] | None = None,
        stage_index: int | None = None,
        transition: Sequence[Mapping[str, Any]] | None = None,
    ) -> None:

        with ExitStack() as cleanup:
            cleanup.callback(self.close)
            previous_stage_index = self.stage_index
            self.stage_index = stage_index
            if previous_stage_index != stage_index:
                self._pending_callback_states = None
                self._environment_checkpoint_restored = False
                self._checkpoint_callback_snapshot = None
                self._checkpoint_environment_snapshot = None
                self._pending_rng_state = None
                self._checkpoint_rng_snapshot = None
            if (
                previous_stage_index != stage_index
                and self._pending_checkpoint_payload is None
            ):
                self.current_iteration = -1
            self._merge_component(component=component)
            update_attributes(
                self,
                max_iterations=max_iterations,
                rollout_length=rollout_length,
            )
            self._update_rollout_length_history_size(
                rollout_length_history_size
            )
            if playback is not None:
                self.tracking_specs = parse_tracking_specs(playback)
            self._build_callbacks(callbacks=callbacks)
            self._set_stage_transition(transition=transition)
            self._build_environment(component=component)
            self._build_algorithm(component=component)
            cleanup.pop_all()


    def _merge_component(
        self,
        component: Component
    ) -> None:
        
        previous = self._component
        if previous is None:
            self._component = component
            return

        self._component = Component(
            runner=component.runner or previous.runner,
            algorithm=component.algorithm or previous.algorithm,
            policy=component.policy or previous.policy,
            environment=component.environment or previous.environment,
            simulator=component.simulator or previous.simulator,
            task=component.task or previous.task,
        )


    def _set_stage_transition(
        self,
        transition: Sequence[Mapping[str, Any]] | None,
    ) -> None:
        self.callbacks = [
            callback
            for callback in self.callbacks
            if not isinstance(callback, StageCallback)
        ]

        if transition is not None:
            stage_callback = StageCallback(condition=transition)
            stage_callback.set_runner(self)
            self.callbacks.append(stage_callback)


    def _build_callbacks(
        self,
        callbacks: Sequence[str | Mapping[str, Any]] | None,
    ) -> None:

        if callbacks is None:
            callbacks = self._callback_configs
        else:
            self._callback_configs = callbacks

        self._close_callbacks()

        if callbacks is not None:

            for callback_entry in callbacks:

                if isinstance(callback_entry, str):
                    callback_name = callback_entry
                    callback_config: dict[str, Any] = {}

                elif isinstance(callback_entry, Mapping):

                    if len(callback_entry) != 1:
                        raise ValueError(
                            "Each callback config must contain exactly one "
                            "callback name."
                        )
                    
                    callback_name, raw_config = next(
                        iter(callback_entry.items())
                    )
                    if not isinstance(callback_name, str) or not callback_name:
                        raise ValueError(
                            "Callback name must be a non-empty string."
                        )
                    
                    if raw_config is None:
                        callback_config = {}
                    elif isinstance(raw_config, Mapping):
                        callback_config = dict(raw_config)
                    else:
                        raise TypeError(
                            f"Callback parameters for {callback_name!r} "
                            "must be a mapping."
                        )
                    
                else:
                    raise TypeError(
                        "Each callback must be a name or configuration mapping."
                    )

                if callback_name not in CALLBACK_TYPE_MAP:
                    warnings.warn(
                        f"Unknown callback type: '{callback_name}'. "
                    )
                else:
                    self.callbacks.append(
                        CALLBACK_TYPE_MAP[callback_name](
                            runner=self,
                            max_iterations=self.max_iterations,
                            rollout_length=self.rollout_length,
                            context=self.context,
                            stage_index=self.stage_index,
                            **callback_config,
                        )
                    )


    def _close_callbacks(self) -> None:
        callbacks = self.callbacks
        self.callbacks = []
        with ExitStack() as cleanup:
            for callback in reversed(callbacks):
                cleanup.callback(callback._on_close)


    def _build_environment(
        self,
        component: Component
    ) -> None:
        
        if component.environment is None:
            if (
                hasattr(self, "environment") is False
            ):
                raise RuntimeError(
                    f"environment instance is required."
                )
            self.environment.config_update(component=component)

        else:
            env_type_name = component.environment.type
            if env_type_name not in ENV_TYPE_MAP:
                raise ValueError(
                    f"Invalid environment type: {env_type_name!r}. "
                )
            
            env_type = ENV_TYPE_MAP[env_type_name]
            env_config = load_yaml(component.environment.config)
            if not isinstance(getattr(self, "environment", None), env_type):
                self._close_environment()
                self.environment = env_type(context=self.context)
            self.environment.config_update(
                component=component,
                **env_config
            )


    def _build_algorithm(
        self,
        component: Component
    ) -> None:
        
        if not hasattr(self, "environment"):
            raise RuntimeError("environment is not instantiated.")
        
        if component.algorithm is None:
            if (
                hasattr(self, "algorithm") is False
            ):
                raise RuntimeError(
                    f"algorithm instance is required."
                )
            self.algorithm.config_update(
                component=component,
                obs_dim=self.environment.observation_dim,
                action_dim=self.environment.action_dim,
                observation_slices=self.environment.observation_slices,
            )

        else:
            alg_type_name = component.algorithm.type
            if alg_type_name not in ALG_TYPE_MAP:
                raise ValueError(
                    f"Invalid algorithm type: {alg_type_name!r}. "
                )
            
            alg_type = ALG_TYPE_MAP[alg_type_name]
            if not issubclass(alg_type, OnPolicyAlgorithm):
                raise TypeError(
                    f"Algorithm {alg_type_name!r} is not "
                    "an on-policy algorithm."
                )
            alg_config = load_yaml(component.algorithm.config)
            if (
                not hasattr(self, "algorithm")
                or not isinstance(self.algorithm, alg_type)
            ):
                self.algorithm = alg_type(
                    context=self.context,
                )
            self._prepare_algorithm_from_pending_checkpoint()
            self.algorithm.config_update(
                component=component,
                obs_dim=self.environment.observation_dim,
                action_dim=self.environment.action_dim,
                observation_slices=self.environment.observation_slices,
                **alg_config
            )


    def _run_callbacks(self, hook: str, *args, **kwargs) -> bool:

        should_continue = True

        for callback in self.callbacks:
            method = getattr(callback, hook, None)

            if method is None:
                continue

            if method(*args, **kwargs) is False:
                self.stop_callback.append(callback)
                should_continue = False

        return should_continue
        

    def train(self) -> TrainResult:

        if not hasattr(self, "environment"):
            raise RuntimeError("environment is not instantiated.")

        if not hasattr(self, "algorithm"):
            raise RuntimeError("algorithm is not instantiated.")

        if self.max_iterations is None:
            raise RuntimeError("'max_iterations' is missing.")

        if self.rollout_length is None:
            raise RuntimeError("'rollout_length' is missing.")

        self.algorithm.set_train_mode()
        self.environment.set_training_mode(True)
        if self._checkpoint_environment_snapshot is not None:
            self.environment.load_checkpoint_state_dict(self._checkpoint_environment_snapshot)
            self._checkpoint_environment_snapshot = None
        self._checkpoint_callback_snapshot = None
        rng_state = self._pending_rng_state
        if rng_state is None:
            rng_state = self._checkpoint_rng_snapshot
        if rng_state is not None:
            self._restore_rng_state(rng_state)
        self._pending_rng_state = None
        self._checkpoint_rng_snapshot = None
        obs = self.environment.reset()
        self.stop_callback.clear()
        self._recent_rollout_lengths = deque(
            [0] * self.rollout_length_history_size,
            maxlen=self.rollout_length_history_size,
        )
        self._environment_rollout_lengths = torch.zeros(
            self.environment.num_envs,
            dtype=torch.long,
            device=self.context.device,
        )
        
        if not self._run_callbacks("_on_train_start"):
            self._run_callbacks("_on_train_end")
            return self._train_result()
        self._load_pending_callback_states()
        if any(
            isinstance(callback, StageCallback) and callback.stop_training
            for callback in self.callbacks
        ):
            self._run_callbacks("_on_train_end")
            return self._train_result()

        for iteration in range(
            self.current_iteration + 1,
            self.max_iterations,
        ):

            self.current_iteration = iteration
            if not self._run_callbacks("_on_iteration_start"):
                break

            callback_step_break = False
            collected_steps = 0
            for _ in range(self.rollout_length):

                if not self._run_callbacks("_on_step_start"):
                    callback_step_break = True
                    break
                
                with torch.no_grad():
                    policy_output = self.algorithm.act(
                        obs=obs,
                        deterministic=False,
                    )

                (
                    next_obs,
                    transition_next_obs,
                    reward,
                    terminated,
                    truncated,
                    info,
                ) = self.environment.step(policy_output.action)

                self.algorithm.process_transition(
                    obs=obs,
                    policy_output=policy_output,
                    reward=reward,
                    terminated=terminated,
                    truncated=truncated,
                    next_obs=transition_next_obs,
                    info=info,
                )

                obs = next_obs
                collected_steps += 1
                self._record_environment_rollout_lengths(
                    terminated=terminated,
                    truncated=truncated,
                )

                if not self._run_callbacks("_on_step_end", info=info):
                    callback_step_break = True
                    break

            if collected_steps == 0:
                break

            # Bootstrap the final observation and compute
            # returns / advantages inside the algorithm.
            with torch.no_grad():
                self.algorithm.compute_returns(last_obs=obs)

            update_info = self.algorithm.update()
            runner_info = self._get_info()
            info = update_info | runner_info

            should_continue = self._run_callbacks(
                "_on_iteration_end",
                info=info,
            )
            self._run_callbacks("_on_iteration_finalize", info=info)
            if not should_continue:
                break

            if callback_step_break:
                break

        self._run_callbacks("_on_train_end")
        return self._train_result()


    def _train_result(self) -> TrainResult:

        sources = tuple(type(callback).__name__ for callback in self.stop_callback)
        if any(
            isinstance(callback, StageCallback) and callback.stop_training
            for callback in self.callbacks
        ):
            reason = TrainStopReason.STAGE_COMPLETED
        elif sources:
            reason = TrainStopReason.CALLBACK_STOPPED
        else:
            reason = TrainStopReason.MAX_ITERATIONS_REACHED

        return TrainResult(
            reason=reason,
            current_iteration=self.current_iteration,
            stop_sources=sources
        )


    def _get_info(self) -> dict:

        info = {
            "runner/current_iter": self.current_iteration,
            "rollout/mean_len": (
                sum(self._recent_rollout_lengths)
                / len(self._recent_rollout_lengths)
            ),
        }
        return info


    def _record_environment_rollout_lengths(
        self,
        terminated: torch.Tensor,
        truncated: torch.Tensor,
    ) -> None:

        self._environment_rollout_lengths += 1
        done = terminated | truncated
        completed_lengths = self._environment_rollout_lengths[done]
        self._recent_rollout_lengths.extend(
            int(length)
            for length in completed_lengths.tolist()
        )
        self._environment_rollout_lengths[done] = 0


    def _update_rollout_length_history_size(
        self,
        rollout_length_history_size: int | None,
    ) -> None:
        
        if rollout_length_history_size is None:
            return
        if rollout_length_history_size <= 0:
            raise ValueError(
                "'rollout_length_history_size' must be greater than 0."
            )
        
        self.rollout_length_history_size = rollout_length_history_size
        recorded_lengths = [
            length
            for length in self._recent_rollout_lengths
        ][-rollout_length_history_size:]
        self._recent_rollout_lengths = deque(
            [0] * (rollout_length_history_size - len(recorded_lengths))
            + recorded_lengths,
            maxlen=rollout_length_history_size,
        )


    def test(
        self,
        num_episodes: int,
    ) -> None:

        if not hasattr(self, "environment"):
            raise RuntimeError("environment is not instantiated.")
        self._snapshot_before_evaluation()
        self._set_stage_transition(transition=None)
        self._pending_callback_states = None

        if (
            not isinstance(num_episodes, int)
            or isinstance(num_episodes, bool)
            or num_episodes <= 0
        ):
            raise ValueError("'num_episodes' must be a positive integer.")

        if not hasattr(self, "algorithm"):
            raise RuntimeError("algorithm is not instantiated.")

        self.algorithm.set_eval_mode()
        self.environment.set_training_mode(False)
        obs = self.environment.reset()

        if not self._run_callbacks(
            "_on_test_start",
            num_episodes=num_episodes,
        ):
            self._run_callbacks("_on_test_end")
            return

        episode_rewards = torch.zeros(
            self.environment.num_envs,
            device=self.context.device,
        )

        episode_lengths = torch.zeros(
            self.environment.num_envs,
            device=self.context.device,
        )

        completed_rewards: list[float] = []
        completed_lengths: list[int] = []

        while len(completed_rewards) < num_episodes:

            if not self._run_callbacks("_on_step_start"):
                break

            with torch.no_grad():
                policy_output = self.algorithm.act(
                    obs,
                    deterministic=True,
                )

            (
                next_obs,
                _,
                reward,
                terminated,
                truncated,
                info,
            ) = self.environment.step(policy_output.action)

            episode_rewards += reward
            episode_lengths += 1

            done = terminated | truncated

            done_ids = done.nonzero(as_tuple=False).flatten()
            if done_ids.numel() > 0:
                self.algorithm.reset_policy_state(done_ids)

            for env_id in done_ids:

                completed_rewards.append(
                    episode_rewards[env_id].item()
                )

                completed_lengths.append(
                    int(episode_lengths[env_id].item())
                )

                episode_rewards[env_id] = 0.0
                episode_lengths[env_id] = 0

                if len(completed_rewards) >= num_episodes:
                    break

            obs = next_obs

            if not self._run_callbacks(
                "_on_step_end",
                info=info,
                completed_episodes=len(completed_rewards),
                total_episodes=num_episodes,
            ):
                break

        test_info = {
            "mean_reward": sum(completed_rewards) / len(completed_rewards),
            "mean_episode_length": (
                sum(completed_lengths) / len(completed_lengths)
            ),
            "episode_rewards": completed_rewards,
            "episode_lengths": completed_lengths,
            "num_episodes": len(completed_rewards),
        }

        self._run_callbacks("_on_test_end", info=test_info)


    def play(
        self,
        num_steps: int | None,
        formats: VideoFormat | VideoFormats,
        num_plays: int,
        mode: str,
        playback_config: str | Path | None = None,
    ) -> None:

        if not hasattr(self, "environment"):
            raise RuntimeError("environment is not instantiated.")
        self._snapshot_before_evaluation()
        self._set_stage_transition(transition=None)
        self._pending_callback_states = None
        if mode not in {"configured", "human_ros2"}:
            raise ValueError(f"Unsupported playback mode: {mode!r}.")
        if mode == "human_ros2" and playback_config is None:
            raise ValueError("Human ROS 2 playback requires 'playback_config'.")
        if mode != "human_ros2" and playback_config is not None:
            raise ValueError("'playback_config' is only used in human_ros2 mode.")
        if mode == "configured" and not self.environment.has_playback_render_mode():
            LOGGER.info("Skipping playback because render mode is disabled.")
            return


        if not hasattr(self, "algorithm"):
            raise RuntimeError("algorithm is not instantiated.")

        if num_steps is None and mode != "human_ros2":
            raise ValueError("'num_steps' must be a positive integer.")
        if num_steps is not None and (
            not isinstance(num_steps, int)
            or isinstance(num_steps, bool)
            or num_steps <= 0
        ):
            raise ValueError("'num_steps' must be a positive integer.")
        if (
            not isinstance(num_plays, int)
            or isinstance(num_plays, bool)
            or num_plays <= 0
        ):
            raise ValueError("'num_plays' must be a positive integer.")
        if mode == "human_ros2" and num_plays != 1:
            raise ValueError("Human ROS 2 playback requires num_plays=1.")

        if mode == "human_ros2":
            self.environment.prepare_playback("human")
        else:
            self.environment.prepare_playback()
        session = None
        frame_saver = None

        with ExitStack() as cleanup:
            cleanup.callback(self.environment.terminate_playback)

            if mode == "human_ros2":

                if self.environment.render_mode != "human":
                    raise RuntimeError("Human ROS 2 playback requires human rendering.")
                assert playback_config is not None
                from .utils.ros2_keyboard import Ros2KeyboardSession

                config = load_human_ros2_config(playback_config)
                LOGGER.info("Human ROS 2 playback config: %s", config.path)
                session = Ros2KeyboardSession(config)
                cleanup.callback(session.close)
                self.environment.set_playback_command_source(
                    session, fixed_commands=config.fixed_commands,
                )
                cleanup.callback(self.environment.set_playback_command_source, None)
            
            elif self.environment.render_mode == "rgb_array":
                try:
                    from runners.utils.frames import save_frames_to_video
                except ModuleNotFoundError as error:
                    raise ModuleNotFoundError(
                        "Playback requires the demo dependencies. Install them with "
                        "'python -m pip install -r requirements/demo.txt'."
                    ) from error
                frame_saver = save_frames_to_video

            cleanup.callback(self.algorithm.reset_policy_state)
            for play_index in range(num_plays):
                completed = self._play_steps(
                    num_steps=num_steps,
                    formats=formats,
                    frame_saver=frame_saver,
                    session=session,
                )
                if not completed:
                    break
                if play_index + 1 < num_plays:
                    self.algorithm.reset_policy_state()


    def _play_steps(
        self,
        num_steps: int | None,
        formats: VideoFormat | VideoFormats,
        frame_saver: Callable[..., list[Path]] | None,
        session: Any | None = None,
    ) -> bool:
        
        if not hasattr(self, "environment"):
            raise RuntimeError("environment is not instantiated.")

        if not hasattr(self, "algorithm"):
            raise RuntimeError("algorithm is not instantiated.")

        self.algorithm.set_eval_mode()
        self.environment.set_training_mode(False)
        if session is not None:
            session.poll()
        obs = self.environment.reset()
        render_mode = self.environment.render_mode
        if render_mode == "rgb_array":
            self._warm_up_playback_renderer()
        elif render_mode == "human":
            self.environment.render()

        if not self._run_callbacks(
            "_on_play_start",
            num_steps=num_steps,
        ):
            self._run_callbacks("_on_play_end")
            return False

        frames: list[np.ndarray] = []
        tracking_specs = self.tracking_specs
        commands: list[tuple[float, ...]] = []
        measured: list[tuple[float, ...]] = []
        step = 0
        stopped_by_callback = False
        next_tick = time.perf_counter()
        while num_steps is None or step < num_steps:

            if session is not None and (
                not session.is_open() or not self.environment.is_playback_open()
            ):
                break

            if not self._run_callbacks("_on_step_start"):
                stopped_by_callback = True
                break

            if session is not None:
                session.poll()

            with torch.no_grad():
                policy_output = self.algorithm.act(
                    obs,
                    deterministic=True,
                )

            playback_index = self.environment.playback_env_index
            (
                next_obs,
                _,
                _,
                terminated,
                truncated,
                info,
            ) = self.environment.step(policy_output.action)

            done_ids = (terminated | truncated).nonzero(
                as_tuple=False,
            ).flatten()
            playback_done = bool(
                (terminated | truncated)[
                    self.environment.playback_env_index
                ].item()
            )
            if done_ids.numel() > 0:
                self.algorithm.reset_policy_state(done_ids)

            frame = self.environment.render()
            if frame is not None:
                frames.append(np.array(frame, copy=True))
                if (
                    tracking_specs
                    and all(
                        spec.command_key in info and spec.state_key in info
                        for spec in tracking_specs
                    )
                ):
                    commands.append(tuple(
                        float(info[spec.command_key][playback_index].item())
                        for spec in tracking_specs
                    ))
                    measured.append(tuple(
                        float(info[spec.state_key][playback_index, spec.component].item())
                        for spec in tracking_specs
                    ))

            obs = next_obs

            if not self._run_callbacks("_on_step_end", info=info):
                stopped_by_callback = True
                break
            step += 1
            if session is not None:
                next_tick += 1.0 / self.environment.render_fps
                time.sleep(max(0.0, next_tick - time.perf_counter()))
            if playback_done and session is None:
                break

        output_paths: list[Path] = []
        if frames and frame_saver is not None:
            video_dir = Path(self.context.save_dir) / "videos"
            output_paths = frame_saver(
                frames=frames,
                commands=commands if tracking_specs else None,
                measured=measured if tracking_specs else None,
                tracking_specs=tracking_specs or None,
                directory=video_dir,
                fps=self.environment.render_fps,
                file_name=self._next_playback_file_name(video_dir),
                formats=formats,
            )
        self._run_callbacks(
            "_on_play_end",
            info={
                "frame_count": len(frames),
                "output_paths": output_paths,
            },
        )
        return not stopped_by_callback


    def _next_playback_file_name(self, directory: Path) -> str:
        stage = self.stage_index if self.stage_index is not None else 0
        iteration = self.current_iteration + 1
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        prefix = f"stage_{stage:03d}_iter_{iteration:04d}_{timestamp}"
        number = 1
        while any(directory.glob(f"{prefix}_{number}.*")):
            number += 1
        return f"{prefix}_{number}"


    def _warm_up_playback_renderer(
        self,
        max_frames: int = 120,
    ) -> None:

        LOGGER.info("Warming up playback renderer.")
        for frame_index in range(1, max_frames + 1):
            if self.environment.render() is not None:
                LOGGER.info(
                    "Playback renderer warmed up after %d frame(s).",
                    frame_index,
                )
                return
        raise RuntimeError(
            "Playback renderer did not produce a valid RGB frame after "
            f"{max_frames} warmup frames."
        )


    def _prepare_algorithm_from_pending_checkpoint(self) -> None:

        payload = self._pending_checkpoint_payload
        if payload is None:
            return

        algorithm_state = payload["runner"]["algorithm"]
        self.algorithm.prepare_checkpoint_load(algorithm_state)


    def _callback_state_entries(self) -> list[dict[str, Any]]:
        return [
            {
                "type": type(callback).__name__,
                "state": callback.checkpoint_state_dict()
            }
            for callback in self.callbacks
        ]


    def _snapshot_before_evaluation(self) -> None:

        if self._checkpoint_rng_snapshot is None:
            self._checkpoint_rng_snapshot = self._rng_state_dict()
        if self._checkpoint_environment_snapshot is None:
            self._checkpoint_environment_snapshot = self._environment_state_dict()
        if (
            self._checkpoint_callback_snapshot is None
            and any(
                isinstance(callback, StageCallback)
                for callback in self.callbacks
            )
        ):
            self._checkpoint_callback_snapshot = deepcopy(self._callback_state_entries())


    def _environment_state_dict(self) -> dict[str, Any] | None:
        if self._checkpoint_environment_snapshot is not None:
            return deepcopy(self._checkpoint_environment_snapshot)
        if (
            self._checkpoint_callback_snapshot is not None
            and not self._environment_checkpoint_restored
        ):
            # Keep loaded callback history paired with its missing environment state.
            return None
        return self.environment.checkpoint_state_dict()


    def _rng_state_dict(self) -> dict[str, Any]:
        if self._pending_rng_state is not None:
            return deepcopy(self._pending_rng_state)
        if self._checkpoint_rng_snapshot is not None:
            return deepcopy(self._checkpoint_rng_snapshot)
        return {
            "python": random.getstate(),
            "numpy": np.random.get_state(),
            "torch_cpu": torch.get_rng_state().clone(),
            # Do not initialize CUDA solely to save a CPU training checkpoint.
            "torch_cuda": (
                [state.clone() for state in torch.cuda.get_rng_state_all()]
                if torch.cuda.is_initialized() else []
            ),
        }


    def _restore_rng_state(
        self,
        state: Mapping[str, Any],
    ) -> None:
        random.setstate(state["python"])
        np.random.set_state(state["numpy"])
        # torch.load(map_location=...) may have moved RNG tensors to CUDA.
        torch.set_rng_state(state["torch_cpu"].cpu())
        cuda_states = state["torch_cuda"]
        if not cuda_states:
            return
        device_count = torch.cuda.device_count()
        if len(cuda_states) != device_count:
            LOGGER.warning(
                "CUDA device count changed from %d to %d; restoring RNG state "
                "only for matching device indices.",
                len(cuda_states), device_count,
            )
        for index, cuda_state in enumerate(cuda_states[:device_count]):
            torch.cuda.set_rng_state(cuda_state.cpu(), device=index)


    def close(self) -> None:

        self._pending_checkpoint_payload = None
        self._pending_callback_states = None
        self._environment_checkpoint_restored = False
        self._checkpoint_callback_snapshot = None
        self._checkpoint_environment_snapshot = None
        self._pending_rng_state = None
        self._checkpoint_rng_snapshot = None
        with ExitStack() as cleanup:
            cleanup.callback(self._close_algorithm)
            cleanup.callback(self._close_environment)
            self._close_callbacks()


    def _close_environment(self) -> None:
        if hasattr(self, "environment"):
            environment = self.environment
            del self.environment
            environment.close()


    def _close_algorithm(self) -> None:
        if hasattr(self, "algorithm"):
            algorithm = self.algorithm
            del self.algorithm
            algorithm.close()


    def save(
        self,
        path: Path | None = None,
    ) -> Path:
        
        if path is None:
            directory = Path(self.context.save_dir) / "checkpoints"
            if self.stage_index is not None:
                directory = directory / f"stage_{self.stage_index:03d}"
            path = directory / "latest.pt"

        payload = {
            "runner_type": type(self).__name__,
            "runner": self.checkpoint_state_dict(),
        }
        checkpoint_path = atomic_save(payload, path)
        self.algorithm.save_module_artifacts(path.parent / "modules")
        return checkpoint_path


    def checkpoint_state_dict(self) -> dict[str, Any]:
        return {
            "current_iteration": self.current_iteration,
            "stage_index": self.stage_index,
            "algorithm": self.algorithm.checkpoint_state_dict(),
            "environment": self._environment_state_dict(),
            "callbacks": (
                deepcopy(self._checkpoint_callback_snapshot)
                if self._checkpoint_callback_snapshot is not None
                else self._callback_state_entries()
            ),
            "rng": self._rng_state_dict(),
        }


    def load(
        self,
        mode: RestoreMode = RestoreMode.RESUME,
    ) -> None:
        if not isinstance(mode, RestoreMode):
            raise TypeError("mode must be a RestoreMode value.")
        
        if not hasattr(self, "algorithm"):
            raise RuntimeError("Runner must be configured before loading.")
        
        payload = self._pending_checkpoint_payload
        if payload is None:
            raise RuntimeError(
                "prepare_checkpoint_load() must be called before load()."
            )

        self._pending_callback_states = None
        runner_state = payload["runner"]
        loaded_stage_index = runner_state.get("stage_index")
        if loaded_stage_index is None:
            loaded_stage_index = 0
        if loaded_stage_index != (self.stage_index if self.stage_index is not None else 0):
            raise RuntimeError(
                "Checkpoint stage does not match configured stage: "
                f"{loaded_stage_index!r} != {self.stage_index!r}."
            )
        current_iteration = runner_state.get("current_iteration", -1)
        if (
            not isinstance(current_iteration, int)
            or isinstance(current_iteration, bool)
            or current_iteration < -1
        ):
            raise ValueError(
                "Checkpoint 'current_iteration' must be an integer "
                "greater than or equal to -1."
            )
        self.algorithm.load_checkpoint_state_dict(
            runner_state["algorithm"],
            load_optimizer=(mode is not RestoreMode.EVALUATE),
        )
        environment_state = runner_state.get("environment")
        self._environment_checkpoint_restored = False
        if environment_state is not None:
            self.environment.load_checkpoint_state_dict(environment_state)
            self._environment_checkpoint_restored = True
        self._checkpoint_environment_snapshot = None
        self.current_iteration = current_iteration
        callback_states = runner_state.get("callbacks")
        self._checkpoint_callback_snapshot = (
            deepcopy(list(callback_states))
            if callback_states is not None
            else None
        )
        if mode is RestoreMode.RESUME and callback_states is not None:
            if not isinstance(callback_states, Sequence):
                raise TypeError("Checkpoint 'callbacks' must be a sequence.")
            self._pending_callback_states = callback_states
        self._pending_rng_state = None
        self._checkpoint_rng_snapshot = None
        if mode is RestoreMode.RESUME:
            rng_state = runner_state.get("rng")
            if rng_state is not None:
                if not isinstance(rng_state, Mapping):
                    raise TypeError("Checkpoint RNG state must be a mapping.")
                self._pending_rng_state = deepcopy(dict(rng_state))
        self._pending_checkpoint_payload = None


    def _load_pending_callback_states(self) -> None:
        callback_states = self._pending_callback_states
        if callback_states is None:
            return
        if len(callback_states) != len(self.callbacks):
            raise RuntimeError(
                "Checkpoint callback count does not match current configuration."
            )
        for callback, entry in zip(self.callbacks, callback_states):
            expected_type = type(callback).__name__
            if entry.get("type") != expected_type:
                raise RuntimeError(
                    "Checkpoint callback order does not match current "
                    f"configuration: expected {expected_type!r}, got "
                    f"{entry.get('type')!r}."
                )
            state = entry.get("state", {})
            if not isinstance(state, Mapping):
                raise TypeError("Checkpoint callback state must be a mapping.")
            if isinstance(callback, StageCallback):
                callback.load_checkpoint_state_dict(
                    state,
                    environment_restored=self._environment_checkpoint_restored,
                )
            else:
                callback.load_checkpoint_state_dict(state)
        self._pending_callback_states = None


    def prepare_checkpoint_load(
        self,
        path: Path
    ) -> dict[str, Any]:

        payload = torch.load(
            path,
            map_location=self.context.device,
            weights_only=False,
        )
        self._pending_checkpoint_payload = payload
        self._environment_checkpoint_restored = False
        self._pending_callback_states = None
        self._checkpoint_callback_snapshot = None
        self._checkpoint_environment_snapshot = None
        self._pending_rng_state = None
        self._checkpoint_rng_snapshot = None
        return payload

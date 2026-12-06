import pytest
import torch
import yaml
import numpy as np
from collections.abc import Mapping, Sequence
from datetime import datetime, tzinfo
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

from envs import BaseEnv
from envs.registry import ENV_TYPE_MAP
from rl.algorithms import OnPolicyAlgorithm, PolicyOutput
from runners import OnPolicyRunner, RestoreMode
from runners.callbacks import BaseCallback
from runners import on_policy as on_policy_module
from runners.utils import parse_tracking_specs
from utils import Component, ComponentInfo, RuntimeContext


class TrackingEnvironment(BaseEnv):
    instances: list["TrackingEnvironment"] = []
    SUPPORTS_CONCURRENT_INSTANCES: bool = True

    @property
    def render_mode(self) -> str:
        return "human"

    def __init__(self, context: RuntimeContext) -> None:
        super().__init__(context)
        self.closed = False
        self._playback_environment: TrackingEnvironment | None = None
        self.instances.append(self)

    def config_update(
        self,
        component: Component,
        num_envs: int = 1,
        **kwargs: Any,
    ) -> None:
        self.num_envs = num_envs
        self._component = component

    def prepare_playback(self, render_mode: str | None = None) -> None:
        if not self.supports_concurrent_instances:
            return
        temporary = type(self)(self.context)
        temporary.config_update(self._component, num_envs=1)
        self._playback_environment = temporary
        self._training_num_envs = self.num_envs
        self.num_envs = temporary.num_envs

    def terminate_playback(self) -> None:
        if self._playback_environment is not None:
            self._playback_environment.close()
            self._playback_environment = None
            self.num_envs = self._training_num_envs

    def reset(self) -> torch.Tensor:
        return torch.zeros(self.num_envs, 1)

    def step(
        self,
        action: torch.Tensor,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        dict[str, Any],
    ]:
        raise NotImplementedError

    def close(self) -> None:
        self.closed = True

    def render(self) -> np.ndarray | None:
        return None


    @property
    def render_fps(self) -> float:
        return 50.0


    @property
    def action_dim(self) -> int:
        return 1


    @property
    def observation_dim(self) -> int:
        return 1


    @property
    def observation_slices(self) -> dict[str, slice]:
        return {"observation": slice(0, 1)}


class MinimalAlgorithm(OnPolicyAlgorithm):
    def set_train_mode(self) -> None:
        return None

    def config_update(self, *args: Any, **kwargs: Any) -> None:
        raise NotImplementedError

    def act(
        self,
        obs: torch.Tensor,
        deterministic: bool = False,
    ) -> PolicyOutput:
        raise NotImplementedError

    def process_transition(
        self,
        obs: torch.Tensor,
        policy_output: PolicyOutput,
        reward: torch.Tensor,
        terminated: torch.Tensor,
        truncated: torch.Tensor,
        next_obs: torch.Tensor,
        info: Mapping[str, Any] | None = None,
    ) -> None:
        raise NotImplementedError

    def compute_returns(self, last_obs: torch.Tensor) -> None:
        raise NotImplementedError

    def update(self) -> dict[str, float]:
        raise NotImplementedError

    def set_learning_rate(self, learning_rate: float) -> None:
        self.learning_rate = learning_rate

    def close(self) -> None:
        return None


def test_environment_default_checkpoint_contract(runtime_context):
    environment = TrackingEnvironment(runtime_context)
    assert environment.checkpoint_state_dict() == {}
    environment.load_checkpoint_state_dict({})
    with pytest.raises(TypeError, match="must be a mapping"):
        environment.load_checkpoint_state_dict(None)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="does not support"):
        environment.load_checkpoint_state_dict({"task": {}})


class StopAtStepStartCallback(BaseCallback):
    def __init__(self) -> None:
        self.runner = None

    def _on_step_start(self, *args: Any, **kwargs: Any) -> bool:
        return False


class StopAtIterationStartCallback(BaseCallback):
    def __init__(self) -> None:
        self.iterations: list[int] = []

    def _on_iteration_start(self, *args: Any, **kwargs: Any) -> bool:
        self.iterations.append(self.runner.current_iteration)
        return False


def test_train_stops_before_empty_rollout_update(
    runtime_context: RuntimeContext,
) -> None:
    runner = OnPolicyRunner(context=runtime_context)
    runner.environment = TrackingEnvironment(runtime_context)
    runner.environment.num_envs = 1
    runner.algorithm = MinimalAlgorithm(runtime_context)
    runner.max_iterations = 1
    runner.rollout_length = 1
    callback = StopAtStepStartCallback()
    runner.callbacks = [callback]

    runner.train()

    assert runner.stop_callback == [callback]


def test_train_resumes_from_iteration_after_checkpoint(
    runtime_context: RuntimeContext,
) -> None:
    runner = OnPolicyRunner(context=runtime_context)
    runner.environment = TrackingEnvironment(runtime_context)
    runner.environment.num_envs = 1
    runner.algorithm = MinimalAlgorithm(runtime_context)
    runner.current_iteration = 2
    runner.max_iterations = 5
    runner.rollout_length = 1
    callback = StopAtIterationStartCallback()
    callback.runner = runner
    runner.callbacks = [callback]

    runner.train()

    assert callback.iterations == [3]


@pytest.mark.parametrize("current_iteration", [-2, True, 1.5])
def test_load_rejects_invalid_checkpoint_iteration(
    runtime_context: RuntimeContext,
    current_iteration: Any,
) -> None:
    runner = OnPolicyRunner(context=runtime_context)
    runner.algorithm = MinimalAlgorithm(runtime_context)
    runner._pending_checkpoint_payload = {
        "runner": {
            "stage_index": None,
            "current_iteration": current_iteration,
            "algorithm": {},
        },
    }

    with pytest.raises(ValueError, match="current_iteration"):
        runner.load()


def test_stage_change_and_evaluation_clear_pending_callback_history(
    runtime_context: RuntimeContext,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runner = OnPolicyRunner(runtime_context)
    runner.stage_index = 0
    runner._pending_callback_states = [{"type": "StageCallback", "state": {}}]
    monkeypatch.setattr(runner, "_build_environment", lambda **kwargs: None)
    monkeypatch.setattr(runner, "_build_algorithm", lambda **kwargs: None)
    runner.config_update(
        Component(None, None, None, None, None, None),
        max_iterations=1, rollout_length=1, stage_index=1,
    )
    assert runner._pending_callback_states is None

    runner._pending_callback_states = [{"type": "StageCallback", "state": {}}]
    runner.environment = cast(BaseEnv, SimpleNamespace(
        reset=lambda: None, checkpoint_state_dict=lambda: {},
        set_training_mode=lambda training: None,
    ))
    runner.algorithm = cast(OnPolicyAlgorithm, SimpleNamespace(set_eval_mode=lambda: None))
    runner.callbacks = cast(
        list[BaseCallback], [SimpleNamespace(_on_test_start=lambda **kwargs: False)]
    )
    runner.test(num_episodes=1)
    assert runner._pending_callback_states is None


def test_load_rejects_unknown_restore_mode(runtime_context: RuntimeContext) -> None:
    runner = OnPolicyRunner(runtime_context)
    with pytest.raises(TypeError, match="RestoreMode"):
        runner.load(mode="resume")  # type: ignore[arg-type]


def test_runner_reports_recent_rollout_length_mean(
    runtime_context: RuntimeContext,
) -> None:
    runner = OnPolicyRunner(context=runtime_context)
    runner.current_iteration = 3
    runner._update_rollout_length_history_size(3)
    runner._recent_rollout_lengths.extend((8, 6, 4, 2))

    info = runner._get_info()

    assert info["runner/current_iter"] == 3
    assert info["rollout/mean_len"] == pytest.approx(4.0)


def test_runner_initializes_rollout_length_history_with_zeros(
    runtime_context: RuntimeContext,
) -> None:
    runner = OnPolicyRunner(context=runtime_context)

    assert len(runner._recent_rollout_lengths) == 50
    assert set(runner._recent_rollout_lengths) == {0}


def test_runner_tracks_rollout_length_for_each_environment(
    runtime_context: RuntimeContext,
) -> None:
    runner = OnPolicyRunner(context=runtime_context)
    runner.current_iteration = 0
    runner._environment_rollout_lengths = torch.zeros(
        2,
        dtype=torch.long,
    )

    runner._record_environment_rollout_lengths(
        terminated=torch.tensor([False, False]),
        truncated=torch.tensor([False, False]),
    )
    assert set(runner._recent_rollout_lengths) == {0}

    runner._record_environment_rollout_lengths(
        terminated=torch.tensor([True, False]),
        truncated=torch.tensor([False, False]),
    )
    runner._record_environment_rollout_lengths(
        terminated=torch.tensor([False, False]),
        truncated=torch.tensor([False, True]),
    )

    assert [
        length
        for length in runner._recent_rollout_lengths
        if length > 0
    ] == [2, 3]
    assert runner._environment_rollout_lengths.tolist() == [1, 0]
    info = runner._get_info()
    assert info["rollout/mean_len"] == pytest.approx(0.1)


def test_runner_reports_zero_mean_before_any_environment_finishes(
    runtime_context: RuntimeContext,
) -> None:
    runner = OnPolicyRunner(context=runtime_context)
    runner.current_iteration = 0

    assert runner._get_info() == {
        "runner/current_iter": 0,
        "rollout/mean_len": 0.0,
    }


def test_runner_rejects_invalid_rollout_length_history_size(
    runtime_context: RuntimeContext,
) -> None:
    runner = OnPolicyRunner(context=runtime_context)

    with pytest.raises(ValueError, match="rollout_length_history_size"):
        runner._update_rollout_length_history_size(0)


def test_play_restores_original_environment_after_failure(
    runtime_context: RuntimeContext,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    environment_config = tmp_path / "environment.yaml"
    environment_config.write_text(
        yaml.safe_dump({"num_envs": 64}),
        encoding="utf-8",
    )
    component = Component(
        runner=None,
        algorithm=None,
        policy=None,
        environment=ComponentInfo(
            type="tracking_test",
            config=environment_config,
        ),
        simulator=None,
        task=None,
    )
    monkeypatch.setitem(
        ENV_TYPE_MAP,
        "tracking_test",
        TrackingEnvironment,
    )
    TrackingEnvironment.instances.clear()

    runner = OnPolicyRunner(context=runtime_context)
    original_environment = TrackingEnvironment(runtime_context)
    original_environment.config_update(component=component, num_envs=64)
    runner.environment = original_environment
    runner.algorithm = MinimalAlgorithm(runtime_context)
    runner._merge_component(component)

    def fail_during_play(
        num_steps: int,
        formats: str | Sequence[str],
        frame_saver: Any,
        session: Any = None,
    ) -> None:
        assert frame_saver is None
        assert runner.environment is original_environment
        assert runner.environment.num_envs == 1
        raise RuntimeError("play failed")

    monkeypatch.setattr(runner, "_play_steps", fail_during_play)

    with pytest.raises(RuntimeError, match="play failed"):
        runner.play(num_steps=1, formats="gif", num_plays=1, mode="configured")

    temporary_environment = TrackingEnvironment.instances[-1]
    assert temporary_environment is not original_environment
    assert temporary_environment.closed is True
    assert runner.environment is original_environment
    assert original_environment.closed is False
    assert original_environment.num_envs == 64


def test_play_reuses_environment_when_concurrent_instances_are_unsupported(
    runtime_context: RuntimeContext,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    TrackingEnvironment.instances.clear()
    runner = OnPolicyRunner(context=runtime_context)
    environment = TrackingEnvironment(runtime_context)
    environment.num_envs = 64
    environment.SUPPORTS_CONCURRENT_INSTANCES = False
    runner.environment = environment
    runner.algorithm = MinimalAlgorithm(runtime_context)

    def fail_during_play(
        num_steps: int,
        formats: str | Sequence[str],
        frame_saver: Any,
        session: Any = None,
    ) -> None:
        assert runner.environment is environment
        assert runner.environment.num_envs == 64
        raise RuntimeError("play failed")

    monkeypatch.setattr(runner, "_play_steps", fail_during_play)

    with pytest.raises(RuntimeError, match="play failed"):
        runner.play(num_steps=1, formats="gif", num_plays=1, mode="configured")

    assert TrackingEnvironment.instances == [environment]
    assert environment.closed is False


def test_human_ros2_play_owns_command_session_lifecycle(
    runtime_context: RuntimeContext,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from runners.utils import ros2_keyboard
    from runners.utils.human_ros2_config import PROJECT_ROOT

    events: list[str] = []

    class FakeSession:
        def __init__(self, config: Any) -> None:
            assert config.topic == "/cmd_vel"
            events.append("session_start")

        def close(self) -> None:
            events.append("session_close")

    monkeypatch.setattr(ros2_keyboard, "Ros2KeyboardSession", FakeSession)
    monkeypatch.setattr(
        TrackingEnvironment,
        "set_playback_command_source",
        lambda self, source, fixed_commands=None: events.append("attach" if source is not None else "detach"),
    )
    runner = OnPolicyRunner(context=runtime_context)
    environment = TrackingEnvironment(runtime_context)
    environment.SUPPORTS_CONCURRENT_INSTANCES = False
    runner.environment = environment
    runner.algorithm = MinimalAlgorithm(runtime_context)
    config_path = PROJECT_ROOT / "configs/playback/locomotion_phase.yaml"
    monkeypatch.setattr(runner, "_play_steps", lambda **kwargs: events.append("step") or True)

    runner.play(
        num_steps=None, formats="gif", num_plays=1, mode="human_ros2",
        playback_config=config_path,
    )

    assert events == ["session_start", "attach", "step", "detach", "session_close"]
    assert runner.environment is environment


def test_ros2_keyboard_session_distinguishes_close_from_failure() -> None:
    from runners.utils.ros2_keyboard import Ros2KeyboardSession

    session = object.__new__(Ros2KeyboardSession)
    setattr(session, "_process", SimpleNamespace(is_alive=lambda: True, exitcode=None))
    assert session.is_open()

    setattr(session, "_process", SimpleNamespace(is_alive=lambda: False, exitcode=0))
    assert not session.is_open()

    setattr(session, "_process", SimpleNamespace(is_alive=lambda: False, exitcode=1))
    with pytest.raises(RuntimeError, match="exited with code 1"):
        session.is_open()


def test_playback_file_name_uses_stage_iteration_and_collision_suffix(
    runtime_context: RuntimeContext,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FixedDatetime(datetime):
        @classmethod
        def now(cls, tz: tzinfo | None = None) -> "FixedDatetime":
            return cls(2026, 9, 25, 14, 51, 31, tzinfo=tz)

    monkeypatch.setattr(on_policy_module, "datetime", FixedDatetime)
    runner = OnPolicyRunner(context=runtime_context)
    runner.stage_index = 2
    runner.current_iteration = 124
    video_dir = tmp_path / "videos"
    video_dir.mkdir()

    first_name = "stage_002_iter_0125_20260925_145131_1"
    assert runner._next_playback_file_name(video_dir) == first_name
    (video_dir / f"{first_name}.gif").touch()
    assert runner._next_playback_file_name(video_dir) == (
        "stage_002_iter_0125_20260925_145131_2"
    )


def test_play_records_requested_number_of_plays(
    runtime_context: RuntimeContext,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runner = OnPolicyRunner(context=runtime_context)
    environment = TrackingEnvironment(runtime_context)
    environment.SUPPORTS_CONCURRENT_INSTANCES = False
    runner.environment = environment
    runner.algorithm = MinimalAlgorithm(runtime_context)
    recordings: list[int] = []

    def record_playback(
        num_steps: int,
        formats: Any,
        frame_saver: Any,
        session: Any = None,
    ) -> bool:
        recordings.append(num_steps)
        return True

    monkeypatch.setattr(runner, "_play_steps", record_playback)
    runner.play(num_steps=12, formats="gif", num_plays=3, mode="configured")

    assert recordings == [12, 12, 12]


@pytest.mark.parametrize("num_plays", [0, -1, True, 1.5])
def test_play_rejects_invalid_play_count(
    runtime_context: RuntimeContext,
    num_plays: Any,
) -> None:
    runner = OnPolicyRunner(context=runtime_context)
    runner.environment = TrackingEnvironment(runtime_context)
    runner.algorithm = MinimalAlgorithm(runtime_context)

    with pytest.raises(ValueError, match="num_plays"):
        runner.play(num_steps=1, formats="gif", num_plays=num_plays, mode="configured")


@pytest.mark.parametrize("tracking", [False, True])
def test_play_stops_when_primary_environment_episode_ends(
    runtime_context: RuntimeContext,
    monkeypatch: pytest.MonkeyPatch,
    tracking: bool,
) -> None:
    class PlaybackEnvironment(TrackingEnvironment):
        def __init__(self, context: RuntimeContext) -> None:
            super().__init__(context)
            self.num_envs = 2
            self.steps = 0

        def step(self, action: torch.Tensor):
            self.steps += 1
            done = torch.tensor([False, self.steps == 2])
            obs = torch.zeros(2, 1)
            info = {
                "command/lin_vel_x": torch.tensor([0.0, float(self.steps)]),
                "command/lin_vel_y": torch.tensor([0.0, 0.2]),
                "command/ang_vel_z": torch.tensor([0.0, 0.3]),
                "state/base_lin_vel_body": torch.tensor([[0.0, 0.0, 0.0], [0.4, 0.1, 0.0]]),
                "state/base_ang_vel_body": torch.tensor([[0.0, 0.0, 0.0], [9.0, 0.0, 0.5]]),
            }
            return obs, obs, torch.zeros(2), done, torch.zeros(2, dtype=torch.bool), info

        def render(self) -> np.ndarray:
            return np.zeros((2, 2, 3), dtype=np.uint8)

        @property
        def playback_env_index(self) -> int:
            return 1

    environment = PlaybackEnvironment(runtime_context)
    runner = OnPolicyRunner(context=runtime_context)
    runner.environment = environment
    runner.callbacks = []
    if tracking:
        runner.tracking_specs = parse_tracking_specs(
            yaml.safe_load(
                (Path(__file__).resolve().parents[1] / "configs/runners/mujoco_rollout_256.yaml")
                .read_text(encoding="utf-8")
            )["playback"]
        )
    runner.algorithm = MinimalAlgorithm(runtime_context)
    runner.algorithm.set_eval_mode = lambda: None
    monkeypatch.setattr(
        runner.algorithm,
        "act",
        lambda obs, deterministic=False: PolicyOutput(
            action=torch.zeros(2, 1),
            log_prob=torch.zeros(2),
            value=torch.zeros(2),
        ),
    )
    runner.algorithm.reset_policy_state = lambda env_ids=None: None
    saved_frame_counts: list[int] = []
    saved_commands: list[Any] = []
    saved_measured: list[Any] = []
    saved_labels: list[str] = []

    def capture_frames(frames: list[np.ndarray], **kwargs: Any) -> list[Path]:
        saved_frame_counts.append(len(frames))
        if tracking:
            saved_commands.extend(kwargs["commands"])
            saved_measured.extend(kwargs["measured"])
            saved_labels.extend(spec.label for spec in kwargs["tracking_specs"])
        else:
            assert kwargs["commands"] is kwargs["measured"] is kwargs["tracking_specs"] is None
        return []

    runner._play_steps(
        num_steps=10,
        formats="gif",
        frame_saver=capture_frames,
    )

    assert environment.steps == 2
    assert saved_frame_counts == [2]
    if not tracking:
        return
    assert np.allclose(saved_commands, [(1.0, 0.2, 0.3), (2.0, 0.2, 0.3)])
    assert np.allclose(saved_measured, [(0.4, 0.1, 0.5), (0.4, 0.1, 0.5)])
    assert saved_labels == [
        "X linear velocity (m/s)",
        "Y linear velocity (m/s)",
        "Z angular velocity (rad/s)",
    ]


def test_play_warms_up_renderer_before_progress_callbacks(
    runtime_context: RuntimeContext,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    lifecycle: list[str] = []

    class WarmupEnvironment(TrackingEnvironment):
        @property
        def render_mode(self) -> str:
            return "rgb_array"

        def __init__(self, context: RuntimeContext) -> None:
            super().__init__(context)
            self.num_envs = 1
            self.render_calls = 0

        def render(self) -> np.ndarray | None:
            self.render_calls += 1
            lifecycle.append(f"render:{self.render_calls}")
            if self.render_calls < 3:
                return None
            return np.zeros((2, 2, 3), dtype=np.uint8)

    environment = WarmupEnvironment(runtime_context)
    runner = OnPolicyRunner(context=runtime_context)
    runner.environment = environment
    callback = StopAtStepStartCallback()
    callback._on_play_start = lambda **kwargs: (
        lifecycle.append("play.start") or True
    )
    runner.callbacks = [callback]
    runner.algorithm = MinimalAlgorithm(runtime_context)
    runner.algorithm.set_eval_mode = lambda: None

    runner._play_steps(
        num_steps=10,
        formats="gif",
        frame_saver=lambda frames, **kwargs: [],
    )

    assert lifecycle[:4] == [
        "render:1",
        "render:2",
        "render:3",
        "play.start",
    ]


def test_human_playback_does_not_wait_for_rgb_frames(
    runtime_context: RuntimeContext,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class HumanEnvironment(TrackingEnvironment):
        def __init__(self, context: RuntimeContext) -> None:
            super().__init__(context)
            self.num_envs = 1
            self.render_calls = 0

        def step(self, action: torch.Tensor):
            obs = torch.zeros(1, 1)
            done = torch.zeros(1, dtype=torch.bool)
            return obs, obs, torch.zeros(1), done, done, {}

        def render(self) -> None:
            self.render_calls += 1

    environment = HumanEnvironment(runtime_context)
    runner = OnPolicyRunner(context=runtime_context)
    runner.environment = environment
    runner.callbacks = []
    runner.algorithm = MinimalAlgorithm(runtime_context)
    runner.algorithm.set_eval_mode = lambda: None
    monkeypatch.setattr(
        runner.algorithm,
        "act",
        lambda obs, deterministic=False: PolicyOutput(
            action=torch.zeros(1, 1),
            log_prob=torch.zeros(1),
            value=torch.zeros(1),
        ),
    )
    saved_frames: list[int] = []

    def save_frames(frames: list[np.ndarray], **kwargs: Any) -> list[Path]:
        saved_frames.append(len(frames))
        return []

    runner._play_steps(
        num_steps=2,
        formats="gif",
        frame_saver=save_frames,
    )

    assert environment.render_calls == 3
    assert saved_frames == []


def test_human_playback_polls_before_reset_and_each_step(
    runtime_context: RuntimeContext,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[str] = []

    class PollingEnvironment(TrackingEnvironment):
        def __init__(self, context: RuntimeContext) -> None:
            super().__init__(context)
            self.num_envs = 1

        def reset(self) -> torch.Tensor:
            events.append("reset")
            return torch.zeros(1, 1)

        def step(self, action: torch.Tensor):
            events.append("step")
            obs = torch.zeros(1, 1)
            done = torch.zeros(1, dtype=torch.bool)
            return obs, obs, torch.zeros(1), done, done, {}

    class Session:
        def poll(self) -> None:
            events.append("poll")

        def is_open(self) -> bool:
            return True

    runner = OnPolicyRunner(context=runtime_context)
    runner.environment = PollingEnvironment(runtime_context)
    runner.callbacks = []
    runner.algorithm = MinimalAlgorithm(runtime_context)
    runner.algorithm.set_eval_mode = lambda: None
    monkeypatch.setattr(
        runner.algorithm,
        "act",
        lambda obs, deterministic=False: PolicyOutput(
            action=torch.zeros(1, 1),
            log_prob=torch.zeros(1),
            value=torch.zeros(1),
        ),
    )

    runner._play_steps(
        num_steps=2,
        formats="gif",
        frame_saver=None,
        session=Session(),
    )

    assert events == ["poll", "reset", "poll", "step", "poll", "step"]


def test_runner_closes_environment_after_callback_failure(runtime_context):
    runner = OnPolicyRunner(runtime_context)
    calls = []

    def fail_close():
        calls.append("callback.failed")
        raise RuntimeError("callback close failed")

    runner.callbacks = cast(list[BaseCallback], [
        SimpleNamespace(_on_close=fail_close),
        SimpleNamespace(_on_close=lambda: calls.append("callback.closed")),
    ])
    runner.environment = cast(BaseEnv, SimpleNamespace(close=lambda: calls.append("environment")))
    runner.algorithm = cast(OnPolicyAlgorithm, SimpleNamespace(close=lambda: calls.append("algorithm")))
    with pytest.raises(RuntimeError, match="callback close failed"):
        runner.close()
    runner.close()
    assert calls == ["callback.failed", "callback.closed", "environment", "algorithm"]

def test_runner_closes_active_scene_if_configuration_fails(runtime_context, monkeypatch):
    runner = OnPolicyRunner(runtime_context)
    calls = []

    def reject_algorithm(**kwargs):
        raise RuntimeError("algorithm rejected scene metadata")

    runner.environment = cast(BaseEnv, SimpleNamespace(close=lambda: calls.append("environment")))
    monkeypatch.setattr(runner, "_build_environment", lambda **kwargs: None)
    monkeypatch.setattr(runner, "_build_algorithm", reject_algorithm)
    with pytest.raises(RuntimeError, match="algorithm rejected scene metadata"):
        runner.config_update(Component(None, None, None, None, None, None), max_iterations=1, rollout_length=1)
    assert calls == ["environment"]
    assert not hasattr(runner, "environment")

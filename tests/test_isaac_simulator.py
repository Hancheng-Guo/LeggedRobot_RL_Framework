import pytest
import torch
import subprocess
import sys
import numpy as np
from pathlib import Path
from typing import Any

from envs.simulators.isaac_sim import IsaacSimSimulator
from envs.simulators.isaac_sim_backend import (
    IsaacSimModelMetadata,
    IsaacSimResetState,
)
from envs.simulators.isaac_sim_runtime import IsaacSimRuntime
from envs.simulators.terrain import TerrainGeometry
from envs.simulators.registry import SIM_TYPE_MAP
from utils import Component


pytestmark = pytest.mark.isaacsim


def test_warp_scan_compares_a_transformed_link_triangle_with_the_ground():
    pytest.importorskip("pxr")
    pytest.importorskip("warp")
    from pxr import Usd, UsdGeom

    from envs.simulators.isaac_sim_scene_rays import IsaacSceneRayQuery

    stage = Usd.Stage.CreateInMemory()
    assert stage is not None
    UsdGeom.Xform.Define(stage, "/Robot")
    UsdGeom.Xform.Define(stage, "/Robot/Link")
    triangle: Any = UsdGeom.Mesh.Define(stage, "/Robot/Link/Visual")
    triangle.CreatePointsAttr([(0., 0., 0.), (1., 0., 0.), (0., 1., 0.)])
    triangle.CreateFaceVertexCountsAttr([3])
    triangle.CreateFaceVertexIndicesAttr([0, 1, 2])

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    query = IsaacSceneRayQuery(stage, "/Robot", ("/Link",), device, terrain_mesh=None)
    origins = torch.tensor([[[-.25, -.25, 1.]]] * 2, device=device)
    directions = torch.tensor([[[[0., 0., -1.], [0., 0., 0.]]]] * 2, device=device)
    positions = torch.tensor([[[0., 0., .5]], [[2., 0., .5]]], device=device)
    # A half turn around z covers (-.25, -.25) only in the first environment.
    orientations = torch.tensor([[[0., 0., 0., 1.]]] * 2, device=device)
    distances, ground = query(
        origins, directions, limit=1., positions=positions, orientations=orientations,
        include_ground=True,
    )
    expected = distances.new_tensor([[[.5, torch.nan]], [[1., torch.nan]]])
    torch.testing.assert_close(distances, expected, equal_nan=True)
    assert ground.tolist() == [[[False, False]], [[True, False]]]


class FakeIsaacBackend:
    def __init__(self, context) -> None:
        self.context = context
        self.configure_arguments: dict[str, object] = {}
        self.reset_ids: torch.Tensor | None = None
        self.step_action: torch.Tensor | None = None
        self.step_frame_skip: int | None = None
        self.closed = False
        self.activated_mode: str | None = None
        self.render_mode: str | None = None

    def get_scan_pose(self):
        state = self.get_state()
        return state["qpos"][:, :3], state["qpos"][:, 3:7], state["geom_xpos"][:, 1:3]

    def resolve_scan_mounts(self, names):
        return torch.zeros(len(names), 3), torch.tensor([[0., 0., -1.]]).repeat(len(names), 1)

    def query_scene_rays(self, origins, directions, max_distance, env_ids, *, include_ground, include_robot):
        return torch.full_like(directions[..., 0], torch.nan), torch.zeros_like(directions[..., 0], dtype=torch.bool)

    def activate_playback(self, render_mode: str) -> None:
        self.activated_mode = render_mode
        self.render_mode = render_mode

    def terminate_playback(self) -> None:
        mode = self.configure_arguments["render_mode"]
        assert mode is None or isinstance(mode, str)
        self.render_mode = mode

    @property
    def playback_env_index(self) -> int:
        return 0

    def configure(self, **configuration: Any) -> None:
        self.configure_arguments = configuration
        mode = configuration["render_mode"]
        assert mode is None or isinstance(mode, str)
        self.render_mode = mode
        self.num_envs = int(configuration["num_envs"])
        self.metadata = IsaacSimModelMetadata(
            body_names=("trunk", "FR_foot", "FL_foot"),
            dof_names=("FR_joint", "FL_joint"),
            joint_default_pos=torch.tensor((0.25, -0.25)),
            joint_pos_limits=torch.tensor(((-1.0, 1.0), (-2.0, 2.0))),
            actuator_ctrl_range=torch.tensor(((-1.0, 1.0), (-2.0, 2.0))),
            actuator_default_ctrl=torch.tensor((0.25, -0.25)),
            gravity=torch.tensor((0.0, 0.0, -9.81)),
            body_prim_paths=("/trunk", "/FR_foot", "/FL_foot"),
            base_body_prim_path="/trunk",
            foot_body_prim_paths=("/FR_foot", "/FL_foot"),
            floor_prim_paths=(
                tuple(configuration["floor_prim_paths"])
                or ("/World/GroundPlane",)
            ),
        )

    def reset(self, env_ids: torch.Tensor | None = None) -> None:
        self.reset_ids = env_ids

    def step(self, action: torch.Tensor, frame_skip: int, *, batches=None) -> None:
        if batches is not None:
            assert sum(batches) == frame_skip
        self.step_action = action
        self.step_frame_skip = frame_skip

    def get_state(
        self,
        env_ids: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        count = self.num_envs if env_ids is None else env_ids.numel()
        return {
            "qpos": torch.zeros(count, 9),
            "qvel": torch.zeros(count, 8),
            "qacc": torch.zeros(count, 8),
            "ctrl": torch.zeros(count, 2),
            "geom_xpos": torch.zeros(count, 4, 3),
            "geom_xvel": torch.zeros(count, 4, 6),
            "actuator_force": torch.zeros(count, 2),
            "base_lin_vel_body": torch.zeros(count, 3),
            "base_ang_vel_body": torch.zeros(count, 3),
            "contact_geom_ids": torch.full((count, 3, 2), -1),
            "contact_forces": torch.zeros(count, 3, 6),
            "foot_ground_contact": torch.zeros(
                count,
                2,
                dtype=torch.bool,
            ),
            "foot_contact_normal_force": torch.zeros(count, 2),
        }

    def render(self) -> np.ndarray:
        return np.zeros((4, 6, 3), dtype=np.uint8)

    def close(self) -> None:
        self.closed = True


def _component() -> Component:
    return Component(None, None, None, None, None, None)


def _configure(
    tmp_path: Path,
    runtime_context,
    floor_prim_paths: tuple[str, ...] | None = None,
    train_render_mode: str | None = None,
    terrain_geometry: TerrainGeometry | None = None,
) -> tuple[IsaacSimSimulator, FakeIsaacBackend]:
    model_path = tmp_path / "robot.urdf"
    model_path.write_text("<robot name='test'/>", encoding="utf-8")
    backend: FakeIsaacBackend | None = None

    def factory(context) -> FakeIsaacBackend:
        nonlocal backend
        backend = FakeIsaacBackend(context)
        return backend

    simulator = IsaacSimSimulator(runtime_context, backend_factory=factory)
    simulator.config_update(
        component=_component(),
        num_envs=2,
        model_path=model_path,
        sim_dt=0.002,
        frame_skip=10,
        render_mode="rgb_array",
        train_render_mode=train_render_mode,
        floor_prim_paths=floor_prim_paths,
        terrain_geometry=terrain_geometry,
    )
    assert backend is not None
    return simulator, backend


def test_terrain_geometry_is_delivered_to_isaac_backend(tmp_path, runtime_context):
    geometry = TerrainGeometry((4., 4.), (21, 21), .2)
    simulator, backend = _configure(tmp_path, runtime_context, terrain_geometry=geometry)
    try:
        assert backend.configure_arguments["terrain_geometry"] == geometry
        simulator.config_update(component=_component(), num_envs=2, terrain_geometry=geometry)
        assert simulator._require_backend() is backend
    finally:
        simulator.close()


def test_isaac_state_manager_configuration_can_change_without_restarting_backend(
    tmp_path, runtime_context,
):
    simulator, backend = _configure(tmp_path, runtime_context)
    try:
        initial_manager = simulator.simulator_state_manager
        assert not simulator.model_context.state_term_output_shapes
        simulator.config_update(
            component=_component(),
            simulator_state_manager_config={"terms": {"foot_terrain_scan": {
                "layers": 0, "mount_names": ["right", "left"], "reference_height": .5,
                "timing": {"sample_dt": .002},
            }}},
        )
        enabled_manager = simulator.simulator_state_manager
        assert enabled_manager is not initial_manager
        assert simulator.model_context.state_term_output_shapes["foot_terrain_scan"]["foot_terrain_scan_heights"] == (2, 1)
        simulator.config_update(component=_component(), num_envs=2)
        assert simulator.simulator_state_manager is enabled_manager
        previous_scan = enabled_manager.terms["foot_terrain_scan"]
        batches = enabled_manager.physics_batches(2)
        assert next(batches) == 1
        simulator.config_update(component=_component(), simulator_state_manager_config={})
        with pytest.raises(RuntimeError, match="state manager is closed"):
            next(batches)
        with pytest.raises(RuntimeError, match="foot terrain scan is closed"):
            previous_scan.capture_frame()
        assert not simulator.model_context.state_term_output_shapes
        assert not simulator.get_state().term_values
        assert simulator._require_backend() is backend and not backend.closed
    finally:
        simulator.close()


def test_isaac_cleans_up_candidate_if_old_state_manager_cannot_close(
    tmp_path, runtime_context, monkeypatch,
):
    from envs.simulators.state.terms.foot_terrain_scan import FootTerrainScan

    simulator, backend = _configure(tmp_path, runtime_context)
    old_manager = simulator.simulator_state_manager
    close_old_manager = old_manager.close
    close_scan = FootTerrainScan.close
    calls = []

    def fail_old_manager_close():
        close_old_manager()
        calls.append("old manager")
        raise RuntimeError("old state manager cleanup failed")

    def close_candidate_scan(scan):
        assert not backend.closed
        close_scan(scan)
        calls.append("candidate scan")

    monkeypatch.setattr(old_manager, "close", fail_old_manager_close)
    monkeypatch.setattr(FootTerrainScan, "close", close_candidate_scan)
    try:
        with pytest.raises(RuntimeError, match="old state manager cleanup failed"):
            simulator.config_update(
                component=_component(),
                simulator_state_manager_config={"terms": {"foot_terrain_scan": {
                    "layers": 0, "mount_names": ["right", "left"], "reference_height": .5,
                }}},
            )
        assert calls == ["old manager", "candidate scan"]
        assert backend.closed
        assert not hasattr(simulator, "simulator_state_manager")
        with pytest.raises(RuntimeError, match="backend has not been configured"):
            simulator.get_state()
    finally:
        simulator.close()


def test_isaac_checks_ground_ray_requirement_before_starting_backend(runtime_context):
    def unexpected_backend(context):
        pytest.fail("An incompatible ground configuration must fail before startup.")

    simulator = IsaacSimSimulator(runtime_context, backend_factory=unexpected_backend)
    with pytest.raises(ValueError, match="ground ray queries.*default ground plane"):
        simulator.config_update(
            component=_component(),
            floor_prim_paths=("/World/CustomFloor",),
            simulator_state_manager_config={"terms": {"foot_terrain_scan": {}}},
        )


def test_isaac_sim_is_registered_without_importing_optional_runtime() -> None:
    assert SIM_TYPE_MAP["isaac_sim"] is IsaacSimSimulator


@pytest.mark.parametrize('env_ids', [None, torch.tensor([1,0]), torch.empty(0,dtype=torch.long)])
def test_isaac_ground_state_is_owned_by_backend(tmp_path, runtime_context, monkeypatch, env_ids):
    simulator, backend = _configure(tmp_path, runtime_context)
    values = backend.get_state()
    values.update(
        base_ground_height=torch.tensor([.2,.7]),
        foot_ground_heights=torch.tensor([[.1,.3],[.6,.8]]),
        ground_valid=torch.tensor([True,False]),
        terrain_in_bounds=torch.tensor([False,True]),
    )
    # Exercise the runtime's selection path without starting an Isaac application.
    runtime = IsaacSimRuntime(runtime_context)
    monkeypatch.setattr(runtime, '_get_full_state', lambda env_ids: values)
    monkeypatch.setattr(backend, 'get_state', runtime.get_state)

    def unexpected_query(*args, **kwargs):
        raise AssertionError('The wrapper must not query or recompute ground state')

    monkeypatch.setattr(simulator, '_get_ground_state', unexpected_query)
    try:
        state = simulator.get_state(env_ids)
        for name, value in values.items():
            expected = value if env_ids is None else value[env_ids]
            torch.testing.assert_close(getattr(state,name), expected)
    finally:
        simulator.close()


def test_isaac_maps_named_leg_joints_to_qpos(tmp_path: Path, runtime_context) -> None:
    simulator, _ = _configure(tmp_path, runtime_context)
    simulator.leg_joint_names = ("FL_joint",)
    simulator._build_model_context()
    assert simulator.model_context.leg_joint_qpos_ids.tolist() == [8]
    simulator.leg_joint_names = ("missing_joint",)
    with pytest.raises(ValueError, match="Unknown actuated leg joint"):
        simulator._build_model_context()


def test_isaac_playback_mode_does_not_create_training_camera(
    tmp_path: Path, runtime_context
) -> None:
    simulator, backend = _configure(tmp_path, runtime_context)
    assert simulator.render_mode == "rgb_array"
    assert simulator.train_render_mode is None
    assert simulator.active_render_mode is None
    assert backend.configure_arguments["render_mode"] is None
    simulator.prepare_playback()
    assert backend.activated_mode == "rgb_array"
    assert simulator.active_render_mode == "rgb_array"
    simulator.terminate_playback()
    assert simulator.active_render_mode is None


def test_isaac_explicit_training_render_mode_controls_runtime(
    tmp_path: Path, runtime_context
) -> None:
    simulator, backend = _configure(
        tmp_path, runtime_context, train_render_mode="rgb_array"
    )
    assert simulator.render_mode == "rgb_array"
    assert simulator.train_render_mode == "rgb_array"
    assert backend.configure_arguments["render_mode"] == "rgb_array"
    simulator.prepare_playback()
    assert backend.activated_mode is None


def test_isaac_reconfiguration_rejects_backend_restart(
    tmp_path: Path, runtime_context
) -> None:
    simulator, original_backend = _configure(
        tmp_path, runtime_context, train_render_mode="rgb_array"
    )

    with pytest.raises(RuntimeError, match="not supported"):
        simulator.config_update(component=_component(), num_envs=3)

    assert simulator._backend is original_backend
    assert not original_backend.closed
    assert simulator.num_envs == 2
    assert simulator.render_mode == "rgb_array"
    assert simulator.train_render_mode == "rgb_array"


def test_isaac_playback_requires_render_mode_even_with_training_camera(
    tmp_path: Path, runtime_context
) -> None:
    simulator, backend = _configure(tmp_path, runtime_context)
    simulator.render_mode = None
    simulator.train_render_mode = "rgb_array"
    backend.render_mode = "rgb_array"
    assert simulator.has_playback_render_mode() is False
    simulator.prepare_playback()
    assert backend.activated_mode is None


def test_headless_isaac_rejects_human_playback() -> None:
    runtime = object.__new__(IsaacSimRuntime)
    runtime._playback_restore = None
    with pytest.raises(RuntimeError, match="separate non-headless process"):
        runtime.activate_playback("human")


def test_isaac_sim_parses_reset_state() -> None:
    reset_state = IsaacSimSimulator._parse_reset_state({
        "base_position": [0.0, 0.0, 0.27],
        "base_orientation": [1.0, 0.0, 0.0, 0.0],
        "joint_positions": {"FR_hip_joint": 0.1},
    })

    assert reset_state == IsaacSimResetState(
        base_position=(0.0, 0.0, 0.27),
        base_orientation=(1.0, 0.0, 0.0, 0.0),
        joint_positions={"FR_hip_joint": 0.1},
    )


def test_isaac_sim_rejects_unknown_reset_state_fields() -> None:
    with pytest.raises(ValueError, match="Unsupported reset state field"):
        IsaacSimSimulator._parse_reset_state({"unknown": 1.0})


def test_simulator_registry_does_not_eagerly_import_backends() -> None:
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; import envs.simulators.registry; "
                "assert 'envs.simulators.mujoco' not in sys.modules; "
                "assert 'envs.simulators.isaac_sim' not in sys.modules"
            ),
        ],
        cwd=Path(__file__).parents[1],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr


def test_isaac_sim_builds_framework_model_context(
    tmp_path: Path,
    runtime_context,
) -> None:
    simulator, backend = _configure(tmp_path, runtime_context)

    context = simulator.model_context
    assert context.nq == 9
    assert context.nv == 8
    assert context.nu == 2
    assert context.base_id == 0
    assert context.base_pos_qpos_ids.tolist() == [0, 1, 2]
    assert context.base_quat_qpos_ids.tolist() == [3, 4, 5, 6]
    assert context.joint_qpos_ids.tolist() == [7, 8]
    assert context.joint_qvel_ids.tolist() == [6, 7]
    assert context.geom_names == (
        "trunk",
        "FR_foot",
        "FL_foot",
        "GroundPlane",
    )
    assert context.foot_geom_ids.tolist() == [1, 2]
    assert context.floor_geom_ids.tolist() == [3]
    assert backend.configure_arguments["model_path"] == (
        tmp_path / "robot.urdf"
    ).resolve()
    assert backend.configure_arguments["floor_prim_paths"] == ()


def test_isaac_sim_forwards_reset_step_state_render_and_close(
    tmp_path: Path,
    runtime_context,
) -> None:
    simulator, backend = _configure(tmp_path, runtime_context)
    env_ids = torch.tensor((1,))
    action = torch.zeros(2, 2)

    simulator.reset(env_ids)
    simulator.step(action)
    state = simulator.get_state(env_ids)
    frame = simulator.render()
    simulator.close()

    assert backend.reset_ids is env_ids
    assert backend.step_action is action
    assert backend.step_frame_skip == 10
    assert state.qpos.shape == (1, 9)
    assert state.base_ground_height is None and state.foot_ground_heights is None
    assert state.ground_valid is None and state.terrain_in_bounds is None
    assert frame is not None
    assert frame.shape == (4, 6, 3)
    assert backend.closed


def test_isaac_sim_reuses_backend_when_stage_configuration_is_unchanged(
    tmp_path: Path,
    runtime_context,
) -> None:
    simulator, backend = _configure(tmp_path, runtime_context)

    simulator.config_update(
        component=_component(),
        num_envs=2,
    )

    assert simulator._backend is backend
    assert not backend.closed


def test_isaac_sim_rejects_environment_count_change(
    tmp_path: Path,
    runtime_context,
) -> None:
    simulator, original_backend = _configure(tmp_path, runtime_context)

    with pytest.raises(RuntimeError, match="not supported"):
        simulator.config_update(
            component=_component(),
            num_envs=3,
        )

    assert simulator._backend is original_backend
    assert not original_backend.closed
    assert simulator.num_envs == 2


def test_isaac_sim_builds_multiple_floor_geom_ids(
    tmp_path: Path,
    runtime_context,
) -> None:
    simulator, _ = _configure(
        tmp_path,
        runtime_context,
        floor_prim_paths=("/World/Floor", "/World/Ramp"),
    )

    assert simulator.model_context.geom_names[-2:] == ("Floor", "Ramp")
    assert simulator.model_context.floor_geom_ids.tolist() == [3, 4]
    assert simulator.model_context.geom_body_ids.tolist() == [0, 1, 2, -1, -1]


def test_isaac_sim_rejects_unsupported_model_formats(
    tmp_path: Path,
    runtime_context,
) -> None:
    model_path = tmp_path / "robot.sdf"
    model_path.write_text("<sdf/>", encoding="utf-8")
    simulator = IsaacSimSimulator(
        runtime_context,
        backend_factory=FakeIsaacBackend,
    )

    with pytest.raises(ValueError, match="requires a USD model"):
        simulator.config_update(
            component=_component(),
            num_envs=1,
            model_path=model_path,
            sim_dt=0.002,
            frame_skip=1,
        )


def test_isaac_sim_validates_action_shape(
    tmp_path: Path,
    runtime_context,
) -> None:
    simulator, _ = _configure(tmp_path, runtime_context)

    with pytest.raises(ValueError, match="Action must have shape"):
        simulator.step(torch.zeros(2, 3))


def test_close_failure_detaches_backend_before_scan_can_reuse_it(tmp_path, runtime_context, monkeypatch):
    simulator, backend = _configure(tmp_path, runtime_context)

    def failed_close():
        assert simulator._backend is None
        raise RuntimeError("cleanup failed")

    monkeypatch.setattr(backend, "close", failed_close)
    with pytest.raises(RuntimeError, match="cleanup failed"):
        simulator.close()
    for read in (simulator.get_scan_pose, simulator.get_state, simulator.render):
        with pytest.raises(RuntimeError, match="backend has not been configured"):
            read()
    simulator.terminate_playback()
    simulator.close()


def test_failed_scan_configuration_closes_new_backend(tmp_path, runtime_context, monkeypatch):
    backend = FakeIsaacBackend(runtime_context)
    simulator = IsaacSimSimulator(runtime_context, backend_factory=lambda _: backend)
    model = tmp_path / "robot.urdf"
    model.write_text("<robot name='test'/>", encoding="utf-8")

    def invalid_scan(_config):
        raise ValueError("invalid scan mount")

    monkeypatch.setattr(simulator, "_build_simulator_state_manager", invalid_scan)
    with pytest.raises(ValueError, match="invalid scan mount"):
        simulator.config_update(
            _component(), num_envs=2, model_path=model, sim_dt=.002, frame_skip=10,
        )
    assert backend.closed
    assert simulator._backend is None


def test_failed_friction_transition_detaches_isaac_backend(tmp_path, runtime_context, monkeypatch):
    simulator, backend = _configure(tmp_path, runtime_context)

    class BrokenFriction:
        def prepare_friction(self):
            raise RuntimeError("physics restart failed")

    monkeypatch.setattr(simulator, "_require_friction_backend", BrokenFriction)
    with pytest.raises(RuntimeError, match="physics restart failed"):
        simulator.config_update(_component(), friction_enabled=True)
    assert backend.closed
    assert simulator._backend is None


def test_invalid_scan_update_only_closes_isaac_if_friction_changed(tmp_path, runtime_context, monkeypatch):
    simulator, backend = _configure(tmp_path, runtime_context)
    old_manager = simulator.simulator_state_manager
    calls = []

    class Friction:
        def prepare_friction(self):
            calls.append("friction prepared")

    monkeypatch.setattr(simulator, "_require_friction_backend", Friction)
    invalid_scan = {"terms": {"foot_terrain_scan": {
        "layers": 0, "mount_names": ["right"], "reference_height": .5,
    }}}
    try:
        with pytest.raises(ValueError, match="one unique mount per foot"):
            simulator.config_update(_component(), simulator_state_manager_config=invalid_scan)
        assert simulator.simulator_state_manager is old_manager
        assert not backend.closed

        with pytest.raises(ValueError, match="one unique mount per foot"):
            simulator.config_update(
                _component(), friction_enabled=True, simulator_state_manager_config=invalid_scan,
            )
        assert calls == ["friction prepared"]
        assert backend.closed
        assert simulator._backend is None
    finally:
        simulator.close()


def test_interrupted_timed_scan_closes_partially_stepped_isaac_scene(tmp_path, runtime_context, monkeypatch):
    simulator, backend = _configure(tmp_path, runtime_context)
    simulator.config_update(
        component=_component(),
        simulator_state_manager_config={"terms": {"foot_terrain_scan": {
            "layers": 0, "mount_names": ["right", "left"], "reference_height": .5,
            "timing": {"sample_dt": .002},
        }}},
    )
    scan = simulator.simulator_state_manager.terms["foot_terrain_scan"]

    def fail_capture():
        raise RuntimeError("scan interrupted control step")

    def step_to_first_capture(action, frame_skip, *, batches):
        assert next(batches) < frame_skip
        next(batches)

    monkeypatch.setattr(scan, "capture_frame", fail_capture)
    monkeypatch.setattr(backend, "step", step_to_first_capture)
    control = torch.zeros(2, simulator.model_context.nu)

    with pytest.raises(ValueError, match="Action must have shape"):
        simulator.step(control[0])
    with pytest.raises(RuntimeError, match="scan interrupted control step"):
        simulator.step(control)
    assert backend.closed
    with pytest.raises(RuntimeError, match="backend has not been configured"):
        simulator.step(control)

from __future__ import annotations

import logging
import math
import signal
import sys
import threading
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any, cast

import pytest
import numpy as np
import torch

from envs.simulators.isaac_sim_runtime import IsaacSimRuntime
from envs.simulators.isaac_sim_terrain import IsaacSimTerrain
from envs.simulators.terrain import TerrainGeometry, TerrainPatch, TerrainRegionKey
from envs.simulators.isaac_sim_model import IsaacSimModelConverter
from envs.simulators import isaac_sim_runtime
from envs.simulators.isaac_sim_backend import IsaacSimResetState


pytestmark = pytest.mark.isaacsim


def test_default_reset_pose_owns_storage(runtime_context):
    runtime = IsaacSimRuntime(runtime_context)
    positions = torch.tensor([[0.0, 0.0, 0.4]])
    orientations = torch.tensor([[1.0, 0.0, 0.0, 0.0]])
    joints = torch.tensor([[0.2]])
    runtime._articulation = SimpleNamespace(
        get_world_poses=lambda: (positions, orientations),
        get_dof_positions=lambda: joints,
    )
    runtime.metadata = cast(Any, SimpleNamespace(dof_names=("joint",),
        joint_default_pos=torch.zeros(1), actuator_default_ctrl=torch.zeros(1)))
    runtime.reset_state = IsaacSimResetState(base_position=(0, 0, 0.3),
        joint_positions={"joint": 0.5})
    runtime._capture_default_state()
    assert positions[0, 2] == 0.4
    assert joints[0, 0] == 0.2
    positions.zero_()
    orientations.zero_()
    joints.zero_()
    torch.testing.assert_close(runtime._default_root_positions, torch.tensor([[0., 0., 0.3]]))
    torch.testing.assert_close(runtime._default_root_orientations, torch.tensor([[1., 0., 0., 0.]]))
    torch.testing.assert_close(runtime._default_joint_positions, torch.tensor([[0.5]]))


@pytest.fixture
def fake_carb_settings(monkeypatch):
    values: dict[str, bool] = {}
    settings = SimpleNamespace(
        get=lambda key: values.get(key, False),
        set_bool=lambda key, value: values.__setitem__(key, value),
    )
    carb_module = ModuleType("carb")
    settings_module = ModuleType("carb.settings")
    settings_module.get_settings = lambda: settings  # type: ignore[attr-defined]
    carb_module.settings = settings_module  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "carb", carb_module)
    monkeypatch.setitem(sys.modules, "carb.settings", settings_module)
    return values


class FakePrim:
    def __init__(
        self,
        path: str,
        *,
        articulation_root: bool = False,
        rigid_body: bool = False,
        collision: bool = False,
        descendants: tuple[FakePrim, ...] = (),
    ) -> None:
        self.path = path
        self.articulation_root = articulation_root
        self.rigid_body = rigid_body
        self.collision = collision
        self.descendants = descendants
        self.variant_sets = FakeVariantSets()

    def GetPath(self) -> str:
        return self.path

    def HasAPI(self, api: Any) -> bool:
        return (
            api is FakeUsdPhysics.ArticulationRootAPI
            and self.articulation_root
        ) or (
            api is FakeUsdPhysics.RigidBodyAPI
            and self.rigid_body
        ) or (
            api is FakeUsdPhysics.CollisionAPI
            and self.collision
        )

    def GetVariantSets(self) -> FakeVariantSets:
        return self.variant_sets


class FakeVariantSet:
    def __init__(self, names: tuple[str, ...]) -> None:
        self.names = names
        self.selection = ""

    def GetVariantNames(self) -> tuple[str, ...]:
        return self.names

    def SetVariantSelection(self, selection: str) -> bool:
        if selection not in self.names:
            return False
        self.selection = selection
        return True


class FakeVariantSets:
    def __init__(self) -> None:
        self.sets: dict[str, FakeVariantSet] = {}

    def HasVariantSet(self, name: str) -> bool:
        return name in self.sets

    def GetVariantSet(self, name: str) -> FakeVariantSet:
        return self.sets[name]


class FakeStage:
    def __init__(self, robot_prim: FakePrim) -> None:
        self.robot_prim = robot_prim

    def GetPrimAtPath(self, path: str) -> FakePrim:
        assert path == self.robot_prim.path
        return self.robot_prim


class FakeUsdPhysics:
    class ArticulationRootAPI:
        pass

    class RigidBodyAPI:
        pass

    class CollisionAPI:
        pass


class FakeUsd:
    @staticmethod
    def PrimRange(root: FakePrim) -> tuple[FakePrim, ...]:
        return (root, *root.descendants)


def _model_converter(
    package_path: str = "assets/robot_description",
) -> IsaacSimModelConverter:
    return IsaacSimModelConverter(
        ros_package_paths=({"robot_description": package_path},),
        merge_fixed_joints=False,
        allow_self_collision=False,
        joint_stiffness=100.0,
        joint_damping=2.0,
    )


def test_kit_log_bridge_forwards_selected_levels_without_recursion(
    monkeypatch,
) -> None:
    runtime = IsaacSimRuntime.__new__(IsaacSimRuntime)
    runtime._kit_log_levels = {2: logging.WARNING}
    runtime._kit_log_forwarding = threading.local()
    records: list[tuple[int, tuple[Any, ...]]] = []

    def capture(level: int, message: str, *args: Any) -> None:
        records.append((level, args))
        runtime._forward_kit_log("nested", 2, "", 0, "ignored")

    monkeypatch.setattr(isaac_sim_runtime.LOGGER, "log", capture)

    runtime._forward_kit_log("omni.physx", 1, "", 0, "info")
    runtime._forward_kit_log("omni.physx", 2, "", 0, "warning\n")

    assert records == [
        (logging.WARNING, ("omni.physx", "warning")),
    ]


@pytest.mark.parametrize(
    ("platform", "sdk_version", "expected"),
    [("win32", "6.1.0.0", True), ("win32", "6.2.0.0", False), ("linux", "6.1.0.0", False)],
)
def test_windows_shutdown_workaround_applies_only_to_isaac_61(
    monkeypatch,
    platform: str,
    sdk_version: str,
    expected: bool,
) -> None:
    monkeypatch.setattr(isaac_sim_runtime, "sys", SimpleNamespace(platform=platform))
    monkeypatch.setattr(isaac_sim_runtime, "version", lambda name: sdk_version)

    assert isaac_sim_runtime._requires_windows_shutdown_workaround() is expected


@pytest.mark.parametrize("windows_workaround", [False, True])
def test_start_application_disables_native_kit_console(
    monkeypatch,
    capsys,
    fake_carb_settings,
    tmp_path,
    windows_workaround: bool,
) -> None:
    launch_configs: list[dict[str, Any]] = []
    launch_options: list[dict[str, Any]] = []
    lifecycle: list[str] = []
    previous_sigint = signal.getsignal(signal.SIGINT)

    def kit_sigint_handler(signum, frame):
        pytest.fail("Kit unexpectedly handles SIGINT after startup")

    class FakeSimulationApp:
        def __init__(self, config: dict[str, Any], **options: Any) -> None:
            signal.signal(signal.SIGINT, kit_sigint_handler)
            lifecycle.append("application")
            print("native startup info")
            launch_configs.append(config)
            launch_options.append(options)

    simulation_app = ModuleType("isaacsim.simulation_app")
    simulation_app.SimulationApp = FakeSimulationApp  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "isaacsim.simulation_app", simulation_app)
    monkeypatch.setattr(isaac_sim_runtime.LOGGER, "info", lambda *args: None)
    monkeypatch.setattr(
        isaac_sim_runtime, "_requires_windows_shutdown_workaround", lambda: windows_workaround
    )
    monkeypatch.setenv("ISAAC_PATH", str(tmp_path))

    runtime = IsaacSimRuntime.__new__(IsaacSimRuntime)
    runtime.render_mode = None
    runtime._start_log_bridge = lambda: lifecycle.append("bridge")

    try:
        runtime._start_application()
        assert signal.getsignal(signal.SIGINT) == previous_sigint
    finally:
        if previous_sigint is not None:
            signal.signal(signal.SIGINT, previous_sigint)

    expected_extra_args = [
        "--/app/enableStdoutOutput=false",
        "--/app/python/logSysStdOutput=false",
        "--/log/enableStandardStreamOutput=false",
    ]
    expected_options = {}
    if windows_workaround:
        expected_extra_args.extend([
            "--/app/python/interceptSysStdOutput=false",
            "--ext-folder", str(tmp_path / "extscache"),
            "--ext-folder", str(tmp_path / "extsDeprecated"),
        ])
        experience = Path(isaac_sim_runtime.__file__).with_name("isaac_sim_windows.kit")
        assert experience.is_file()
        expected_options["experience"] = str(experience)
    assert launch_configs == [
        {
            "headless": True,
            "fast_shutdown": False,
            "extra_args": expected_extra_args,
        }
    ]
    assert launch_options == [expected_options]
    assert lifecycle == ["bridge", "application"]
    assert "native startup info" not in capsys.readouterr().out
    assert fake_carb_settings == {
        "/physics/fabricUpdateTransformations": False,
        "/physics/fabricUpdateVelocities": False,
    }


def test_rgb_application_disables_texture_streaming(
    monkeypatch,
    fake_carb_settings,
) -> None:
    launch_configs: list[dict[str, Any]] = []

    class FakeSimulationApp:
        def __init__(self, config: dict[str, Any]) -> None:
            launch_configs.append(config)

    simulation_app = ModuleType("isaacsim.simulation_app")
    simulation_app.SimulationApp = FakeSimulationApp  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "isaacsim.simulation_app", simulation_app)
    monkeypatch.setattr(isaac_sim_runtime.LOGGER, "info", lambda *args: None)
    monkeypatch.setattr(isaac_sim_runtime, "_requires_windows_shutdown_workaround", lambda: False)

    runtime = IsaacSimRuntime.__new__(IsaacSimRuntime)
    runtime.render_mode = "rgb_array"
    runtime._start_log_bridge = lambda: None

    runtime._start_application()

    assert (
        "--/rtx-transient/resourcemanager/"
        "texturestreaming/enabled=false"
    ) in launch_configs[0]["extra_args"]
    assert fake_carb_settings == {
        "/physics/fabricUpdateTransformations": True,
        "/physics/fabricUpdateVelocities": True,
    }


def test_start_application_stops_log_bridge_after_startup_failure(
    monkeypatch,
) -> None:
    lifecycle: list[str] = []

    class FailingSimulationApp:
        def __init__(self, config: dict[str, Any]) -> None:
            lifecycle.append("application")
            raise RuntimeError("startup failed")

    simulation_app = ModuleType("isaacsim.simulation_app")
    simulation_app.SimulationApp = FailingSimulationApp  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "isaacsim.simulation_app", simulation_app)
    monkeypatch.setattr(isaac_sim_runtime, "_requires_windows_shutdown_workaround", lambda: False)
    monkeypatch.setattr(isaac_sim_runtime.LOGGER, "info", lambda message: None)

    runtime = IsaacSimRuntime.__new__(IsaacSimRuntime)
    runtime.render_mode = None
    runtime._start_log_bridge = lambda: lifecycle.append("bridge")
    runtime._stop_log_bridge = lambda: lifecycle.append("stop")

    with pytest.raises(RuntimeError, match="startup failed"):
        runtime._start_application()

    assert runtime._kit_start_failed
    assert lifecycle == ["bridge", "application", "stop"]


def test_rgb_camera_does_not_use_kit_run_loop_frequency() -> None:
    camera_arguments: list[dict[str, Any]] = []

    class FakeCamera:
        def __init__(self, **kwargs: Any) -> None:
            camera_arguments.append(kwargs)

    runtime = IsaacSimRuntime.__new__(IsaacSimRuntime)
    runtime._requested_camera_prim_path = None
    runtime.camera_resolution = (640, 480)

    runtime._build_camera(FakeCamera)

    assert runtime.camera_prim_path == "/World/Camera"
    assert camera_arguments == [
        {
            "prim_path": "/World/Camera",
            "position": pytest.approx((2.5, 2.5, 1.8)),
            "resolution": (640, 480),
        }
    ]
    assert "frequency" not in camera_arguments[0]


def test_playback_cleanup_can_retry_after_camera_destroy_failure(
    fake_carb_settings,
) -> None:
    lifecycle: list[str] = []
    destroy_attempts = 0

    def destroy_camera() -> None:
        nonlocal destroy_attempts
        destroy_attempts += 1
        if destroy_attempts == 1:
            raise RuntimeError("camera destroy failed")
        lifecycle.append("camera.destroy")

    runtime = IsaacSimRuntime.__new__(IsaacSimRuntime)
    runtime.render_mode = "rgb_array"
    runtime._playback_restore = (None, False, False, False)
    runtime._camera = SimpleNamespace(destroy=destroy_camera)
    runtime._camera_env_index = 0
    runtime.camera_prim_path = "/World/Camera"
    runtime._app = SimpleNamespace(update=lambda: lifecycle.append("app.update"))
    runtime._world = SimpleNamespace(
        stage=SimpleNamespace(
            RemovePrim=lambda path: lifecycle.append(f"remove:{path}")
        )
    )

    with pytest.raises(RuntimeError, match="camera destroy failed"):
        runtime.terminate_playback()

    assert runtime._playback_restore is not None
    assert runtime._camera is not None
    assert runtime.render_mode is None
    assert fake_carb_settings == {
        "/physics/fabricUpdateTransformations": False,
        "/physics/fabricUpdateVelocities": False,
    }

    with pytest.raises(RuntimeError, match="cleanup is incomplete"):
        runtime.activate_playback("rgb_array")
    assert destroy_attempts == 1

    runtime.terminate_playback()

    assert runtime._playback_restore is None
    assert runtime._camera is None
    assert lifecycle == [
        "camera.destroy",
        "app.update",
        "remove:/World/Camera",
    ]


@pytest.mark.parametrize(
    "camera_frame",
    (None, np.asarray(None), np.empty((0,)), np.zeros((4, 6, 4), dtype=np.uint8)),
)
def test_render_skips_camera_warmup_frames(camera_frame: Any) -> None:
    render_calls: list[str] = []
    runtime = IsaacSimRuntime.__new__(IsaacSimRuntime)
    runtime.render_mode = "rgb_array"
    runtime._world = SimpleNamespace(
        render=lambda: render_calls.append("render")
    )
    runtime._camera = SimpleNamespace(get_rgba=lambda: camera_frame)

    assert runtime.render() is None
    assert render_calls == ["render"]


def test_render_returns_rgb_channels_after_camera_warmup() -> None:
    rgba = np.zeros((4, 6, 4), dtype=np.uint8)
    rgba[..., 3] = 255
    runtime = IsaacSimRuntime.__new__(IsaacSimRuntime)
    runtime.render_mode = "rgb_array"
    runtime._world = SimpleNamespace(render=lambda: None)
    runtime._camera = SimpleNamespace(get_rgba=lambda: rgba)

    frame = runtime.render()

    assert frame is not None
    assert frame.shape == (4, 6, 3)
    assert np.array_equal(frame, rgba[..., :3])


@pytest.mark.parametrize("env_index", [0, 1])
def test_camera_follows_selected_environment_robot(runtime_context, env_index) -> None:
    poses: list[dict[str, Any]] = []
    runtime = IsaacSimRuntime.__new__(IsaacSimRuntime)
    runtime.context = runtime_context
    runtime._camera_env_index = env_index
    assert runtime.playback_env_index == env_index
    runtime._articulation = SimpleNamespace(
        get_world_poses=lambda: (
            torch.tensor(((10.0, 10.0, 0.3), (1.0, 2.0, 0.3))),
            torch.zeros(2, 4),
        )
    )
    runtime._camera = SimpleNamespace(
        set_world_pose=lambda **kwargs: poses.append(kwargs)
    )

    runtime._update_camera_pose()

    assert len(poses) == 1
    np.testing.assert_allclose(
        poses[0]["position"],
        np.asarray((12.5, 7.5, 2.1) if env_index == 0 else (3.5, -0.5, 2.1)),
    )
    assert poses[0]["orientation"].shape == (4,)
    np.testing.assert_allclose(
        np.linalg.norm(poses[0]["orientation"]),
        1.0,
    )
    assert poses[0]["camera_axes"] == "world"


def test_close_releases_camera_before_world_and_application(monkeypatch, runtime_context) -> None:
    lifecycle: list[str] = []

    runtime = IsaacSimRuntime(runtime_context)
    runtime._windows_shutdown_workaround = True
    runtime.render_mode = "human"
    appwindow = ModuleType("omni.appwindow")
    appwindow.get_default_app_window = lambda: SimpleNamespace(  # type: ignore[attr-defined]
        shutdown=lambda: lifecycle.append("window.shutdown")
    )
    monkeypatch.setitem(sys.modules, "omni.appwindow", appwindow)
    monkeypatch.setattr(
        isaac_sim_runtime, "_keep_windows_kit_libraries_loaded", lambda: lifecycle.append("keep Kit DLLs loaded")
    )
    runtime._camera = SimpleNamespace(
        destroy=lambda: lifecycle.append("camera.destroy")
    )
    runtime._world = SimpleNamespace(
        stop=lambda: lifecycle.append("world.stop"),
        clear=lambda: lifecycle.append("world.clear"),
    )
    runtime._body_view = object()
    runtime._articulation = object()
    runtime._stop_log_bridge = lambda: lifecycle.append("bridge.stop")
    runtime._app = SimpleNamespace(
        update=lambda: lifecycle.append("application.update"),
        close=lambda **kwargs: lifecycle.append(
            f"application.close:{kwargs['wait_for_replicator']}"
        )
    )

    runtime.close()

    assert lifecycle == [
        "camera.destroy",
        "application.update",
        "world.stop",
        "world.clear",
        "bridge.stop",
        "window.shutdown",
        "keep Kit DLLs loaded",
        "application.close:False",
    ]
    assert runtime._camera is None
    assert runtime._body_view is None
    assert runtime._articulation is None
    assert runtime._world is None
    assert runtime._app is None
    assert runtime._closed


@pytest.mark.parametrize("error_type", [RuntimeError, KeyboardInterrupt])
def test_close_continues_after_resource_cleanup_failure(runtime_context, error_type) -> None:
    lifecycle: list[str] = []

    def fail_camera_destroy() -> None:
        lifecycle.append("camera.destroy")
        raise error_type("camera cleanup failed")

    runtime = IsaacSimRuntime(runtime_context)
    runtime._camera = SimpleNamespace(destroy=fail_camera_destroy)
    runtime._world = SimpleNamespace(
        stop=lambda: lifecycle.append("world.stop"),
        clear=lambda: lifecycle.append("world.clear"),
    )
    runtime._body_view = object()
    runtime._articulation = object()
    runtime._stop_log_bridge = lambda: lifecycle.append("bridge.stop")
    runtime._app = SimpleNamespace(
        update=lambda: lifecycle.append("application.update"),
        close=lambda **kwargs: lifecycle.append(
            f"application.close:{kwargs['wait_for_replicator']}"
        )
    )

    with pytest.raises(error_type, match="camera cleanup failed"):
        runtime.close()

    assert lifecycle == [
        "camera.destroy",
        "application.update",
        "world.stop",
        "world.clear",
        "bridge.stop",
        "application.close:False",
    ]
    assert runtime._closed


def test_model_conversion_uses_model_usd_directory(tmp_path) -> None:
    model_path = tmp_path / "assets" / "robots" / "go1.urdf"
    model_path.parent.mkdir(parents=True)
    model_path.write_text("<robot name='go1'/>", encoding="utf-8")

    output_directory = _model_converter()._asset_output_directory(model_path)

    assert output_directory == tmp_path / "assets" / "robots" / "USD"


def test_conversion_cache_is_portable_across_package_locations(
    tmp_path,
) -> None:
    model_path = tmp_path / "assets" / "robots" / "go1.urdf"
    model_path.parent.mkdir(parents=True)
    model_path.write_text("<robot name='go1'/>", encoding="utf-8")
    first = _model_converter("C:/first/robot_description")
    second = _model_converter("D:/second/robot_description")

    first_fingerprint = first._conversion_fingerprint(model_path, "urdf")
    second_fingerprint = second._conversion_fingerprint(model_path, "urdf")
    output_directory = first._asset_output_directory(model_path)
    output_path = output_directory / "go1" / "go1.usda"
    output_path.parent.mkdir(parents=True)
    output_path.write_text("#usda 1.0", encoding="utf-8")
    first._write_conversion_manifest(
        output_directory,
        output_path,
        first_fingerprint,
    )

    assert first_fingerprint == second_fingerprint
    assert second._cached_import_path(
        output_directory,
        second_fingerprint,
    ) == output_path


def test_selects_physx_variant_before_inspecting_robot() -> None:
    root = FakePrim("/World/envs/env_0/Robot")
    physics = FakeVariantSet(("mujoco", "none", "physics", "physx"))
    root.variant_sets.sets["Physics"] = physics

    IsaacSimRuntime._select_physx_variant(FakeStage(root), root.path)

    assert physics.selection == "physx"


def test_allows_assets_without_physics_variant_set() -> None:
    root = FakePrim("/World/envs/env_0/Robot")

    IsaacSimRuntime._select_physx_variant(FakeStage(root), root.path)


def test_rejects_physics_variant_set_without_physx() -> None:
    root = FakePrim("/World/envs/env_0/Robot")
    root.variant_sets.sets["Physics"] = FakeVariantSet(("none", "physics"))

    with pytest.raises(RuntimeError, match="without a PhysX variant"):
        IsaacSimRuntime._select_physx_variant(FakeStage(root), root.path)


def test_finds_nested_articulation_root_relative_to_model_prim() -> None:
    root = FakePrim(
        "/World/envs/env_0/Robot",
        descendants=(
            FakePrim(
                "/World/envs/env_0/Robot/trunk",
                articulation_root=True,
            ),
        ),
    )

    relative_path = IsaacSimRuntime._find_articulation_root_relative_path(
        FakeStage(root),
        root.path,
        FakeUsd,
        FakeUsdPhysics,
    )

    assert relative_path == "/trunk"


def test_accepts_model_prim_as_articulation_root() -> None:
    root = FakePrim(
        "/World/envs/env_0/Robot",
        articulation_root=True,
    )

    relative_path = IsaacSimRuntime._find_articulation_root_relative_path(
        FakeStage(root),
        root.path,
        FakeUsd,
        FakeUsdPhysics,
    )

    assert relative_path == ""


def test_finds_rigid_bodies_with_usd_prim_range() -> None:
    root = FakePrim(
        "/World/envs/env_0/Robot",
        descendants=(
            FakePrim("/World/envs/env_0/Robot/trunk", rigid_body=True),
            FakePrim("/World/envs/env_0/Robot/visual"),
            FakePrim("/World/envs/env_0/Robot/FR_foot", rigid_body=True),
        ),
    )

    paths = IsaacSimRuntime._rigid_body_relative_paths(
        FakeStage(root),
        root.path,
        FakeUsd,
        FakeUsdPhysics,
    )

    assert paths == ("/trunk", "/FR_foot")


def test_resolves_floor_container_to_collision_prim() -> None:
    floor = FakePrim(
        "/World/GroundPlane",
        descendants=(
            FakePrim(
                "/World/GroundPlane/CollisionPlane",
                collision=True,
            ),
        ),
    )

    collision_path = IsaacSimRuntime._find_floor_collision_prim_path(
        FakeStage(floor),
        floor.path,
        FakeUsd,
        FakeUsdPhysics,
    )

    assert collision_path == "/World/GroundPlane/CollisionPlane"


class FakeBodyView:
    def __init__(self, contact_forces: torch.Tensor) -> None:
        self.contact_forces = contact_forces

    def get_contact_force_matrix(
        self,
        *,
        dt: float,
    ) -> torch.Tensor:
        assert dt == 0.002
        return self.contact_forces


def test_precomputed_contact_layout_is_reused_for_state_queries(
    runtime_context,
) -> None:
    runtime = IsaacSimRuntime(runtime_context)
    runtime.num_envs = 2
    runtime.sim_dt = 0.002
    runtime.foot_contact_force_threshold = 15.0
    runtime._body_names = ("trunk", "foot")
    runtime._body_prim_paths = ("/trunk", "/foot")
    runtime.foot_body_prim_paths = ("/foot",)
    runtime.floor_prim_paths = ("/World/GroundPlane",)
    runtime._body_view = FakeBodyView(torch.tensor([
        [[0.0, 0.0, 0.0]],
        [[0.0, 0.0, 20.0]],
        [[0.0, 0.0, 5.0]],
        [[0.0, 0.0, 10.0]],
    ]))

    runtime._prepare_state_buffers()
    contact_ids, contact_forces, foot_contact, foot_contact_force = (
        runtime._contact_state()
    )

    assert runtime._indices(None) is runtime._all_env_indices
    assert contact_ids.tolist() == [
        [[-1, -1], [1, 2]],
        [[0, 2], [1, 2]],
    ]
    assert contact_forces[..., 0].tolist() == [
        [0.0, 20.0],
        [5.0, 10.0],
    ]
    assert foot_contact.tolist() == [[True], [False]]
    torch.testing.assert_close(
        foot_contact_force, torch.tensor([[20.0], [0.0]]),
    )


@pytest.mark.parametrize(
    ("descendants", "message"),
    [
        ((), "No articulation root"),
        (
            (
                FakePrim("/World/envs/env_0/Robot/first", articulation_root=True),
                FakePrim("/World/envs/env_0/Robot/second", articulation_root=True),
            ),
            "Expected one articulation root",
        ),
    ],
)
def test_rejects_ambiguous_articulation_roots(
    descendants: tuple[FakePrim, ...],
    message: str,
) -> None:
    root = FakePrim(
        "/World/envs/env_0/Robot",
        descendants=descendants,
    )

    with pytest.raises(RuntimeError, match=message):
        IsaacSimRuntime._find_articulation_root_relative_path(
            FakeStage(root),
            root.path,
            FakeUsd,
            FakeUsdPhysics,
        )


def test_shared_terrain_uses_world_position_across_a_tile_boundary(runtime_context):
    class Catalog:
        conditions = (("slope", 1.), ("rough", 1.))

        def patch(self, runtime_seed: int, key: TerrainRegionKey) -> TerrainPatch:
            height = 1. if key[0] == "slope" else -.5
            return TerrainPatch((-1., 0., 1.), (-1., 0., 1.), (
                (0., 0., 0.), (0., height, 0.), (0., 0., 0.),
            ))

    terrain = IsaacSimTerrain(
        TerrainGeometry((2., 2.), (3, 3), 1., catalog=Catalog()),
        num_envs=2, seed=0, layout=(1, (1, 1), 2.), device=runtime_context.device,
    )
    indices = torch.tensor([0, 1])
    terrain.select(indices, [("slope", 1., 0), ("rough", 1., 0)])
    xy = torch.tensor([[[-.25, .25], [0., .25], [1.75, .25], [3.9, 0.]]]).expand(2, -1, -1)
    torch.testing.assert_close(
        terrain.heights(xy), torch.tensor([[.25, 0., -.125, 0.]]).expand(2, -1),
    )
    state = terrain.ground_state(xy, indices)
    assert state["ground_valid"].tolist() == [True, True]
    assert state["terrain_in_bounds"].tolist() == [False, False]
    torch.testing.assert_close(terrain.heights(torch.tensor([[[4.1, 0.]]])), torch.tensor([[torch.nan]]), equal_nan=True)


def test_close_synchronizes_cuda_before_dropping_ray_meshes(monkeypatch, runtime_context):
    runtime = IsaacSimRuntime(runtime_context)
    events = []

    class SceneRays:
        device = torch.device("cuda:0")

        def __del__(self):
            events.append("meshes")

    runtime._scene_rays = cast(Any, SceneRays())
    runtime._world = SimpleNamespace(
        stop=lambda: events.append("stop"),
        clear=lambda: events.append("clear"),
    )

    def synchronize(device):
        assert device == torch.device("cuda:0")
        assert runtime._scene_rays is not None
        with pytest.raises(RuntimeError, match="runtime is closed"):
            runtime.get_scan_pose()
        events.append("synchronize")

    monkeypatch.setattr(torch.cuda, "synchronize", synchronize)
    runtime.close()
    runtime.close()
    assert events == ["synchronize", "meshes", "stop", "clear"]


@pytest.mark.parametrize("retry", [True, False])
def test_playback_cleanup_flushes_destroyed_camera_after_failed_kit_update(
    runtime_context, fake_carb_settings, retry,
):
    runtime = IsaacSimRuntime(runtime_context)
    runtime.render_mode = "rgb_array"
    runtime._playback_restore = (None, False, False, False)
    runtime._camera = SimpleNamespace(destroy=lambda: events.append("camera.destroy"))
    runtime.camera_prim_path = "/World/Camera"
    events = []

    def update():
        events.append("app.update")
        if events.count("app.update") == 1:
            raise RuntimeError("Kit update failed")

    runtime._app = SimpleNamespace(update=update, close=lambda **kwargs: events.append("app.close"))
    runtime._world = SimpleNamespace(
        stage=SimpleNamespace(RemovePrim=lambda path: events.append("remove")),
        stop=lambda: None,
        clear=lambda: None,
    )
    with pytest.raises(RuntimeError, match="Kit update failed"):
        runtime.terminate_playback()
    assert runtime._camera is None
    assert runtime.render_mode is None
    if retry:
        runtime.terminate_playback()
        final = "remove"
    else:
        runtime.close()
        final = "app.close"
    assert runtime._playback_restore is None
    assert events == ["camera.destroy", "app.update", "app.update", final]

@pytest.mark.parametrize("closed", [False, True])
def test_isaac_runtime_does_not_start_a_second_application(runtime_context, monkeypatch, closed):
    runtime = IsaacSimRuntime(runtime_context)
    if closed:
        runtime.close()
    else:
        runtime._app = object()
    monkeypatch.setattr(runtime, "_start_application", lambda: pytest.fail("started a second Kit app"))
    with pytest.raises(RuntimeError, match="configured once"):
        runtime.configure(
            num_envs=1, model_path=Path("test.usd"), ros_package_paths=(), sim_dt=.002,
            frame_skip=10, render_mode=None, env_spacing=2., robot_prim_path="/Robot",
            base_body_prim_path=None, foot_body_prim_paths=(), floor_prim_paths=(),
            foot_contact_force_threshold=15., camera_prim_path=None, camera_resolution=(640, 480),
            merge_fixed_joints=False, allow_self_collision=False, joint_stiffness=None,
            joint_damping=None, reset_state=IsaacSimResetState(),
        )


@pytest.mark.parametrize("close_failed", [False, True])
def test_kit_ownership_tracks_native_shutdown(runtime_context, monkeypatch, close_failed):
    monkeypatch.setattr(isaac_sim_runtime, "_kit_owner", None)
    owner = IsaacSimRuntime(runtime_context)
    contender = IsaacSimRuntime(runtime_context)
    successor = IsaacSimRuntime(runtime_context)
    owner._claim_kit()

    def close_application(*, wait_for_replicator):
        assert not wait_for_replicator
        with pytest.raises(RuntimeError, match="already owns Kit"):
            successor._claim_kit()
        if close_failed:
            raise RuntimeError("native shutdown failed")

    owner._app = SimpleNamespace(close=close_application)
    with pytest.raises(RuntimeError, match="already owns Kit"):
        contender._claim_kit()
    contender.close()
    with pytest.raises(RuntimeError, match="already owns Kit"):
        successor._claim_kit()

    if close_failed:
        with pytest.raises(RuntimeError, match="native shutdown failed"):
            owner.close()
        with pytest.raises(RuntimeError, match="already owns Kit"):
            successor._claim_kit()
    else:
        owner.close()
        successor._claim_kit()
    successor.close()


def test_failed_native_startup_retains_kit_ownership(runtime_context, monkeypatch):
    monkeypatch.setattr(isaac_sim_runtime, "_kit_owner", None)
    owner = IsaacSimRuntime(runtime_context)
    owner._claim_kit()
    owner._kit_start_failed = True
    owner.close()

    successor = IsaacSimRuntime(runtime_context)
    with pytest.raises(RuntimeError, match="already owns Kit"):
        successor._claim_kit()

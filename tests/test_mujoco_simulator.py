import mujoco
from mujoco import viewer
import pytest
import torch
import numpy as np
from contextlib import nullcontext
from pathlib import Path

from envs.simulators.mujoco import MujocoSimulator
from envs.simulators.mujoco_rays import MujocoRayQuery
from envs.simulators.state import SimulatorState
from utils import Component, load_yaml
from envs.simulators.terrain import TerrainGeometry


pytestmark = pytest.mark.mujoco


@pytest.mark.parametrize(
    "name",
    (
        "mujoco_unitree_go1_rgb_array.yaml",
        "isaac_sim_unitree_go1_headless.yaml",
        "isaac_sim_unitree_go1_rgb_array.yaml",
    ),
)
def test_go1_simulator_configs_select_thigh_and_calf_joints(name: str):
    config = load_yaml(Path(__file__).parents[1] / "configs" / "simulators" / name)
    assert set(config["leg_joint_names"]) == {
        f"{leg}_{part}_joint"
        for leg in ("FR", "FL", "RR", "RL")
        for part in ("thigh", "calf")
    }


def _configure_go1_simulator(
    runtime_context,
    *,
    num_envs: int = 1,
    reset_keyframe: str | None = None,
    frame_skip: int = 1,
    step_workers: int = 1,
) -> MujocoSimulator:
    model_path = (
        Path(__file__).parents[1]
        / "assets"
        / "unitree_go1"
        / "MJCF"
        / "go1.xml"
    )
    simulator = MujocoSimulator(runtime_context)
    simulator.config_update(
        component=Component(None, None, None, None, None, None),
        num_envs=num_envs,
        model_path=model_path,
        sim_dt=0.002,
        frame_skip=frame_skip,
        step_workers=step_workers,
        foot_geom_names=(),
        floor_geom_names=(),
        reset_keyframe=reset_keyframe,
    )
    return simulator


def test_scan_capture_uses_geometry_at_integrated_pose(runtime_context, monkeypatch):
    config = load_yaml(Path(__file__).parents[1] / "configs/simulators/mujoco_unitree_go1_rgb_array.yaml")
    config.update(frame_skip=5, render_mode=None, step_workers=1)
    config["simulator_state_manager_config"] = {
        "terms": {"foot_terrain_scan": {
            "mount_names": ["scan_rf", "scan_lf", "scan_rh", "scan_lh"],
            "reference_height": .27, "layers": 0, "timing": {"sample_dt": .004},
        }}
    }
    simulator = MujocoSimulator(runtime_context)
    simulator.config_update(component=Component(None, None, None, None, None, None), num_envs=1, **config)
    try:
        simulator.reset()
        model, data = simulator.models[0], simulator.datas[0]
        reference = mujoco.MjData(model)  # pyright: ignore[reportAttributeAccessIssue]
        data.qvel[0] = 1.
        read_pose = simulator.get_scan_pose
        capture_times = []

        def check_pose():
            pose = read_pose()
            reference.qpos[:] = data.qpos
            mujoco.mj_forward(model, reference)  # pyright: ignore[reportAttributeAccessIssue]
            np.testing.assert_allclose(data.geom_xpos, reference.geom_xpos, atol=1e-10)
            capture_times.append(data.time)
            return pose

        monkeypatch.setattr(simulator, "get_scan_pose", check_pose)
        simulator.step(torch.zeros(1, model.nu))
        assert capture_times == pytest.approx([.004, .008])
    finally:
        simulator.close()


def test_geom_world_velocities_match_native_queries(runtime_context):
    simulator = _configure_go1_simulator(runtime_context, num_envs=2)
    try:
        for row, (model, data) in enumerate(zip(simulator.models, simulator.datas)):
            data.qvel[:] = np.linspace(-1, 2, model.nv) * (row + 1)
            mujoco.mj_forward(model, data)  # pyright: ignore[reportAttributeAccessIssue]
        state = simulator.get_state(torch.tensor([1, 0]))
        for row, env_id in enumerate((1, 0)):
            model, data = simulator.models[env_id], simulator.datas[env_id]
            expected = np.empty((model.ngeom, 6))
            for geom_id in range(model.ngeom):
                mujoco.mj_objectVelocity(  # pyright: ignore[reportAttributeAccessIssue]
                    model, data, mujoco.mjtObj.mjOBJ_GEOM, geom_id, expected[geom_id], 0,  # pyright: ignore[reportAttributeAccessIssue]
                )
            np.testing.assert_allclose(state.geom_xvel[row].cpu().numpy(), expected, atol=1e-6)
    finally:
        simulator.close()


def test_mujoco_maps_named_leg_joints_to_qpos(runtime_context):
    simulator = _configure_go1_simulator(runtime_context)
    simulator.config_update(
        component=Component(None, None, None, None, None, None),
        leg_joint_names=("FR_thigh_joint", "FR_calf_joint"),
    )
    context = simulator.model_context
    assert context.leg_joint_qpos_ids.tolist() == [8, 9]
    with pytest.raises(ValueError, match="Unknown actuated leg joint"):
        simulator.config_update(
            component=Component(None, None, None, None, None, None),
            leg_joint_names=("missing_joint",),
        )


def test_mujoco_rejects_unsupported_render_mode(runtime_context):
    simulator = _configure_go1_simulator(runtime_context)

    try:
        with pytest.raises(ValueError, match="Unsupported render mode"):
            simulator.config_update(
                component=Component(None, None, None, None, None, None),
                render_mode="depth_array",
            )
    finally:
        simulator.close()


def test_invalid_terrain_geometry_is_rejected_before_model_load():
    with pytest.raises(ValueError, match="collision geometry"):
        TerrainGeometry((4, 4), (41, 41), -0.1)


def test_human_playback_switches_render_mode_temporarily(runtime_context, monkeypatch):
    simulator = _configure_go1_simulator(runtime_context)
    rendered: list[bool] = []
    monkeypatch.setattr(simulator, "_human_render", lambda: rendered.append(True))
    try:
        assert simulator.render_mode is None
        simulator.prepare_playback("human")
        simulator.render()
        assert rendered == [True]
        simulator.terminate_playback()
        assert simulator.render_mode is None
    finally:
        simulator.close()


@pytest.mark.parametrize("env_index", [0, 1])
def test_mujoco_viewer_tracks_base_without_changing_view(runtime_context, monkeypatch, env_index):
    monkeypatch.setattr(MujocoSimulator, "playback_env_index", property(lambda self: env_index))
    simulator = _configure_go1_simulator(runtime_context, num_envs=2)
    camera = mujoco.MjvCamera()  # pyright: ignore[reportAttributeAccessIssue]
    camera.azimuth = 35.0
    camera.elevation = -20.0
    camera.distance = 4.0

    class FakeViewer:
        cam = camera

        def lock(self):
            return nullcontext()

        def sync(self):
            pass

        def close(self):
            pass

    def launch(model, data):
        assert model is simulator.models[env_index]
        assert data is simulator.datas[env_index]
        return FakeViewer()

    monkeypatch.setattr(viewer, "launch_passive", launch)

    try:
        simulator._human_render()
        assert camera.type == mujoco.mjtCamera.mjCAMERA_TRACKING  # pyright: ignore[reportAttributeAccessIssue]
        assert camera.trackbodyid == simulator.model_context.base_id
        assert (camera.azimuth, camera.elevation, camera.distance) == (
            35.0, -20.0, 4.0,
        )
    finally:
        simulator.close()


@pytest.mark.parametrize("env_index", [0, 1])
def test_mujoco_recording_camera_follows_base(runtime_context, monkeypatch, env_index):
    monkeypatch.setattr(MujocoSimulator, "playback_env_index", property(lambda self: env_index))
    simulator = _configure_go1_simulator(runtime_context, num_envs=2)
    cameras = []

    class FakeRenderer:
        def __init__(self, model):
            assert model is simulator.models[env_index]
            self.model = model

        def update_scene(self, data, camera):
            assert data is simulator.datas[env_index]
            cameras.append(camera)

        def render(self):
            return np.zeros((1, 1, 3), dtype=np.uint8)

        def close(self):
            pass

    monkeypatch.setattr(mujoco, "Renderer", FakeRenderer)

    try:
        simulator._rgb_array_render()
        camera = cameras[0]
        assert camera.type == mujoco.mjtCamera.mjCAMERA_TRACKING  # pyright: ignore[reportAttributeAccessIssue]
        assert camera.trackbodyid == simulator.model_context.base_id

        model, data = simulator.models[env_index], simulator.datas[env_index]
        scene = mujoco.MjvScene(model, maxgeom=1000)  # pyright: ignore[reportAttributeAccessIssue]
        option = mujoco.MjvOption()  # pyright: ignore[reportAttributeAccessIssue]

        def camera_position():
            mujoco.mjv_updateScene(  # pyright: ignore[reportAttributeAccessIssue]
                model, data, option, None, camera,
                mujoco.mjtCatBit.mjCAT_ALL, scene,  # pyright: ignore[reportAttributeAccessIssue]
            )
            return scene.camera[0].pos.copy()

        before = camera_position()
        data.qpos[0] += 2.0
        mujoco.mj_forward(model, data)  # pyright: ignore[reportAttributeAccessIssue]
        after = camera_position()
        assert after[0] > before[0] + 1.5
    finally:
        simulator.close()


def test_mujoco_rejects_actuator_activation_states(runtime_context):
    model = mujoco.MjModel.from_xml_string( # pyright: ignore[reportAttributeAccessIssue]
        """
        <mujoco>
          <worldbody>
            <body name="base">
              <freejoint/>
              <geom type="sphere" size="0.1"/>
              <body name="link">
                <joint name="joint" type="hinge"/>
                <geom type="sphere" size="0.05"/>
              </body>
            </body>
          </worldbody>
          <actuator>
            <general joint="joint" dyntype="filter" dynprm="0.1"/>
          </actuator>
        </mujoco>
        """
    )
    simulator = MujocoSimulator(runtime_context)
    simulator.models = [model]

    with pytest.raises(
        NotImplementedError,
        match="actuator activation states are not supported",
    ):
        simulator._build_model_context()


def test_mujoco_builds_observation_indices_from_model(runtime_context):
    model_path = (
        Path(__file__).parents[1]
        / "assets"
        / "unitree_go1"
        / "MJCF"
        / "go1.xml"
    )
    simulator = MujocoSimulator(runtime_context)
    simulator.foot_geom_names = ("FR", "FL", "RR", "RL")
    simulator.floor_geom_names = ()
    simulator.models = [
        mujoco.MjModel.from_xml_path(str(model_path))   # pyright: ignore[reportAttributeAccessIssue]
    ]

    simulator._build_model_context()
    context = simulator.model_context

    assert context.base_id == context.body_names.index("trunk")
    assert context.base_pos_qpos_ids.tolist() == [0, 1, 2]
    assert context.base_quat_qpos_ids.tolist() == [3, 4, 5, 6]
    assert context.base_lin_vel_qvel_ids.tolist() == [0, 1, 2]
    assert context.base_ang_vel_qvel_ids.tolist() == [3, 4, 5]
    assert context.joint_qpos_ids.tolist() == list(range(7, 19))
    assert context.joint_qvel_ids.tolist() == list(range(6, 18))
    assert context.joint_default_pos.shape == (12,)
    assert context.foot_geom_ids.tolist() == [
        context.geom_names.index(name)
        for name in ("FR", "FL", "RR", "RL")
    ]
    assert "trunk" in context.body_names
    assert context.geom_names[context.geom_names.index("FR")] == "FR"


def test_mujoco_scene_exposes_ground_and_body_geom_mapping(runtime_context):
    model_path = (
        Path(__file__).parents[1]
        / "assets"
        / "unitree_go1"
        / "MJCF"
        / "scene.xml"
    )
    simulator = MujocoSimulator(runtime_context)
    simulator.foot_geom_names = ()
    simulator.floor_geom_names = ("floor",)
    simulator.models = [
        mujoco.MjModel.from_xml_path(str(model_path))  # pyright: ignore[reportAttributeAccessIssue]
    ]

    simulator._build_model_context()
    context = simulator.model_context

    floor_geom_id = context.geom_names.index("floor")
    floor_body_id = int(context.geom_body_ids[floor_geom_id])

    assert context.body_names[floor_body_id] == "world"
    assert "FR_thigh" in context.body_names


def test_mujoco_state_exposes_base_velocity_in_body_frame(runtime_context):
    model_path = (
        Path(__file__).parents[1]
        / "assets"
        / "unitree_go1"
        / "MJCF"
        / "go1.xml"
    )
    simulator = MujocoSimulator(runtime_context)
    simulator.config_update(
        component=Component(None, None, None, None, None, None),
        model_path=model_path,
        num_envs=1,
        sim_dt=.002,
        frame_skip=1,
        foot_geom_names=(),
        floor_geom_names=(),
    )
    mujoco.mj_forward(  # pyright: ignore[reportAttributeAccessIssue]
        simulator.models[0],
        simulator.datas[0],
    )

    state = simulator.get_state()

    assert isinstance(state, SimulatorState)

    assert state.base_lin_vel_body.shape == (1, 3)
    assert state.base_ang_vel_body.shape == (1, 3)
    assert state.foot_ground_contact.shape == (
        1,
        simulator.model_context.foot_geom_ids.numel(),
    )


@pytest.mark.parametrize('quaternion', [
    (1.,0.,0.,0.),
    (2**-.5,2**-.5,0.,0.),
    (2**-.5,0.,2**-.5,0.),
    (2**-.5,0.,0.,2**-.5),
    (.5,.5,.5,.5),
])
def test_free_joint_body_velocity_matches_native_mujoco_and_tracking(runtime_context, quaternion):
    from envs.tasks.utils import TaskContext
    from envs.tasks.managers.reward.terms.tracking import TrackAngularVelocityZL2Exp
    from envs.tasks.managers.observation.terms.tracking import TrackAngularVelocityZErrorIntegral

    simulator = _configure_go1_simulator(runtime_context, num_envs=2)
    try:
        for data in simulator.datas:
            data.qpos[3:7] = quaternion
            data.qvel[:6] = [1.2,-.7,.9,.2,-.4,1.]
            mujoco.mj_forward(simulator.models[0],data)  # pyright: ignore[reportAttributeAccessIssue]
        for env_ids in (None, torch.tensor([1,0]), torch.tensor([1])):
            state = simulator.get_state(env_ids)
            native = np.zeros(6)
            # XBODY uses the body frame/origin; BODY uses the inertial frame/COM.
            mujoco.mj_objectVelocity(simulator.models[0],simulator.datas[0],  # pyright: ignore[reportAttributeAccessIssue]
                mujoco.mjtObj.mjOBJ_XBODY,simulator.model_context.base_id,native,1)  # pyright: ignore[reportAttributeAccessIssue]
            count = state.qpos.shape[0]
            expected = torch.tensor(native, dtype=runtime_context.dtype)
            torch.testing.assert_close(state.base_ang_vel_body, expected[:3].expand(count,3))
            torch.testing.assert_close(state.base_lin_vel_body, expected[3:].expand(count,3))
            torch.testing.assert_close(state.base_ang_vel_body,
                torch.tensor([.2,-.4,1.]).expand(count,3))
            context = TaskContext(state=state,command={'ang_vel_z':torch.ones(count,1)},
                last_command={'ang_vel_z':torch.ones(count,1)},action=torch.zeros(count,simulator.model_context.nu),
                last_action=torch.zeros(count,simulator.model_context.nu),
                episode_step=torch.ones(count,dtype=torch.long),step_dt=.002)
            reward = TrackAngularVelocityZL2Exp(name="TrackAngularVelocityZL2Exp", context=runtime_context, num_envs=count)
            torch.testing.assert_close(reward.compute(context), torch.ones(count))
            observation = TrackAngularVelocityZErrorIntegral(name="TrackAngularVelocityZErrorIntegral", context=runtime_context,
                num_envs=count, model_context=simulator.model_context)
            torch.testing.assert_close(observation.compute(context), torch.zeros(count,1))
    finally:
        simulator.close()


def test_mujoco_foot_ground_contact_applies_force_threshold(
    runtime_context,
    model_context,
):
    simulator = MujocoSimulator(runtime_context)
    simulator.model_context = model_context
    simulator.foot_contact_force_threshold = 15.0
    contact_geom_ids = torch.tensor([[
        [3, 0],
        [3, 0],
        [0, 3],
        [1, 0],
    ]])
    contact_forces = torch.zeros(1, 4, 6)
    contact_forces[0, :, 0] = torch.tensor([14.9, 15.0, -20.0, 30.0])

    foot_contact_state = simulator._get_foot_contact_state(
        contact_geom_ids,
        contact_forces,
    )

    assert foot_contact_state["foot_ground_contact"].tolist() == [[True]]
    torch.testing.assert_close(
        foot_contact_state["foot_contact_normal_force"],
        torch.tensor([[35.0]]),
    )


def test_mujoco_foot_ground_contact_excludes_zero_force_at_zero_threshold(
    runtime_context,
    model_context,
):
    simulator = MujocoSimulator(runtime_context)
    simulator.model_context = model_context
    simulator.foot_contact_force_threshold = 0.0
    contact_geom_ids = torch.tensor([
        [[3, 0], [0, 3]],
        [[3, 0], [0, 3]],
    ])
    contact_forces = torch.zeros(2, 2, 6)
    contact_forces[0, 1, 0] = 2.0

    foot_contact_state = simulator._get_foot_contact_state(
        contact_geom_ids, contact_forces,
    )

    assert foot_contact_state["foot_ground_contact"].tolist() == [
        [True], [False],
    ]
    torch.testing.assert_close(
        foot_contact_state["foot_contact_normal_force"],
        torch.tensor([[2.0], [0.0]]),
    )


def test_mujoco_reset_uses_configured_keyframe(runtime_context):
    simulator = _configure_go1_simulator(
        runtime_context,
        reset_keyframe="home",
    )
    model = simulator.models[0]
    data = simulator.datas[0]
    keyframe_id = simulator.reset_keyframe_id

    data.qpos[:] = 0.0
    data.qvel[:] = 1.0
    data.ctrl[:] = 0.0
    data.time = 1.0
    simulator.reset()

    np.testing.assert_allclose(data.qpos, model.key_qpos[keyframe_id])
    np.testing.assert_allclose(data.qvel, model.key_qvel[keyframe_id])
    np.testing.assert_allclose(data.ctrl, model.key_ctrl[keyframe_id])
    assert data.time == pytest.approx(model.key_time[keyframe_id])
    np.testing.assert_allclose(
        simulator.model_context.joint_default_pos.cpu().numpy(),
        model.key_qpos[
            keyframe_id,
            simulator.model_context.joint_qpos_ids.cpu().numpy(),
        ],
    )


def test_mujoco_reset_only_changes_selected_environments(runtime_context):
    simulator = _configure_go1_simulator(
        runtime_context,
        num_envs=2,
        reset_keyframe="home",
    )
    untouched_qpos = simulator.datas[1].qpos.copy()
    simulator.datas[0].qpos[:] = 0.0
    simulator.datas[1].qpos[:] += 0.25
    modified_untouched_qpos = simulator.datas[1].qpos.copy()

    simulator.reset(torch.tensor([0]))

    np.testing.assert_allclose(
        simulator.datas[0].qpos,
        simulator.models[0].key_qpos[simulator.reset_keyframe_id],
    )
    np.testing.assert_allclose(
        simulator.datas[1].qpos,
        modified_untouched_qpos,
    )
    assert not np.allclose(untouched_qpos, modified_untouched_qpos)


def test_mujoco_reset_without_keyframe_uses_model_defaults(runtime_context):
    simulator = _configure_go1_simulator(runtime_context)
    model = simulator.models[0]
    data = simulator.datas[0]
    data.qpos[:] = 0.0
    data.qvel[:] = 1.0

    simulator.reset()

    assert simulator.reset_keyframe_id == -1
    np.testing.assert_allclose(data.qpos, model.qpos0)
    np.testing.assert_allclose(data.qvel, 0.0)


def test_mujoco_rejects_unknown_reset_keyframe(runtime_context):
    with pytest.raises(ValueError, match="Keyframe 'missing' was not found"):
        _configure_go1_simulator(
            runtime_context,
            reset_keyframe="missing",
        )


def test_mujoco_reconfiguration_does_not_reuse_stale_keyframe_id(
    runtime_context,
):
    simulator = _configure_go1_simulator(
        runtime_context,
        reset_keyframe="home",
    )
    model_path = simulator.model_path

    simulator.config_update(
        component=Component(None, None, None, None, None, None),
        model_path=model_path,
    )
    simulator.reset()

    assert simulator.reset_keyframe is None
    assert simulator.reset_keyframe_id == -1
    np.testing.assert_allclose(
        simulator.datas[0].qpos,
        simulator.models[0].qpos0,
    )


def test_mujoco_step_uses_native_nstep(runtime_context, monkeypatch):
    simulator = _configure_go1_simulator(
        runtime_context,
        num_envs=2,
        frame_skip=7,
    )
    calls = []

    def record_step(model, data, *, nstep):
        calls.append((model, data, nstep))

    monkeypatch.setattr(mujoco, "mj_step", record_step)

    try:
        simulator.step(torch.zeros(2, simulator.model_context.nu))
        assert calls == [
            (simulator.models[0], simulator.datas[0], 7),
            (simulator.models[1], simulator.datas[1], 7),
        ]
    finally:
        simulator.close()


def test_mujoco_step_reuses_persistent_executor(runtime_context):
    simulator = _configure_go1_simulator(
        runtime_context,
        num_envs=2,
        step_workers=2,
    )
    executor = simulator._step_executor

    try:
        action = torch.zeros(2, simulator.model_context.nu)
        simulator.step(action)
        simulator.step(action)
        assert simulator._step_executor is executor
    finally:
        simulator.close()

    assert executor is not None
    assert simulator._step_executor is None


def test_mujoco_rejects_invalid_step_workers(runtime_context):
    simulator = MujocoSimulator(runtime_context)

    with pytest.raises(ValueError, match="step_workers"):
        simulator.config_update(
            component=Component(None, None, None, None, None, None),
            step_workers=0,
        )


def test_mujoco_parallel_step_matches_serial_trajectory(runtime_context):
    serial = _configure_go1_simulator(
        runtime_context,
        num_envs=2,
        frame_skip=10,
    )
    parallel = _configure_go1_simulator(
        runtime_context,
        num_envs=2,
        frame_skip=10,
        step_workers=2,
    )

    try:
        serial.reset()
        parallel.reset()
        action = torch.linspace(
            -0.2,
            0.2,
            steps=2 * serial.model_context.nu,
        ).reshape(2, serial.model_context.nu)
        for _ in range(20):
            serial.step(action)
            parallel.step(action)

        for serial_data, parallel_data in zip(serial.datas, parallel.datas):
            np.testing.assert_array_equal(serial_data.qpos, parallel_data.qpos)
            np.testing.assert_array_equal(serial_data.qvel, parallel_data.qvel)
    finally:
        serial.close()
        parallel.close()


def test_mujoco_reuses_fixed_state_buffers(runtime_context):
    simulator = _configure_go1_simulator(runtime_context, num_envs=2)
    fixed_fields = (
        "qpos",
        "qvel",
        "qacc",
        "ctrl",
        "geom_xpos",
        "actuator_force",
        "base_lin_vel_body",
        "base_ang_vel_body",
        "geom_xvel",
    )

    try:
        simulator.reset()
        first = simulator.get_state()
        pointers = {
            name: getattr(first, name).data_ptr()
            for name in fixed_fields
        }
        second = simulator.get_state()

        assert {
            name: getattr(second, name).data_ptr()
            for name in fixed_fields
        } == pointers

        subset = simulator.get_state(torch.tensor([0]))
        assert all(
            getattr(subset, name).data_ptr() != pointers[name]
            for name in fixed_fields
        )
        assert all(
            getattr(subset, name).shape[0] == 1
            for name in fixed_fields
        )
        assert all(
            getattr(simulator._reset_state_numpy_buffers, name).shape[0] == 2
            for name in fixed_fields
        )

        larger_subset = simulator.get_state(torch.tensor([0, 1]))
        assert all(
            getattr(larger_subset, name).data_ptr()
            == getattr(subset, name).data_ptr()
            for name in fixed_fields
        )
        assert all(
            getattr(larger_subset, name).shape[0] == 2
            for name in fixed_fields
        )
    finally:
        simulator.close()

def test_native_floor_rays_filter_shared_groups_and_preserve_scene():
    xml = """<mujoco><worldbody>
        <geom name="floor" type="plane" size="0 0 .1" group="0"/>
        <geom name="step" type="box" size=".2 .2 .1" pos="1 0 .1" group="0" rgba="1 1 1 0"/>
        <geom name="decoy" type="sphere" size=".1" pos="0 0 .5" group="0"/>
    </worldbody></mujoco>"""
    model = mujoco.MjModel.from_xml_string(xml)  # pyright: ignore[reportAttributeAccessIssue]
    data = mujoco.MjData(model)  # pyright: ignore[reportAttributeAccessIssue]
    mujoco.mj_forward(model, data)  # pyright: ignore[reportAttributeAccessIssue]
    groups = model.geom_group.copy()
    query = MujocoRayQuery([model], [data], [0, 1], base_id=0)
    origins = torch.tensor([[[0., 0., 1.], [1., 0., 1.], [0., 0., -.1], [0., 0., 0.]]])
    directions = torch.tensor([[[[0., 0., -1.]], [[0., 0., -1.]], [[0., 0., 1.]], [[0., 0., -1.]]]])
    distance, ground = query(origins, directions, 1., None, include_ground=True, include_robot=False)
    torch.testing.assert_close(distance.flatten(), torch.tensor([1., .8, torch.nan, 0.]), equal_nan=True)
    assert ground.flatten().tolist() == [True, True, False, True]
    np.testing.assert_array_equal(model.geom_group, groups)


def test_scan_scene_releases_after_failed_rebuild_and_close(runtime_context):
    root = Path(__file__).parents[1]
    component = Component(None, None, None, None, None, None)
    go1 = load_yaml(root / "configs/simulators/mujoco_unitree_go1_rgb_array.yaml")
    anymal = load_yaml(root / "configs/simulators/mujoco_anymal_c_rgb_array.yaml")
    mounts = ("scan_rf", "scan_lf", "scan_rh", "scan_lh")
    simulator = MujocoSimulator(runtime_context)
    origins = torch.tensor([[[1., 0., 1.]]])
    directions = torch.tensor([[[[0., 0., -1.]]]])

    def configure(config, names):
        simulator.config_update(
            component, num_envs=1, **config,
            simulator_state_manager_config={"terms": {"foot_terrain_scan": {
                "mount_names": names, "reference_height": .5,
            }}},
        )

    def assert_inactive():
        assert simulator.models == simulator.datas == []
        assert not hasattr(simulator, "simulator_state_manager")
        for operation in (
            simulator.get_state, simulator.get_scan_pose, simulator.render, simulator.reset,
            lambda: simulator.query_ground_rays(origins, directions, 2., None),
        ):
            with pytest.raises(RuntimeError, match="no active scene"):
                operation()
        assert simulator._ray_query is None

    try:
        configure(go1, mounts)
        simulator.reset()
        previous_state = simulator.get_state().clone()
        previous_scan = simulator.simulator_state_manager.terms["foot_terrain_scan"]
        with pytest.raises(KeyError, match="invalid_mount"):
            configure(anymal, ("invalid_mount", *mounts[1:]))
        assert_inactive()
        configure(anymal, mounts)
        simulator.reset()
        with pytest.raises(RuntimeError, match="foot terrain scan is closed"):
            previous_scan.compute(previous_state, None)
        heights = simulator.get_state().foot_terrain_scan_heights
        assert heights is not None and heights.shape == (1, 4, 61)
        simulator.close()
        simulator.close()
        assert_inactive()
    finally:
        simulator.close()


@pytest.mark.parametrize("failing_resource", ["viewer", "state manager"])
def test_mujoco_close_releases_scene_even_if_cleanup_fails(runtime_context, monkeypatch, failing_resource):
    from types import SimpleNamespace

    simulator = _configure_go1_simulator(runtime_context)
    closed = []
    manager = simulator.simulator_state_manager
    close_manager = manager.close

    def close_viewer():
        assert simulator.models and simulator.datas
        with pytest.raises(RuntimeError, match="no active scene"):
            simulator.get_scan_pose()
        closed.append("viewer")
        if failing_resource == "viewer":
            raise RuntimeError("viewer close failed")

    def close_state_manager():
        assert simulator.models and simulator.datas
        close_manager()
        closed.append("state manager")
        if failing_resource == "state manager":
            raise RuntimeError("state manager close failed")

    monkeypatch.setattr(simulator, "viewer", SimpleNamespace(close=close_viewer))
    monkeypatch.setattr(simulator, "renderer", SimpleNamespace(close=lambda: closed.append("renderer")))
    monkeypatch.setattr(manager, "close", close_state_manager)
    with pytest.raises(RuntimeError, match=f"{failing_resource} close failed"):
        simulator.close()
    simulator.close()
    assert closed == ["viewer", "renderer", "state manager"]
    assert not simulator.models and not simulator.datas

def test_interrupted_timed_scan_closes_partially_stepped_mujoco_scene(runtime_context, monkeypatch):
    config = load_yaml(Path(__file__).parents[1] / "configs/simulators/mujoco_unitree_go1_rgb_array.yaml")
    simulator = MujocoSimulator(runtime_context)
    simulator.config_update(
        Component(None, None, None, None, None, None), num_envs=1, **config,
        simulator_state_manager_config={"terms": {"foot_terrain_scan": {
            "mount_names": ["scan_rf", "scan_lf", "scan_rh", "scan_lh"],
            "reference_height": .3,
            "timing": {"sample_dt": .004},
        }}},
    )
    try:
        control = torch.zeros(1, simulator.model_context.nu)
        scan = simulator.simulator_state_manager.terms["foot_terrain_scan"]
        data = simulator.datas[0]

        def fail_capture():
            assert 0 < data.time < simulator.control_dt
            raise RuntimeError("scan interrupted control step")

        with pytest.raises(ValueError, match="Action must have shape"):
            simulator.step(control[0])
        monkeypatch.setattr(scan, "capture_frame", fail_capture)
        with pytest.raises(RuntimeError, match="scan interrupted control step"):
            simulator.step(control)
        with pytest.raises(RuntimeError, match="no active scene"):
            simulator.step(control)
        assert not simulator.datas
    finally:
        simulator.close()

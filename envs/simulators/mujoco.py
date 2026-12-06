import os


if os.name == "nt":
    os.environ.setdefault("MUJOCO_GL", "wgl")


import mujoco
import torch
import numpy as np
from math import isfinite
from collections.abc import Mapping, Sequence
from mujoco import viewer
from dataclasses import dataclass, fields
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, nullcontext
from typing import Any, Generic, TypeVar
from copy import copy
from functools import partial

from .base import BaseSimulator
from .terrain import TerrainGeometry, TerrainPatch, TerrainSpawnGeometry
from .mujoco_rays import MujocoRayQuery
from .mujoco_models import compile_models
from .mujoco_terrain import MujocoTerrain
from .state import SimulatorState, SimulatorStateManager
from .utils import ModelContext
from utils import Component, RuntimeContext, update_attributes


BufferType = TypeVar("BufferType", np.ndarray, torch.Tensor)
_TERRAIN_NOT_PROVIDED = object()


@dataclass
class _MujocoResetSnapshot:
    env_ids_tuple: tuple[int, ...]
    models: tuple[Any, ...]
    datas: tuple[Any, ...]
    hfields: tuple[np.ndarray, ...]
    grids: tuple[np.ndarray, ...]
    platforms: tuple[tuple[tuple[float, float, float], ...], ...]


@dataclass
class _MujocoFrictionSnapshot:
    env_ids: tuple[int, ...]
    geom_ids: tuple[int, ...]
    models: tuple[Any, ...]
    coefficients: tuple[np.ndarray, ...]
    datas: tuple[Any, ...]


@dataclass
class MujocoFixedStateBuffers(Generic[BufferType]):
    qpos: BufferType
    qvel: BufferType
    qacc: BufferType
    ctrl: BufferType
    geom_xpos: BufferType
    actuator_force: BufferType
    base_lin_vel_body: BufferType
    base_ang_vel_body: BufferType
    geom_xvel: BufferType

    def iter_fields(self):
        return (
            (field.name, getattr(self, field.name))
            for field in fields(self)
        )


class MujocoSimulator(BaseSimulator):

    def __init__(
        self,
        context: RuntimeContext,
    ) -> None:

        super().__init__(context)

        self.num_envs: int
        self.model_path: Path
        self.sim_dt: float
        self.frame_skip: int
        self.playback_only_textures = False
        self.step_workers: int = 1
        self.foot_geom_names: tuple[str, ...]
        self.floor_geom_names: tuple[str, ...]
        self.leg_joint_names: tuple[str, ...] = ()
        self.foot_contact_force_threshold: float = self.FOOT_CONTACT_FORCE_THRESHOLD
        self.render_mode: str | None = None
        self.reset_keyframe: str | None = None
        self.reset_keyframe_id: int = -1
        self._terrain: MujocoTerrain | None = None
        self.terrain_geometry: TerrainGeometry | None = None
        self._terrain_render_dirty = False

        self.models: list[mujoco.MjModel] = []  # pyright: ignore[reportAttributeAccessIssue]
        self.datas: list[mujoco.MjData] = []    # pyright: ignore[reportAttributeAccessIssue]
        self.viewer = None
        self.renderer = None
        self._render_camera = None
        self._step_executor: ThreadPoolExecutor | None = None
        self._full_state_numpy_buffers: MujocoFixedStateBuffers[np.ndarray] | None = None
        self._full_state_tensor_buffers: MujocoFixedStateBuffers[torch.Tensor] | None = None
        self._reset_state_numpy_buffers: MujocoFixedStateBuffers[np.ndarray] | None = None
        self._reset_state_tensor_buffers: MujocoFixedStateBuffers[torch.Tensor] | None = None
        self._state_staging_tensors: dict[int, torch.Tensor] = {}
        self._playback_render_mode: str | None = None
        self._playback_render_mode_changed = False
        self._closing = False


    def config_update(
        self,
        component: Component,
        num_envs: int | None = None,
        model_path: Path | str | None = None,
        sim_dt: float | None = None,
        frame_skip: int | None = None,
        step_workers: int | None = None,
        render_mode: str | None = None,
        foot_geom_names: list[str] | tuple[str, ...] | None = None,
        floor_geom_names: list[str] | tuple[str, ...] | None = None,
        leg_joint_names: list[str] | tuple[str, ...] | None = None,
        foot_contact_force_threshold: float | None = None,
        reset_keyframe: str | None = None,
        terrain_geometry: TerrainGeometry | None | object = _TERRAIN_NOT_PROVIDED,
        friction_enabled: bool | None = None,  # Unused by MuJoCo. Accepted for task compatibility.
        simulator_state_manager_config: Mapping[str, object] | None = None,
        playback_only_textures: bool | None = None,
    ) -> None:

        if self._closing:
            raise RuntimeError("Cannot configure MuJoCo while its scene is closing.")
        state_manager_config = self._get_simulator_state_manager_config(
            simulator_state_manager_config,
            replace_config=model_path is not None or component.simulator is not None,
        )
        if terrain_geometry is _TERRAIN_NOT_PROVIDED:
            geometry = self.terrain_geometry if model_path is None else None
        elif terrain_geometry is None or isinstance(terrain_geometry, TerrainGeometry):
            geometry = terrain_geometry
        else:
            raise TypeError("terrain_geometry must be a TerrainGeometry or None.")

        if num_envs is not None and num_envs <= 0:
            raise ValueError("'num_envs' should be a int greater than 0.")
        if step_workers is not None and step_workers <= 0:
            raise ValueError("'step_workers' must be greater than 0.")
        if (foot_contact_force_threshold is not None and foot_contact_force_threshold < 0.0):
            raise ValueError("'foot_contact_force_threshold' must be non-negative.")
        if (playback_only_textures is not None and not isinstance(playback_only_textures, bool)):
            raise TypeError("playback_only_textures must be a bool.")
        if render_mode is not None and render_mode not in self.SUPPORTED_RENDER_MODES:
            raise ValueError(f"Unsupported render mode: {render_mode!r}.")

        # Native objects and state terms form one scene. A failed rebuild leaves
        # this simulator unconfigured, and a later config_update can retry.
        self.close()
        self.terrain_geometry = geometry

        update_attributes(
            self,
            num_envs=num_envs,
            model_path=None if model_path is None else Path(model_path),
            sim_dt=sim_dt,
            frame_skip=frame_skip,
            step_workers=step_workers,
            foot_contact_force_threshold=foot_contact_force_threshold,
            foot_geom_names=(tuple(foot_geom_names) if foot_geom_names is not None else None),
            floor_geom_names=(tuple(floor_geom_names) if floor_geom_names is not None else None),
            leg_joint_names=(tuple(leg_joint_names) if leg_joint_names is not None else None),
        )

        if playback_only_textures is not None:
            self.playback_only_textures = playback_only_textures
        elif model_path is not None:
            self.playback_only_textures = False

        # A simulator config that supplies a model path owns the complete reset
        # configuration. Incremental updates (for example, changing num_envs)
        # keep the previously selected keyframe.
        if model_path is not None:
            self.reset_keyframe = reset_keyframe
        elif reset_keyframe is not None:
            self.reset_keyframe = reset_keyframe

        if render_mode is not None:
            self.render_mode = render_mode

        with ExitStack() as cleanup:
            cleanup.callback(self.close)
            self._build_scene(state_manager_config)
            cleanup.pop_all()


    def _build_scene(
        self,
        state_manager_config: dict[str, Any],
    ) -> None:

        if self.step_workers > 1:
            self._step_executor = ThreadPoolExecutor(
                max_workers=min(self.step_workers, self.num_envs),
                thread_name_prefix="mujoco-step",
            )

        textured_env = (
            self.playback_env_index if self.playback_only_textures
            else None
        )
        if self.terrain_geometry is None:
            self._terrain = None
            if textured_env is None:
                self.models = [
                    mujoco.MjModel.from_xml_path(str(self.model_path))  # pyright: ignore[reportAttributeAccessIssue]
                    for _ in range(self.num_envs)
                ]
            else:
                spec = mujoco.MjSpec.from_file(str(self.model_path))  # pyright: ignore[reportAttributeAccessIssue]
                self.models = compile_models(spec, self.num_envs, textured_env)
        else:
            self._terrain = MujocoTerrain(
                self.terrain_geometry,
                self.num_envs,
            )
            self.models = self._terrain.build_models(
                self.model_path, self.floor_geom_names, textured_env,
            )
        self._friction_geom_ids: tuple[int, ...] = ()
        self._baseline_sliding_friction: tuple[np.ndarray, ...] = ()
        for model in self.models:
            model.opt.timestep = self.sim_dt

        self.datas = [
            mujoco.MjData(model)    # pyright: ignore[reportAttributeAccessIssue]
            for model in self.models
        ]
        self.reset_keyframe_id = -1
        if self.reset_keyframe is not None:
            reset_keyframe_id = mujoco.mj_name2id(  # pyright: ignore[reportAttributeAccessIssue]
                self.models[0],
                mujoco.mjtObj.mjOBJ_KEY,            # pyright: ignore[reportAttributeAccessIssue]
                self.reset_keyframe,
            )
            if reset_keyframe_id == -1:
                raise ValueError(
                    f"Keyframe '{self.reset_keyframe}' was not found."
                )
            self.reset_keyframe_id = reset_keyframe_id

        self._build_model_context()
        self._build_simulator_state_manager(state_manager_config)
        self._initialize_state_buffers()


    def get_scan_pose(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        self._require_scene()
        qpos = self._tensor(np.stack([data.qpos for data in self.datas]))
        foot_ids = self.model_context.foot_geom_ids.tolist()
        feet = self._tensor(np.stack([data.geom_xpos[foot_ids] for data in self.datas]))
        return (
            qpos[:, self.model_context.base_pos_qpos_ids],
            qpos[:, self.model_context.base_quat_qpos_ids],
            feet,
        )


    def resolve_scan_mounts(
        self,
        names: tuple[str, ...],
    ) -> tuple[torch.Tensor, torch.Tensor]:

        self._require_scene()
        model = self.models[0]
        positions, axes = [], []
        for name in names:
            site = model.site(name)
            if int(site.bodyid.item()) != self.model_context.base_id:
                raise ValueError(f"Scan mount {name!r} must belong to the base body.")
            rotation = np.empty(9)
            mujoco.mju_quat2Mat(rotation, site.quat)  # pyright: ignore[reportAttributeAccessIssue]
            positions.append(site.pos)
            axes.append(rotation.reshape(3, 3)[:, 2])

        def tensor(values):
            return torch.as_tensor(
                np.array(values), device=self.context.device, dtype=self.context.dtype
            )

        return tensor(positions), tensor(axes)


    def _get_ray_query(self) -> MujocoRayQuery:
        self._require_scene()
        if self._ray_query is None:
            self._ray_query = MujocoRayQuery(
                models=self.models,
                datas=self.datas,
                floor_ids=self.model_context.floor_geom_ids.tolist(),
                base_id=self.model_context.base_id,
            )
        return self._ray_query


    def query_surface_rays(
        self,
        origins: torch.Tensor,
        directions: torch.Tensor,
        max_distance: float,
        env_ids: torch.Tensor | None,
        *,
        include_robot: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:

        query = self._get_ray_query()
        return query(
            origins, directions, max_distance, env_ids,
            include_ground=True, include_robot=include_robot,
        )


    def query_ground_rays(
        self,
        origins: torch.Tensor,
        directions: torch.Tensor,
        max_distance: float,
        env_ids: torch.Tensor | None,
    ) -> torch.Tensor:

        query = self._get_ray_query()
        ground, _ = query(
            origins, directions, max_distance, env_ids,
            include_ground=True, include_robot=False,
        )
        return ground


    def query_robot_rays(
        self,
        origins: torch.Tensor,
        directions: torch.Tensor,
        max_distance: float,
        env_ids: torch.Tensor | None,
    ) -> torch.Tensor:

        query = self._get_ray_query()
        distances, _ = query(
            origins, directions, max_distance, env_ids,
            include_ground=False, include_robot=True,
        )
        return distances


    def _build_model_context(self) -> None:

        model = self.models[0]
        if model.na != 0:
            raise NotImplementedError(
                "MuJoCo actuator activation states are not supported; "
                f"expected model.na == 0, got {model.na}."
            )
        
        body_names = self._object_names(
            model,
            mujoco.mjtObj.mjOBJ_BODY,  # pyright: ignore[reportAttributeAccessIssue]
            model.nbody,
        )
        geom_names = self._object_names(
            model,
            mujoco.mjtObj.mjOBJ_GEOM,  # pyright: ignore[reportAttributeAccessIssue]
            model.ngeom,
        )
        base_id, base_qpos_adr, base_qvel_adr = (
            self._find_base_joint_info(model)
        )
        actuator_joint_ids = self._find_actuated_joint_ids(model)
        actuator_default_ctrl = (
            np.zeros(model.nu, dtype=model.qpos0.dtype)
            if self.reset_keyframe_id == -1
            else model.key_ctrl[self.reset_keyframe_id, :]
        )
        joint_qpos_ids = model.jnt_qposadr[actuator_joint_ids]
        actuator_joint_names = self._object_names(
            model, mujoco.mjtObj.mjOBJ_JOINT, model.njnt  # pyright: ignore[reportAttributeAccessIssue]
        )
        actuated_names = tuple(actuator_joint_names[int(i)] for i in actuator_joint_ids)
        missing_leg_names = set(self.leg_joint_names) - set(actuated_names)
        if missing_leg_names:
            raise ValueError(f"Unknown actuated leg joint(s): {sorted(missing_leg_names)}.")
        leg_joint_qpos_ids = joint_qpos_ids[
            [name in self.leg_joint_names for name in actuated_names]
        ]
        joint_default_pos = (
            model.qpos0[joint_qpos_ids]
            if self.reset_keyframe_id == -1
            else model.key_qpos[self.reset_keyframe_id, joint_qpos_ids]
        )
        joint_pos_limits = self._joint_pos_limits(
            model,
            actuator_joint_ids,
        )

        self.model_context = ModelContext(

            nq = model.nq,
            nv = model.nv,
            nu = model.nu,
            na = model.na,

            body_names=body_names,
            gravity=self._tensor(model.opt.gravity),

            # base_names=names(mujoco.mjtObj.mjOBJ_BODY, model.nbody),
            base_id=int(model.jnt_bodyid[base_id]),
            base_pos_qpos_ids=self._index_tensor(
                np.arange(base_qpos_adr, base_qpos_adr + 3)
            ),
            base_quat_qpos_ids=self._index_tensor(
                np.arange(base_qpos_adr + 3, base_qpos_adr + 7)
            ),
            base_lin_vel_qvel_ids=self._index_tensor(
                np.arange(base_qvel_adr, base_qvel_adr + 3)
            ),
            base_ang_vel_qvel_ids=self._index_tensor(
                np.arange(base_qvel_adr + 3, base_qvel_adr + 6)
            ),
            
            # joint_names=names(mujoco.mjtObj.mjOBJ_JOINT, model.njnt),
            joint_qpos_ids=self._index_tensor(joint_qpos_ids),
            joint_qvel_ids=self._index_tensor(
                model.jnt_dofadr[actuator_joint_ids]
            ),
            joint_default_pos=self._tensor(joint_default_pos),
            joint_pos_limits=self._tensor(joint_pos_limits),
            leg_joint_qpos_ids=self._index_tensor(leg_joint_qpos_ids),

            # actuator_names=names(mujoco.mjtObj.mjOBJ_ACTUATOR, model.nu),
            actuator_ctrl_range = self._tensor(model.actuator_ctrlrange),
            actuator_default_ctrl = self._tensor(actuator_default_ctrl),

            geom_names=geom_names,
            geom_body_ids=self._index_tensor(model.geom_bodyid),
            foot_geom_ids=self._geom_ids_by_name(
                geom_names,
                requested_names=self.foot_geom_names,
                default_suffix="foot",
            ),
            floor_geom_ids=self._geom_ids_by_name(
                geom_names,
                requested_names=(
                    self.floor_geom_names
                    if self._terrain is None
                    else (
                        self.floor_geom_names
                        + self._terrain.peripheral_geom_names
                        + self._terrain.platform_names
                    )
                ),
            ),
        )


    def _object_names(
        self,
        model,
        object_type,
        count: int,
    ) -> tuple[str | None, ...]:
        
        return tuple(
            mujoco.mj_id2name(model, object_type, index)  # pyright: ignore[reportAttributeAccessIssue]
            for index in range(count)
        )


    def _geom_ids_by_name(
        self,
        geom_names: tuple[str | None, ...],
        requested_names: tuple[str, ...],
        default_suffix: str | None = None,
    ) -> torch.Tensor:
        
        geom_name_to_id = {
            name: geom_id
            for geom_id, name in enumerate(geom_names)
            if name is not None
        }

        if requested_names:
            unknown_names = set(requested_names) - geom_name_to_id.keys()
            if unknown_names:
                raise ValueError(
                    f"Unknown geom name(s): {sorted(unknown_names)}."
                )
            ids = [geom_name_to_id[name] for name in requested_names]
        elif default_suffix is not None:
            ids = [
                geom_id
                for geom_id, name in enumerate(geom_names)
                if name is not None and name.lower().endswith(default_suffix)
            ]
        else:
            ids = []

        return self._index_tensor(np.asarray(ids, dtype=np.int64))


    def _find_base_joint_info(
        self,
        model,
    ) -> tuple[int, int, int]:
        
        free_joint_ids = np.flatnonzero(
            model.jnt_type == mujoco.mjtJoint.mjJNT_FREE    # pyright: ignore[reportAttributeAccessIssue]
        )
        if free_joint_ids.size != 1:
            raise ValueError(
                "The model must contain exactly one free joint to build "
                "base observations."
            )
        base_joint_id = int(free_joint_ids[0])
        base_qpos_adr = int(model.jnt_qposadr[base_joint_id])
        base_qvel_adr = int(model.jnt_dofadr[base_joint_id])

        return base_joint_id, base_qpos_adr, base_qvel_adr


    def _find_actuated_joint_ids(
        self,
        model,
    ) -> np.ndarray:
        
        joint_transmission_types = {
            int(mujoco.mjtTrn.mjTRN_JOINT),         # pyright: ignore[reportAttributeAccessIssue]
            int(mujoco.mjtTrn.mjTRN_JOINTINPARENT), # pyright: ignore[reportAttributeAccessIssue]
        }
        if any(
            int(transmission_type) not in joint_transmission_types
            for transmission_type in model.actuator_trntype
        ):
            raise ValueError(
                "Every actuator must use a joint transmission to build "
                "joint observations."
            )

        # explain the mapping between actuators and joints
        actuator_joint_ids = model.actuator_trnid[:, 0].astype(
            np.int64,
            copy=False,
        )
        if np.any(actuator_joint_ids < 0):
            raise ValueError(
                "Every actuator must reference a joint to build joint observations."
            )   # '-1' means that the actuator does not reference a joint correctly

        # check all actuated joints are hinge or slide joints, which are one-dimensional joints
        actuator_joint_types = model.jnt_type[actuator_joint_ids]
        scalar_joint_types = {
            int(mujoco.mjtJoint.mjJNT_HINGE),   # pyright: ignore[reportAttributeAccessIssue]
            int(mujoco.mjtJoint.mjJNT_SLIDE),   # pyright: ignore[reportAttributeAccessIssue]
        }
        if any(
            int(joint_type) not in scalar_joint_types
            for joint_type in actuator_joint_types
        ):
            raise ValueError(
                "Actuated joints must be hinge or slide joints to build "
                "one-dimensional joint observations."
            )

        return actuator_joint_ids


    def _joint_pos_limits(
        self,
        model,
        actuator_joint_ids: np.ndarray,
    ) -> np.ndarray:
        
        joint_pos_limits = model.jnt_range[actuator_joint_ids].copy()
        unlimited_joints = ~model.jnt_limited[actuator_joint_ids].astype(bool)
        joint_pos_limits[unlimited_joints, 0] = -np.inf
        joint_pos_limits[unlimited_joints, 1] = np.inf

        return joint_pos_limits


    def _viewer_lock(self, env_id: int):
        if self.viewer is not None and env_id == self.playback_env_index:
            return self.viewer.lock()
        return nullcontext()


    def prepare_friction(self) -> None:
        self._require_scene()
        if self._baseline_sliding_friction:
            return
        floor_geom_ids = self.model_context.floor_geom_ids.tolist()
        foot_geom_ids = self.model_context.foot_geom_ids.tolist()
        if not floor_geom_ids or not foot_geom_ids:
            raise ValueError(
                "Friction randomization requires floor and foot geoms."
            )

        geom_ids = tuple(sorted(set(floor_geom_ids) | set(foot_geom_ids)))
        model = self.models[self.playback_env_index]
        if model.opt.enableflags & mujoco.mjtEnableBit.mjENBL_OVERRIDE:  # pyright: ignore[reportAttributeAccessIssue]
            raise ValueError(
                "MuJoCo contact override replaces geom friction."
            )
        if (
            np.isin(model.pair_geom1, geom_ids).any()
            or np.isin(model.pair_geom2, geom_ids).any()
        ):
            raise ValueError(
                "MuJoCo explicit contact pairs involving floor "
                "or foot geoms override geom friction."
            )
        self._friction_geom_ids = geom_ids
        self._baseline_sliding_friction = tuple(
            model.geom_friction[geom_ids, 0] for model in self.models
        )


    def capture_friction(
        self,
        env_ids: Sequence[int],
    ) -> object:

        self._require_scene()
        geom_ids = self._friction_geom_ids
        models = tuple(self.models[env_id] for env_id in env_ids)
        return _MujocoFrictionSnapshot(
            env_ids=tuple(env_ids),
            geom_ids=geom_ids,
            models=models,
            coefficients=tuple(
                model.geom_friction[geom_ids, 0]
                for model in models
            ),
            datas=tuple(copy(self.datas[env_id]) for env_id in env_ids),
        )


    def apply_friction(
        self,
        env_ids: Sequence[int],
        factors: Sequence[float],
    ) -> None:

        self._require_scene()
        if (
            len(env_ids) != len(factors)
            or any(not isfinite(factor) or factor < 0 for factor in factors)
        ):
            raise ValueError("Invalid sliding friction factors.")
        with np.errstate(over="ignore"):
            coefficients = [
                self._baseline_sliding_friction[env_id] * factor
                for env_id, factor in zip(env_ids, factors)
            ]
        if any(not np.isfinite(values).all() for values in coefficients):
            raise ValueError("Scaled sliding friction coefficients must be finite.")
        for env_id, values in zip(env_ids, coefficients):
            with self._viewer_lock(env_id):
                self.models[env_id].geom_friction[self._friction_geom_ids, 0] = values


    def restore_friction(
        self,
        snapshot: object,
    ) -> None:

        self._require_scene()
        if not isinstance(snapshot, _MujocoFrictionSnapshot):
            raise TypeError("Invalid MuJoCo friction snapshot.")
        if any(
            self.models[i] is not model
            for i, model in zip(snapshot.env_ids, snapshot.models)
        ):
            raise ValueError(
                "Friction snapshot belongs to a different model configuration."
            )
        for env_id, model, coefficients, data in zip(
            snapshot.env_ids, snapshot.models, snapshot.coefficients, snapshot.datas
        ):
            with self._viewer_lock(env_id):
                model.geom_friction[snapshot.geom_ids, 0] = coefficients
                mujoco.mj_copyData(self.datas[env_id], model, data)  # pyright: ignore[reportAttributeAccessIssue]


    def reset(
        self,
        env_ids: torch.Tensor | None = None,
    ) -> None:
        env_ids_list = self._validated_env_ids(env_ids)
        for env_id in env_ids_list:
            model = self.models[env_id]
            data = self.datas[env_id]
            with self._viewer_lock(env_id):
                if self.reset_keyframe_id == -1:
                    mujoco.mj_resetData(model, data)  # pyright: ignore[reportAttributeAccessIssue]
                else:
                    mujoco.mj_resetDataKeyframe(model, data, self.reset_keyframe_id)  # pyright: ignore[reportAttributeAccessIssue]
                mujoco.mj_forward(model, data)  # pyright: ignore[reportAttributeAccessIssue]

        self.simulator_state_manager.reset(env_ids)


    def apply_terrain(
        self,
        env_ids_tensor: torch.Tensor,
        patches: Sequence[TerrainPatch],
    ) -> None:

        if self._terrain is None:
            self._require_scene()
            raise ValueError("Configure terrain collision geometry before applying patches.")
        env_ids_list = self._validated_env_ids(env_ids_tensor)
        if len(env_ids_list) != len(patches):
            raise ValueError("Terrain patches must match the selected environments.")

        # Validate every supplied grid before changing any model or render state.
        for patch in patches:
            self._terrain.validate_patch(patch)
        old_heights = [self.models[env_id].hfield_data.copy() for env_id in env_ids_list]
        old_platforms = [self._terrain.platforms[i] for i in env_ids_list]
        old_grids = self._terrain.grids[env_ids_list]

        try:
            for env_id, patch in zip(env_ids_list, patches):
                with self._viewer_lock(env_id):
                    self._terrain.grids[env_id] = self._terrain.install(self.models[env_id], patch)
                    self._set_platforms(env_id, patch.extra_platform)
            self._terrain_changed(env_ids_list)

        except BaseException as error:
            try:
                for env_id, heights, grid, platforms in zip(
                    env_ids_list, old_heights, old_grids, old_platforms
                ):
                    with self._viewer_lock(env_id):
                        self.models[env_id].hfield_data[:] = heights
                        self._set_platforms(env_id, platforms)
                        self._terrain.grids[env_id] = grid
                self._terrain_changed(env_ids_list)
            except BaseException as rollback_error:
                raise BaseExceptionGroup(
                    "Terrain application and local rollback failed",
                    [error, rollback_error]
                ) from error
            raise


    def _set_platforms(
        self,
        env_id: int,
        platforms: tuple[tuple[float, float, float], ...],
    ) -> None:
        assert self._terrain is not None
        if self._terrain.platform_names:
            self._terrain.set_platforms(self.models[env_id], platforms)
            self._terrain.platforms[env_id] = platforms
            mujoco.mj_forward(self.models[env_id], self.datas[env_id])  # pyright: ignore[reportAttributeAccessIssue]


    def _terrain_changed(
        self,
        env_ids_list: Sequence[int],
    ) -> None:
        if self.playback_env_index in env_ids_list:
            self._terrain_render_dirty = True
            if self.viewer is not None and self._terrain is not None:
                self.viewer.update_hfield(self._terrain.hfield_id)


    def capture_reset_state(
        self,
        env_ids_tensor: torch.Tensor,
    ) -> object:
        env_ids_tuple = tuple(self._validated_env_ids(env_ids_tensor))
        return _MujocoResetSnapshot(
            env_ids_tuple=env_ids_tuple,
            models=tuple(self.models[env_id] for env_id in env_ids_tuple),
            datas=tuple(copy(self.datas[env_id]) for env_id in env_ids_tuple),
            hfields=tuple(self.models[env_id].hfield_data.copy() for env_id in env_ids_tuple),
            platforms=(
                () if self._terrain is None
                else tuple(self._terrain.platforms[i] for i in env_ids_tuple)
            ),
            grids=(
                () if self._terrain is None
                else tuple(self._terrain.grids[env_id].copy() for env_id in env_ids_tuple)
            ),
        )


    def restore_reset_state(self, state: object) -> None:

        self._require_scene()
        if not isinstance(state, _MujocoResetSnapshot):
            raise TypeError("Invalid MuJoCo reset snapshot.")
        if any(
            env_id >= self.num_envs
            or self.models[env_id] is not model
            for env_id, model in zip(state.env_ids_tuple, state.models)
        ):
            raise ValueError("Reset snapshot belongs to a different model configuration.")

        for index, (env_id, model, data, heights) in enumerate(
            zip(state.env_ids_tuple, state.models, state.datas, state.hfields)
        ):
            with self._viewer_lock(env_id):
                if self._terrain is not None:
                    self._set_platforms(env_id, state.platforms[index])
                model.hfield_data[:] = heights
                mujoco.mj_copyData(self.datas[env_id], model, data)  # pyright: ignore[reportAttributeAccessIssue]
            if self._terrain is not None:
                self._terrain.grids[env_id] = state.grids[index]
        if self._terrain is not None:
            self._terrain_changed(state.env_ids_tuple)


    def get_terrain_spawn_geometry(self) -> TerrainSpawnGeometry:

        self._require_scene()
        if self._terrain is None:
            raise ValueError("Terrain collision geometry is not configured.")
        model = self.models[0]
        data = mujoco.MjData(model)  # pyright: ignore[reportAttributeAccessIssue]
        if self.reset_keyframe_id < 0:
            mujoco.mj_resetData(model, data)  # pyright: ignore[reportAttributeAccessIssue]
        else:
            mujoco.mj_resetDataKeyframe(    # pyright: ignore[reportAttributeAccessIssue]
                model,
                data,
                self.reset_keyframe_id
            )
        mujoco.mj_forward(model, data)  # pyright: ignore[reportAttributeAccessIssue]

        robot_ids = np.flatnonzero((model.geom_bodyid != 0)
                                  & ((model.geom_contype != 0) | (model.geom_conaffinity != 0)))
        if robot_ids.size == 0:
            raise ValueError("Reset bounds require at least one robot collision shape.")

        rotations = data.geom_xmat[robot_ids].reshape(-1, 3, 3)
        boxes = model.geom_aabb[robot_ids]
        centres = data.geom_xpos[robot_ids] + np.einsum("nij,nj->ni", rotations, boxes[:, :3])
        radii = np.einsum("nij,nj->ni", np.abs(rotations), boxes[:, 3:])
        base_adr = self._find_base_joint_info(model)[1]
        base = data.qpos[base_adr:base_adr + 3]
        lower, upper = (centres - radii).min(axis=0) - base, (centres + radii).max(axis=0) - base
        return TerrainSpawnGeometry(
            tuple(self._terrain.origin.tolist()),
            tuple(base.tolist()),
            tuple(lower.tolist()),
            tuple(upper.tolist())
        )


    def set_root_positions(
        self,
        env_ids_tensor: torch.Tensor,
        positions: torch.Tensor,
    ) -> None:

        env_ids_list = self._validated_env_ids(env_ids_tensor)
        if (
            positions.shape != (len(env_ids_list), 3)
            or not positions.is_floating_point()
            or not torch.isfinite(positions).all()
        ):
            raise ValueError(
                "Root positions must be finite floating-point data with shape [env, 3]."
            )

        values = positions.detach().cpu().double().numpy()
        base_adr = self._find_base_joint_info(self.models[0])[1]
        for env_id, position in zip(env_ids_list, values):
            with self._viewer_lock(env_id):
                self.datas[env_id].qpos[base_adr:base_adr + 3] = position
                mujoco.mj_forward(  # pyright: ignore[reportAttributeAccessIssue]
                    self.models[env_id],
                    self.datas[env_id]
                )


    def _validated_env_ids(
        self,
        env_ids: torch.Tensor | None,
    ) -> list[int]:

        self._require_scene()
        if env_ids is None:
            return list(range(self.num_envs))
        if env_ids.ndim != 1 or env_ids.dtype != torch.long:
            raise ValueError("Environment IDs must be a one-dimensional long tensor.")
        env_ids_list = env_ids.tolist()
        if (
            len(set(env_ids_list)) != len(env_ids_list)
            or any(env_id < 0 or env_id >= self.num_envs for env_id in env_ids_list)
        ):
            raise ValueError("Environment IDs must be unique and in range.")
        return env_ids_list


    def get_ground_bounds(
        self,
        env_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor] | None:

        if self._terrain is None:
            self._require_scene()
            return None
        env_ids_list = self._validated_env_ids(env_ids)
        origin = self._tensor(self._terrain.origin[:2])
        half_size = self._tensor(self._terrain.geometry.patch_size) / 2
        return (
            (origin - half_size).expand(len(env_ids_list), 2),
            (origin + half_size).expand(len(env_ids_list), 2),
        )


    def get_ground_heights(
        self,
        xy: torch.Tensor,
        env_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:

        env_ids_list = self._validated_env_ids(env_ids)
        if xy.ndim != 3 or xy.shape[-1] != 2 or xy.shape[0] != len(env_ids_list):
            raise ValueError("Ground query rows must match environments with shape [env, sample, 2].")
        if not xy.is_floating_point() or not torch.isfinite(xy).all():
            raise ValueError("Ground queries must contain finite floating-point coordinates.")

        if self._terrain is None:
            return super().get_ground_heights(xy, env_ids)
        points = xy.detach().cpu().double().numpy()
        result = self._terrain.heights(env_ids_list, points)
        return torch.as_tensor(result, dtype=xy.dtype, device=xy.device)


    def step(
        self,
        action: torch.Tensor,
    ) -> None:
        
        self._require_scene()

        expected_shape = (self.num_envs, self.model_context.nu)
        if tuple(action.shape) != expected_shape:
            raise ValueError(
                f"Action must have shape {expected_shape}, got {tuple(action.shape)}."
            )
        action_np = action.detach().cpu().numpy()

        try:
            for env_id, data in enumerate(self.datas):
                data.ctrl[:] = action_np[env_id]

            for steps in self.simulator_state_manager.physics_batches(self.frame_skip):
                step_model = partial(self._step_model, steps=steps)
                if self._step_executor is None:
                    for model, data in zip(self.models, self.datas):
                        step_model(model, data)
                else:
                    tuple(self._step_executor.map(step_model, self.models, self.datas))
        except BaseException:
            self.close()
            raise


    def _step_model(
        self,
        model: mujoco.MjModel,  # pyright: ignore[reportAttributeAccessIssue]
        data: mujoco.MjData,  # pyright: ignore[reportAttributeAccessIssue]
        steps: int,
    ) -> None:
        mujoco.mj_step(model, data, nstep=steps)  # pyright: ignore[reportAttributeAccessIssue]
        if self.simulator_state_manager.terms:
            # mj_step integrates qpos after evaluating the world geometry used by scans.
            mujoco.mj_kinematics(model, data)  # pyright: ignore[reportAttributeAccessIssue]


    def render(self) -> np.ndarray | None:

        self._require_scene()
        if self.render_mode is None:
            return None
        if self.render_mode == "human":
            return self._human_render()
        if self.render_mode == "rgb_array":
            return self._rgb_array_render()
        raise RuntimeError(f"Invalid configured render mode: {self.render_mode!r}.")


    def prepare_playback(
        self,
        render_mode: str | None = None
    ) -> None:

        self._require_scene()
        if render_mode is None:
            return
        if render_mode not in self.SUPPORTED_RENDER_MODES:
            raise ValueError(f"Unsupported render mode: {render_mode!r}.")

        self._playback_render_mode = self.render_mode
        self._playback_render_mode_changed = True
        self.render_mode = render_mode


    def terminate_playback(self) -> None:
        if self._playback_render_mode_changed:
            self.render_mode = self._playback_render_mode
            self._playback_render_mode = None
            self._playback_render_mode_changed = False


    def is_playback_open(self) -> bool:
        return self.viewer is None or bool(self.viewer.is_running())


    def _human_render(self) -> None:

        if self.viewer is None:
            self.viewer = viewer.launch_passive(
                self.models[self.playback_env_index],
                self.datas[self.playback_env_index],
            )
            with self.viewer.lock():
                self.viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING  # pyright: ignore[reportAttributeAccessIssue]
                self.viewer.cam.trackbodyid = self.model_context.base_id
        self.viewer.sync()


    def _rgb_array_render(self) -> np.ndarray:
        
        if self.renderer is None:
            self.renderer = mujoco.Renderer(
                self.models[self.playback_env_index],
            )
            self._render_camera = mujoco.MjvCamera()  # pyright: ignore[reportAttributeAccessIssue]
            mujoco.mjv_defaultFreeCamera(  # pyright: ignore[reportAttributeAccessIssue]
                self.models[self.playback_env_index], self._render_camera
            )
            self._render_camera.type = mujoco.mjtCamera.mjCAMERA_TRACKING  # pyright: ignore[reportAttributeAccessIssue]
            self._render_camera.trackbodyid = self.model_context.base_id
            self._terrain_render_dirty = False

        if self._terrain_render_dirty:
            # MuJoCo 3.11 Renderer has no public heightfield-upload method.
            if self.renderer._gl_context is not None:
                self.renderer._gl_context.make_current()
            assert self._terrain is not None
            mujoco.mjr_uploadHField(    # pyright: ignore[reportAttributeAccessIssue]
                self.models[self.playback_env_index],
                self.renderer._mjr_context,
                self._terrain.hfield_id,
            )
            self._terrain_render_dirty = False

        self.renderer.update_scene(self.datas[self.playback_env_index], camera=self._render_camera)
        return self.renderer.render()


    def close(self) -> None:

        if self._closing:
            return
        self._closing = True

        self._ray_query = None
        self._terrain_render_dirty = False
        viewer, self.viewer = self.viewer, None
        renderer, self.renderer = self.renderer, None
        self._render_camera = None
        with ExitStack() as cleanup:
            cleanup.callback(setattr, self, "_closing", False)
            cleanup.callback(self._release_scene)
            cleanup.callback(self._release_simulator_state_manager)
            if renderer is not None:
                cleanup.callback(renderer.close)
            if viewer is not None:
                cleanup.callback(viewer.close)
            self._shutdown_step_executor()
            self.terminate_playback()


    def _release_scene(self) -> None:
        self.datas = []
        self.models = []
        self._terrain = None
        self._friction_geom_ids = ()
        self._baseline_sliding_friction = ()
        self._full_state_numpy_buffers = None
        self._full_state_tensor_buffers = None
        self._reset_state_numpy_buffers = None
        self._reset_state_tensor_buffers = None
        self._state_staging_tensors.clear()
        if hasattr(self, "model_context"):
            del self.model_context


    def _require_scene(self) -> None:
        if self._closing or not self.models or not self.datas:
            raise RuntimeError(
                "MuJoCo simulator has no active scene. Configure it before use."
            )


    def _shutdown_step_executor(self) -> None:

        executor, self._step_executor = self._step_executor, None
        if executor is not None:
            executor.shutdown(wait=True)


    def get_state(
        self,
        env_ids: torch.Tensor | None = None,
    ) -> SimulatorState:
        """Return views of the reusable full-state or reset-state buffers.

        Full and selected-environment reads use separate storage, so an
        auto-reset read does not overwrite the terminal full-state view from
        the same environment step. A later read of the same kind reuses and
        updates its buffer; clone any state that must be retained beyond it.
        """

        self._require_scene()
        if env_ids is None:
            datas = self.datas
            models = self.models
            numpy_buffers = self._full_state_numpy_buffers
            tensor_buffers = self._full_state_tensor_buffers
        else:
            env_ids_list = env_ids.detach().cpu().tolist()
            datas = [
                self.datas[env_id]
                for env_id in env_ids_list
            ]
            models = [
                self.models[env_id]
                for env_id in env_ids_list
            ]
            numpy_buffers = self._reset_state_numpy_buffers
            tensor_buffers = self._reset_state_tensor_buffers

        if numpy_buffers is None or tensor_buffers is None:
            self._initialize_state_buffers()
            if env_ids is None:
                numpy_buffers = self._full_state_numpy_buffers
                tensor_buffers = self._full_state_tensor_buffers
            else:
                numpy_buffers = self._reset_state_numpy_buffers
                tensor_buffers = self._reset_state_tensor_buffers

        basic_state = self._get_basic_state(
            datas,
            numpy_buffers,
            tensor_buffers,
        )
        base_velocity_state = self._get_base_velocity_state(
            datas,
            numpy_buffers,
            tensor_buffers,
        )
        geom_xvel = self._get_geom_xvel(
            models,
            datas,
            numpy_buffers,
            tensor_buffers,
        )
        (
            contact_geom_ids,
            contact_forces
        ) = self._get_contact_state(models, datas)
        foot_contact_state = self._get_foot_contact_state(
            contact_geom_ids,
            contact_forces,
        )

        ground_state = self._get_ground_state(
            qpos=basic_state["qpos"],
            geom_xpos=basic_state["geom_xpos"],
            env_ids=env_ids,
        )
        state_fields = dict(
            **ground_state,
            **basic_state,
            **base_velocity_state,
            **foot_contact_state,
            contact_geom_ids=contact_geom_ids,
            contact_forces=contact_forces,
            geom_xvel=geom_xvel,
        )
        return self.simulator_state_manager.assemble(env_ids, **state_fields)


    def _initialize_state_buffers(self) -> None:

        self._state_staging_tensors.clear()
        (
            self._full_state_numpy_buffers,
            self._full_state_tensor_buffers,
        ) = self._create_state_buffers()
        (
            self._reset_state_numpy_buffers,
            self._reset_state_tensor_buffers,
        ) = self._create_state_buffers()


    def _create_state_buffers(
        self,
    ) -> tuple[
        MujocoFixedStateBuffers[np.ndarray],
        MujocoFixedStateBuffers[torch.Tensor],
    ]:

        model = self.models[0]
        buffer_capacity = len(self.models)
        shapes = {
            "qpos": (buffer_capacity, model.nq),
            "qvel": (buffer_capacity, model.nv),
            "qacc": (buffer_capacity, model.nv),
            "ctrl": (buffer_capacity, model.nu),
            "geom_xpos": (buffer_capacity, model.ngeom, 3),
            "actuator_force": (buffer_capacity, model.nu),
            "base_lin_vel_body": (buffer_capacity, 3),
            "base_ang_vel_body": (buffer_capacity, 3),
            "geom_xvel": (buffer_capacity, model.ngeom, 6),
        }
        numpy_buffers = MujocoFixedStateBuffers(**{
            name: np.empty(shape, dtype=np.float64)
            for name, shape in shapes.items()
        })
        staging_tensors = {
            name: torch.from_numpy(values)
            for name, values in numpy_buffers.iter_fields()
        }
        tensor_buffers = MujocoFixedStateBuffers(**{
            name: (
                staging_tensors[name]
                if (
                    self.context.device.type == "cpu"
                    and self.context.dtype == torch.float64
                )
                else torch.empty(
                    values.shape,
                    dtype=self.context.dtype,
                    device=self.context.device,
                )
            )
            for name, values in numpy_buffers.iter_fields()
        })
        self._state_staging_tensors.update({
            id(values): staging_tensors[name]
            for name, values in numpy_buffers.iter_fields()
        })
        return numpy_buffers, tensor_buffers


    def _publish_state_fields(
        self,
        names: tuple[str, ...],
        numpy_buffers: MujocoFixedStateBuffers[np.ndarray],
        tensor_buffers: MujocoFixedStateBuffers[torch.Tensor],
        batch_size: int,
    ) -> dict[str, torch.Tensor]:

        for name in names:
            numpy_buffer = getattr(numpy_buffers, name)
            tensor_buffer = getattr(tensor_buffers, name)
            if tensor_buffer.data_ptr() != numpy_buffer.ctypes.data:
                tensor_buffer[:batch_size].copy_(
                    self._state_staging_tensors[
                        id(numpy_buffer)
                    ][:batch_size]
                )
        return {
            name: getattr(tensor_buffers, name)[:batch_size]
            for name in names
        }

    def _get_foot_contact_state(
        self,
        contact_geom_ids: torch.Tensor,
        contact_forces: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        
        geom1 = contact_geom_ids[..., 0].unsqueeze(-1)
        geom2 = contact_geom_ids[..., 1].unsqueeze(-1)
        foot_ids = self.model_context.foot_geom_ids.view(1, 1, -1)
        floor_ids = self.model_context.floor_geom_ids
        foot_ground_pair = (
            ((geom1 == foot_ids) & torch.isin(geom2, floor_ids))
            | ((geom2 == foot_ids) & torch.isin(geom1, floor_ids))
        )
        normal_force = contact_forces[..., 0].abs().unsqueeze(-1)
        if self._terrain is not None:
            # Heightfields split support across triangle contacts. Thresholding
            # each triangle separately can mark a supported foot as airborne.
            normal_force = (normal_force * foot_ground_pair).sum(dim=1, keepdim=True)
            foot_ground_pair = foot_ground_pair.any(dim=1, keepdim=True)
        forceful_contact = (
            (normal_force > 0.0)
            & (normal_force >= self.foot_contact_force_threshold)
        )
        valid_contact = foot_ground_pair & forceful_contact
        foot_ground_contact = valid_contact.any(dim=1)
        foot_contact_normal_force = (normal_force * valid_contact).sum(dim=1)

        return {
            "foot_ground_contact": foot_ground_contact,
            "foot_contact_normal_force": foot_contact_normal_force,
        }


    def _get_basic_state(
        self,
        datas,
        numpy_buffers: MujocoFixedStateBuffers[np.ndarray] | None = None,
        tensor_buffers: MujocoFixedStateBuffers[torch.Tensor] | None = None,
    ) -> dict[str, torch.Tensor]:

        if numpy_buffers is None or tensor_buffers is None:
            if (
                self._reset_state_numpy_buffers is None
                or self._reset_state_tensor_buffers is None
            ):
                self._initialize_state_buffers()
            numpy_buffers = self._reset_state_numpy_buffers
            tensor_buffers = self._reset_state_tensor_buffers
        assert numpy_buffers is not None
        assert tensor_buffers is not None

        names = (
            "qpos",
            "qvel",
            "qacc",
            "ctrl",
            "geom_xpos",
            "actuator_force",
        )
        for row, data in enumerate(datas):
            for name in names:
                np.copyto(
                    getattr(numpy_buffers, name)[row],
                    getattr(data, name),
                )

        return self._publish_state_fields(
            names,
            numpy_buffers,
            tensor_buffers,
            len(datas),
        )


    def _get_base_velocity_state(
        self,
        datas,
        numpy_buffers: MujocoFixedStateBuffers[np.ndarray] | None = None,
        tensor_buffers: MujocoFixedStateBuffers[torch.Tensor] | None = None,
    ) -> dict[str, torch.Tensor]:

        base_id = self.model_context.base_id
        lin_vel_ids = self.model_context.base_lin_vel_qvel_ids.cpu().numpy()
        ang_vel_ids = self.model_context.base_ang_vel_qvel_ids.cpu().numpy()

        if numpy_buffers is None or tensor_buffers is None:
            if (
                self._reset_state_numpy_buffers is None
                or self._reset_state_tensor_buffers is None
            ):
                self._initialize_state_buffers()
            numpy_buffers = self._reset_state_numpy_buffers
            tensor_buffers = self._reset_state_tensor_buffers
        assert numpy_buffers is not None
        assert tensor_buffers is not None

        for row, data in enumerate(datas):
            rotation_body_to_world = data.xmat[base_id].reshape(3, 3)
            rotation_world_to_body = rotation_body_to_world.T
            np.matmul(
                rotation_world_to_body,
                data.qvel[lin_vel_ids],
                out=numpy_buffers.base_lin_vel_body[row],
            )
            # Free-joint angular qvel is already expressed in the local body frame.
            np.copyto(
                numpy_buffers.base_ang_vel_body[row],
                data.qvel[ang_vel_ids]
            )

        return self._publish_state_fields(
            ("base_lin_vel_body", "base_ang_vel_body"),
            numpy_buffers,
            tensor_buffers,
            len(datas),
        )


    def _get_geom_xvel(
        self,
        models,
        datas,
        numpy_buffers: MujocoFixedStateBuffers[np.ndarray] | None = None,
        tensor_buffers: MujocoFixedStateBuffers[torch.Tensor] | None = None,
    ) -> torch.Tensor:

        if numpy_buffers is None or tensor_buffers is None:
            if (
                self._reset_state_numpy_buffers is None
                or self._reset_state_tensor_buffers is None
            ):
                self._initialize_state_buffers()
            numpy_buffers = self._reset_state_numpy_buffers
            tensor_buffers = self._reset_state_tensor_buffers
        assert numpy_buffers is not None
        assert tensor_buffers is not None
        
        geom_xvel = numpy_buffers.geom_xvel
        for row, (model, data) in enumerate(zip(models, datas)):
            # cvel is world-oriented and referenced to the kinematic tree's
            # centre of mass. Translate each twist to its geom centre.
            bodies = model.geom_bodyid
            twists = data.cvel[bodies]
            offsets = data.geom_xpos - data.subtree_com[model.body_rootid[bodies]]
            geom_xvel[row, :, :3] = twists[:, :3]
            geom_xvel[row, :, 3:] = twists[:, 3:] + np.cross(twists[:, :3], offsets)

        return self._publish_state_fields(
            ("geom_xvel",),
            numpy_buffers,
            tensor_buffers,
            len(datas),
        )["geom_xvel"]


    def _get_contact_state(
        self,
        models,
        datas,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        
        max_contacts = max((data.ncon for data in datas), default=0)
        pairs = np.full((len(datas), max_contacts, 2), -1, dtype=np.int64)
        forces = np.zeros((len(datas), max_contacts, 6), dtype=np.float64)
        for row, (model, data) in enumerate(zip(models, datas)):
            pairs[row, :data.ncon] = data.contact.geom
            for contact_index in range(data.ncon):
                mujoco.mj_contactForce(  # pyright: ignore[reportAttributeAccessIssue]
                    model, data, contact_index, forces[row, contact_index],
                )

        contact_geom_ids = torch.as_tensor(pairs, device=self.context.device)
        contact_forces = torch.as_tensor(
            forces, dtype=self.context.dtype, device=self.context.device,
        )
        return contact_geom_ids, contact_forces

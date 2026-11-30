# pyright: reportAttributeAccessIssue=false
"""MuJoCo heightfield adapter for the shared terrain-v1 geometry.

Each model owns a fixed-size heightfield buffer. Reset changes elevations, not
model topology or bounding volumes. The original floor geom keeps its ID and
contact/material settings. Meshes are deliberately avoided: MuJoCo collides
their convex hulls, which would fill the valleys of rough terrain.
"""
from __future__ import annotations

import mujoco
import numpy as np
from pathlib import Path

from .mujoco_models import compile_models
from envs.simulators.terrain import TerrainGeometry, TerrainPatch


class MujocoTerrain:

    peripheral_width = 1000.0
    peripheral_geom_names = tuple(f"__framework_terrain_flat_{i}" for i in range(4))

    def __init__(
        self,
        geometry: TerrainGeometry,
        num_envs: int,
    ):
        
        self.geometry = geometry
        self.num_envs = num_envs
        capacity = geometry.platform_capacity
        box_count = 4 * capacity + 1 if capacity is not None else 0
        self.platform_names = tuple(f"__framework_platform_{i}" for i in range(box_count))
        self.platforms: list[tuple[tuple[float, float, float], ...]] = [()] * num_envs
        self.grids = np.empty((num_envs, *geometry.grid_shape), dtype=np.float64)


    def build_models(
        self,
        path: Path,
        floor_names: tuple[str, ...],
        textured_env: int | None = None,
    ) -> list:

        if len(floor_names) != 1:
            raise ValueError("Geometric terrain requires exactly one named floor geom.")
        spec = mujoco.MjSpec.from_file(str(path))
        floor = spec.geom(floor_names[0])
        if floor is None:
            raise ValueError(f"Unknown terrain floor geom: {floor_names[0]}.")

        # A local patch is aligned to world x/y; ambiguous transforms are errors.
        original = spec.compile()
        self.geom_id = mujoco.mj_name2id(original, mujoco.mjtObj.mjOBJ_GEOM, floor_names[0])
        if (original.geom_type[self.geom_id] != mujoco.mjtGeom.mjGEOM_PLANE
                or original.geom_bodyid[self.geom_id] != 0
                or not np.allclose(original.geom_quat[self.geom_id], [1, 0, 0, 0])):
            raise ValueError("Terrain floor must be an unrotated world-body plane.")
        if not (original.geom_contype[self.geom_id] or original.geom_conaffinity[self.geom_id]):
            raise ValueError("Terrain floor must have collision enabled.")
        if np.count_nonzero(original.geom_type == mujoco.mjtGeom.mjGEOM_PLANE) != 1:
            raise ValueError("Remove additional planes before enabling geometric terrain.")
        self.origin = original.geom_pos[self.geom_id].copy()
        if not np.allclose(floor.pos, self.origin):
            raise ValueError("Terrain floor must not use a translated parent frame.")
        self.bound = self.geometry.height_bound
        name = "__framework_terrain"
        if any(h.name == name for h in spec.hfields):
            raise ValueError(f"Reserved terrain asset name already exists: {name}.")

        nrow, ncol = self.geometry.grid_shape
        spec.add_hfield(
            name=name,
            nrow=nrow,
            ncol=ncol,
            userdata=[0.] * (nrow * ncol),
            size=[
                self.geometry.patch_size[0] / 2,
                self.geometry.patch_size[1] / 2,
                2 * self.bound, 0.1
            ],
        )
        floor.type = mujoco.mjtGeom.mjGEOM_HFIELD
        floor.hfieldname = name
        floor.pos = self.origin - np.array([0., 0., self.bound])
        # Ignore the old plane's size; dimensions belong to the heightfield.
        floor.size = [0, 0, 0]
        # Exterior slabs must not inflate automatic camera/clipping and solver scales.
        local_model = spec.compile()
        for field in ("center", "extent", "meaninertia", "meanmass", "meansize"):
            setattr(spec.stat, field, getattr(local_model.stat, field))
        half_x, half_y = np.asarray(self.geometry.patch_size) / 2
        width = self.peripheral_width
        self.outer_half_size = np.array([half_x + width, half_y + width])
        slabs = (
            ((-half_x - width / 2, 0), (width / 2, half_y + width)),
            ((half_x + width / 2, 0), (width / 2, half_y + width)),
            ((0, -half_y - width / 2), (half_x, width / 2)),
            ((0, half_y + width / 2), (half_x, width / 2)),
        )
        floor_properties = dict(
            contype=floor.contype,
            conaffinity=floor.conaffinity,
            condim=floor.condim,
            friction=floor.friction,
            solref=floor.solref,
            solimp=floor.solimp,
            solmix=floor.solmix,
            priority=floor.priority,
            margin=floor.margin,
            gap=floor.gap,
            material=floor.material,
            rgba=floor.rgba,
            group=floor.group,
        )
        for geom_name, (centre, half_size) in zip(self.peripheral_geom_names, slabs):
            if spec.geom(geom_name) is not None:
                raise ValueError(f"Reserved terrain geom name already exists: {geom_name}.")
            spec.worldbody.add_geom(
                name=geom_name,
                type=mujoco.mjtGeom.mjGEOM_BOX,
                pos=self.origin + np.array([*centre, -.1]),
                size=[*half_size, .1],
                **floor_properties,
            )
        # Compile bounding volumes at maximum extent. Every active box is a subset.
        for name in self.platform_names:
            if spec.geom(name) is not None:
                raise ValueError(f"Reserved terrain geom name already exists: {name}.")
            spec.worldbody.add_geom(
                name=name,
                type=mujoco.mjtGeom.mjGEOM_BOX,
                pos=self.origin + [0., 0., -self.bound / 2],
                size=[half_x, half_y, 1.5 * self.bound],
                **floor_properties
            )
        models = compile_models(spec, self.num_envs, textured_env)
        self.hfield_id = int(models[0].geom_dataid[self.geom_id])
        self.platform_ids = [models[0].geom(name).id for name in self.platform_names]
        for model in models:
            self.set_platforms(model, ())
            # Buffer allocation starts flat; the environment supplies geometry.
            start = model.hfield_adr[self.hfield_id]
            model.hfield_data[start:start + nrow * ncol] = .5
        self.grids.fill(self.origin[2])
        return models


    def validate_patch(
        self,
        patch: TerrainPatch,
    ) -> None:

        self.geometry.validate_platforms(patch.extra_platform)
        heights = np.asarray(patch.heights, dtype=np.float64)
        nrow, ncol = self.geometry.grid_shape
        half_x, half_y = (length / 2 for length in self.geometry.patch_size)
        if (
            heights.shape != (nrow, ncol)
            or len(patch.x) != ncol
            or len(patch.y) != nrow
            or not np.isfinite(heights).all()
            or np.any(np.abs(heights) > self.bound + 1e-12)
            or not np.allclose(patch.x, np.linspace(-half_x, half_x, ncol), rtol=0, atol=1e-12)
            or not np.allclose(patch.y, np.linspace(-half_y, half_y, nrow), rtol=0, atol=1e-12)
        ):
            raise ValueError("Supplied terrain patch does not fit the collision geometry layout.")


    def set_platforms(
        self,
        model: mujoco.MjModel,
        platforms: tuple[tuple[float, float, float], ...],
    ) -> None:
        # Four disjoint boxes form each rectangular tread; one box closes the centre.
        boxes = []
        hx, hy = (size / 2 for size in self.geometry.patch_size)
        top = 0.
        for nx, ny, next_top in platforms:
            for sign in (-1, 1):
                boxes.append((sign * (hx + nx) / 2, 0., (hx - nx) / 2, hy, top))
                boxes.append((0., sign * (hy + ny) / 2, nx, (hy - ny) / 2, top))
            hx, hy, top = nx, ny, next_top
        if platforms:
            boxes.append((0., 0., hx, hy, top))
        bottom = -2 * self.bound
        for i, geom in enumerate(self.platform_ids):
            x, y, hx, hy, z = boxes[i] if i < len(boxes) else (0., 0., .001, .001, -1.5 * self.bound)
            active = i < len(boxes)
            model.geom_contype[geom] = model.geom_contype[self.geom_id] if active else 0
            model.geom_conaffinity[geom] = model.geom_conaffinity[self.geom_id] if active else 0
            model.geom_sameframe[geom] = 0
            model.geom_pos[geom] = self.origin + [x, y, (z + bottom) / 2]
            model.geom_size[geom] = [hx, hy, (z - bottom) / 2]


    def install(
        self,
        model: mujoco.MjModel,
        patch: TerrainPatch,
    ) -> np.ndarray:

        heights = np.asarray(patch.heights, dtype=np.float64)
        start = model.hfield_adr[self.hfield_id]
        if patch.extra_platform:
            heights = np.full_like(heights, -self.bound)
        count = heights.size
        # Writing compiled data avoids the XML compiler's row flip and automatic
        # min/max normalization. Both the shared grid and mjModel use y ascending.
        model.hfield_data[start:start + count] = ((heights + self.bound) / (2 * self.bound)).ravel()
        return (model.hfield_data[start:start + count].astype(np.float64)
                .reshape(heights.shape) * (2 * self.bound) - self.bound + self.origin[2])


    def heights(
        self,
        env_ids: list[int],
        xy: np.ndarray,
    ) -> np.ndarray:
        """Interpolate collision triangles for all selected environments and points."""

        half = np.asarray(self.geometry.patch_size) / 2
        local = xy - self.origin[:2]
        rows, cols = self.geometry.grid_shape
        uv = (np.clip(local, -half, half) + half) / (2 * half) * [cols - 1, rows - 1]
        i = np.minimum(uv[..., 0].astype(int), cols - 2)
        j = np.minimum(uv[..., 1].astype(int), rows - 2)
        u, v = uv[..., 0] - i, uv[..., 1] - j
        ids = np.asarray(env_ids, dtype=np.intp)[:, None]
        a, b = self.grids[ids, j, i], self.grids[ids, j, i + 1]
        c, d = self.grids[ids, j + 1, i + 1], self.grids[ids, j + 1, i]
        result = np.where(u >= v, a + u * (b - a) + v * (c - b),
                          a + u * (c - d) + v * (d - a))
        result[np.any(np.abs(local) > half, axis=-1)] = self.origin[2]
        for row, env_id in enumerate(env_ids):
            platforms = self.platforms[env_id]
            if platforms:
                result[row].fill(self.origin[2])
                absolute_xy = np.abs(local[row])
                previous = 0.
                for hx, hy, top in platforms:
                    within = absolute_xy <= (hx, hy) if top >= previous else absolute_xy < (hx, hy)
                    result[row, within.all(axis=1)] = self.origin[2] + top
                    previous = top
        result[np.any(np.abs(local) > self.outer_half_size, axis=-1)] = np.nan
        return result

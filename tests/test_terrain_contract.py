import pytest
import torch
import json
import ast
from pathlib import Path
import random
from copy import deepcopy
from dataclasses import asdict, fields, replace

from envs.simulators.terrain import TerrainGeometry
from envs.tasks.managers.randomization.terms.terrain import (
    TerrainConfig, TerrainAssignments, generate_terrain_patch, terrain_patch_seed,
    PlaneTerrainConfig, SlopeTerrainConfig, RoughTerrainConfig,
)
from envs.simulators.isaac_sim import IsaacSimSimulator
from utils import Component


def test_default_terrain_is_plane_and_uses_runtime_seed():
    config = TerrainConfig.from_mapping(None)
    assert config.is_plane
    assert config.effective_seed(17) == 17


def test_patch_seed_is_stable_and_independent_of_patch_order():
    seeds = [terrain_patch_seed(17, patch_id) for patch_id in (0, 1, 2)]
    assert seeds[2] == 7592564718643782160
    assert seeds == [terrain_patch_seed(17, patch_id) for patch_id in (0, 1, 2)]
    assert len(set(seeds)) == 3
    assert terrain_patch_seed(17, 2) == seeds[2]
    assert terrain_patch_seed(18, 2) != seeds[2]


def test_random_terrain_configuration_is_backend_independent():
    config = TerrainConfig.from_mapping({'patch_size': [6, 4], 'resolution': 0.2, 'spawn_margin': 0.6, 'seed': 42, 'category': {'type': 'Weighted', 'params': {'values': {'plane': {'weight': 1}, 'slope': {'weight': 2, 'max_slope': 0.25}, 'rough': {'weight': 3, 'max_height': 0.15}}}}})
    assert tuple(config.category.values) == ("plane", "slope", "rough")
    assert config.category.values == {'plane':PlaneTerrainConfig(weight=1),
        'slope':SlopeTerrainConfig(max_slope=.25,weight=2),
        'rough':RoughTerrainConfig(max_height=.15,weight=3)}
    assert config.effective_seed(17) == 42


@pytest.mark.parametrize("configuration", [
    {'category': {'type': 'Fixed', 'params': {'values': ['slope']}}},
    {'max_height': 0.0, 'category': {'type': 'Fixed', 'params': {'values': ['rough']}}},
    {'category': {'type': 'Uniform', 'params': {'values': ['plane', 'plane']}}},
    {"weights": [0]},
    {'category': {'type': 'Fixed', 'params': {'values': {}}}},
    {'category': {'type': 'Fixed', 'params': {'values': {'unknown': {}}}}},
    {'category': {'type': 'Fixed', 'params': {'values': {'plane': None}}}},
    {'category': {'type': 'Weighted', 'params': {'values': {'plane': {'weight': 0}}}}},
    {'category': {'type': 'Weighted', 'params': {'values': {'plane': {'weight': True}}}}},
    {'category': {'type': 'Weighted', 'params': {'values': {'plane': {'weight': float('inf')}}}}},
    {'category': {'type': 'Fixed', 'params': {'values': {'plane': {'max_slope': 0.1}}}}},
    {'category': {'type': 'Fixed', 'params': {'values': {'slope': {'max_height': 0.1}}}}},
    {'category': {'type': 'Fixed', 'params': {'values': {'rough': {'max_slope': 0.1}}}}},
    {'category': {'type': 'Fixed', 'params': {'values': {'slope': {}}}}},
    {'category': {'type': 'Fixed', 'params': {'values': {'rough': {'max_height': 0}}}}},
    {'category': {'type': 'Fixed', 'params': {'values': {'slope': {'max_slope': float('nan')}}}}},
    {"max_height":.1},
    {"max_slope":.1},
    {"patch_size": [1.0, 1.0], "spawn_margin": 0.5},
    {"resolution": 0.0},
    {"seed": -1},
    {"unexpected": 1},
])
def test_invalid_terrain_configuration_fails_early(configuration):
    with pytest.raises((TypeError, ValueError)):
        TerrainConfig.from_mapping(configuration)


def test_nested_type_parameters_round_trip_and_remain_bound_to_names():
    config = TerrainConfig.from_mapping({'category': {'type': 'Weighted', 'params': {'values': {'rough': {'weight': 3, 'max_height': 0.04}, 'plane': {}, 'slope': {'weight': 2, 'max_slope': 0.15}}}}})
    assert tuple(config.category.values) == ('rough','plane','slope')
    assert config.category.values['rough'] == RoughTerrainConfig(weight=3,max_height=.04)
    assert config.category.values['plane'] == PlaneTerrainConfig()
    assert config.category.values['slope'] == SlopeTerrainConfig(weight=2,max_slope=.15)
    exported = config.to_mapping()
    assert exported['category']['params']['values'] == {
        'rough':{'weight':3.,'max_height':.04},
        'plane':{'weight':1.},
        'slope':{'weight':2.,'max_slope':.15},
    }
    assert not {'weights','max_height','max_slope'} & exported.keys()
    assert TerrainConfig.from_mapping(json.loads(json.dumps(exported))) == config


def test_type_specific_fields_and_independent_defaults():
    assert not {'weights','max_height','max_slope'} & {item.name for item in fields(TerrainConfig)}
    assert {item.name for item in fields(PlaneTerrainConfig)} == {'weight'}
    assert {item.name for item in fields(SlopeTerrainConfig)} == {'weight','max_slope'}
    assert {item.name for item in fields(RoughTerrainConfig)} == {'weight','max_height'}
    first, second = TerrainConfig(), TerrainConfig()
    assert first.category.values is not second.category.values
    exported = first.to_mapping()
    exported['category']['params']['values']['plane']['weight'] = 9
    assert first.category.values['plane'].weight == 1 and second.category.values['plane'].weight == 1


def test_type_order_remains_part_of_config_and_restore_compatibility():
    types = {'plane':{},'slope':{'max_slope':.2},'rough':{'max_height':.1}}
    original = TerrainConfig.from_mapping({'category': {'type': 'Weighted', 'params': {'values': types}}})
    reordered = TerrainConfig.from_mapping({'category': {'type': 'Weighted', 'params': {'values': dict(reversed(list(types.items())))}}})
    assert original != reordered
    state = TerrainAssignments(original,42,2).state_dict()
    restored = TerrainAssignments(reordered,42,2)
    before = restored.state_dict()
    with pytest.raises(ValueError,match='configuration differs'):
        restored.load_state_dict(state)
    assert restored.state_dict() == before


def test_difficulty_levels_are_shared_and_independent_of_type_selection():
    config = TerrainConfig.from_mapping({'category': {'type': 'Weighted', 'params': {'values': {'slope': {'max_slope': 0.3}, 'rough': {'max_height': 0.1}}}}, 'difficulty': {'type': 'Uniform', 'params': {'values': [0.25, 1.0]}}})
    seen = set()
    for patch_id in range(16):
        low = generate_terrain_patch(config,42,patch_id,difficulty=config.difficulty.values[0], terrain_type=tuple(config.category.values)[(patch_id) % len(config.category.values)])
        high = generate_terrain_patch(config,42,patch_id,difficulty=config.difficulty.values[1], terrain_type=tuple(config.category.values)[(patch_id) % len(config.category.values)])
        assert low.terrain_type == high.terrain_type and low.seed == high.seed
        seen.add(low.terrain_type)
        torch.testing.assert_close(torch.tensor(low.geometry.heights),
                                   torch.tensor(high.geometry.heights)*.25)
    assert seen == {'slope','rough'}


def test_flat_height_query_contract(runtime_context):
    simulator = IsaacSimSimulator(runtime_context)
    simulator.num_envs = 3
    xy = torch.tensor([[[0.0, 0.0], [1.0, 2.0]]])
    heights = simulator.get_ground_heights(xy, torch.tensor([2]))
    torch.testing.assert_close(heights, torch.zeros(1, 2))
    with pytest.raises(ValueError, match="rows"):
        simulator.get_ground_heights(xy)


def test_isaac_validates_configuration_before_terrain_backend_start(runtime_context):
    simulator = IsaacSimSimulator(runtime_context)
    with pytest.raises(ValueError, match="missing attribute 'num_envs'"):
        simulator.config_update(
            component=Component(None, None, None, None, None, None),
            terrain_geometry=TerrainGeometry((4, 4), (41, 41), .1),
        )
    assert simulator._backend is None


@pytest.mark.parametrize("kind", ["plane", "slope", "rough"])
def test_reference_geometry_bounds_spawn_and_reproducibility(kind):
    params = {'max_slope':.3} if kind == 'slope' else {'max_height':.15} if kind == 'rough' else {}
    config = TerrainConfig.from_mapping(dict(category={'type': 'Fixed', 'params': {'values': {kind: params}}}, difficulty={'type': 'Uniform', 'params': {'values': [0, 0.5, 1]}}))
    patch = generate_terrain_patch(config, 42, 3, difficulty=config.difficulty.values[1], terrain_type=tuple(config.category.values)[(3) % len(config.category.values)])
    assert patch == generate_terrain_patch(config, 42, 3, difficulty=config.difficulty.values[1], terrain_type=tuple(config.category.values)[(3) % len(config.category.values)])
    assert len(patch.geometry.heights) == len(patch.geometry.y)
    assert all(len(row) == len(patch.geometry.x) for row in patch.geometry.heights)
    heights = torch.tensor(patch.geometry.heights)
    assert not heights[[0, -1]].any() and not heights[:, [0, -1]].any()
    if kind == 'slope':
        slope_config = config.category.values['slope']
        assert isinstance(slope_config,SlopeTerrainConfig)
        assert (heights.diff(dim=1).abs() <= slope_config.max_slope * config.resolution + 1e-7).all()
        assert (heights.diff(dim=0).abs() <= slope_config.max_slope * config.resolution + 1e-7).all()
    if kind == "rough":
        assert all(abs(h) <= 0.075 + 1e-12 for row in patch.geometry.heights for h in row)
    for j, y in enumerate(patch.geometry.y):
        for i, x in enumerate(patch.geometry.x):
            if kind == "plane" or (abs(x) <= config.spawn_size[0] / 2
                                   and abs(y) <= config.spawn_size[1] / 2):
                expected = heights[heights.shape[0] // 2, heights.shape[1] // 2].item() if kind == "slope" else 0.
                assert patch.geometry.heights[j][i] == pytest.approx(expected)
    flat = generate_terrain_patch(config, 42, 3, difficulty=config.difficulty.values[0], terrain_type=tuple(config.category.values)[(3) % len(config.category.values)])
    assert all(h == 0 for row in flat.geometry.heights for h in row)


def test_allocation_partial_reset_order_and_checkpoint_continuation():
    config = TerrainConfig.from_mapping(dict(category={'type': 'Weighted', 'params': {'values': {'plane': {}, 'slope': {'max_slope': 0.2}, 'rough': {'max_height': 0.1}}}}, difficulty={'type': 'Uniform', 'params': {'values': [0.25, 1]}}))
    allocations = TerrainAssignments(config, 17, 4)
    untouched = allocations.patch(1)
    allocations.reset([3, 0], [1, 1])
    assert allocations.patch(1) == untouched
    other = TerrainAssignments(config, 17, 4)
    other.reset([0, 3], [1, 1])
    assert allocations.state_dict() == other.state_dict()
    restored = TerrainAssignments(config, 17, 4)
    restored.load_state_dict(json.loads(json.dumps(allocations.state_dict())))
    for instance in (allocations, restored):
        instance.reset([0, 2], [.25, 1.])
    assert [allocations.patch(i) for i in range(4)] == [restored.patch(i) for i in range(4)]
    saved = restored.state_dict()
    invalid = deepcopy(saved)
    invalid["generations"][0] = -1
    with pytest.raises(ValueError):
        restored.load_state_dict(invalid)
    assert restored.state_dict() == saved
    with pytest.raises(ValueError):
        restored.reset([1, 1])
    assert restored.state_dict() == saved


def test_terrain_does_not_consume_global_rngs():
    python_state, torch_state = random.getstate(), torch.get_rng_state().clone()
    allocations = TerrainAssignments(TerrainConfig(), 7, 3)
    allocations.reset([1])
    allocations.patch(1)
    assert random.getstate() == python_state
    assert torch.equal(torch.get_rng_state(), torch_state)


def test_reference_rough_golden_vertex_and_seed_override():
    config = TerrainConfig.from_mapping(dict(seed=17, category={'type': 'Fixed', 'params': {'values': {'rough': {'max_height': 0.1}}}}))
    patch = generate_terrain_patch(config, 99, 2, terrain_type=tuple(config.category.values)[(2) % len(config.category.values)])
    assert patch.seed == 7592564718643782160
    assert patch.geometry.heights[0][0] == 0.0
    assert patch.geometry.heights[1][1] == -0.003739335163572144
    assert patch == generate_terrain_patch(config, 0, 2, terrain_type=tuple(config.category.values)[(2) % len(config.category.values)])


@pytest.mark.parametrize('version', [1,2,3,4,8])
def test_terrain_checkpoint_rejects_previous_geometry_rules(version):
    allocations = TerrainAssignments(TerrainConfig(), 0, 2)
    old = allocations.state_dict()
    old['version'] = version
    with pytest.raises(ValueError, match='Incompatible'):
        allocations.load_state_dict(old)


@pytest.mark.parametrize('patch_size', [(4.,4.),(3.7,2.9)])
@pytest.mark.parametrize('difficulty', [.25,1.])
def test_slope_coefficient_and_collision_triangle_gradients(patch_size, difficulty):
    import math
    config = TerrainConfig.from_mapping(dict(patch_size=patch_size, category={'type': 'Fixed', 'params': {'values': {'slope': {'max_slope': 0.3}}}}, difficulty={'type': 'Fixed', 'params': {'values': [difficulty]}}))
    # max_slope bounds the coefficient; combined triangle gradients may exceed it.
    patch = generate_terrain_patch(config,42,12, difficulty=difficulty, terrain_type=tuple(config.category.values)[(12) % len(config.category.values)])
    slope_config = config.category.values['slope']
    assert isinstance(slope_config,SlopeTerrainConfig)
    heights, xs, ys = patch.geometry.heights, patch.geometry.x, patch.geometry.y
    grid = torch.tensor(heights, dtype=torch.float64)
    axis_slope = max(grid.diff(dim=1).abs().max().item() / (xs[1] - xs[0]),
                     grid.diff(dim=0).abs().max().item() / (ys[1] - ys[0]))
    assert axis_slope == pytest.approx(.25949638722166 * difficulty)
    assert axis_slope <= slope_config.max_slope * difficulty + 1e-12
    for j in range(len(ys)-1):
        for i in range(len(xs)-1):
            a,b = heights[j][i:i+2]
            d,c = heights[j+1][i:i+2]
            dx,dy = xs[i+1]-xs[i], ys[j+1]-ys[j]
            for gradient in (math.hypot((b-a)/dx,(c-b)/dy),
                             math.hypot((c-d)/dx,(d-a)/dy)):
                assert gradient <= axis_slope*math.sqrt(2) + 1e-12


@pytest.mark.parametrize('patch_id,sign', [(3,-1), (12,1)])
@pytest.mark.parametrize("patch_size,spawn_size", [((4., 4.), (1., 1.)), ((5.1, 3.7), (.74, 1.12))])
def test_slope_is_monotone_from_spawn_to_every_edge(patch_id, sign, patch_size, spawn_size):
    config = TerrainConfig.from_mapping(dict(
        patch_size=patch_size, spawn_size=spawn_size,
        category={"type": "Fixed", "params": {"values": {"slope": {"max_slope": .3}}}},
    ))
    patch = generate_terrain_patch(config, 42, patch_id, "slope").geometry
    z = sign * torch.tensor(patch.heights, dtype=torch.float64)
    cy, cx = z.shape[0] // 2, z.shape[1] // 2
    assert z[cy, cx] < 0
    assert not z[[0, -1]].any() and not z[:, [0, -1]].any()
    for axis in (0, 1):
        torch.testing.assert_close(z, z.flip((axis,)))
        outward = z.narrow(axis, z.shape[axis] // 2, (z.shape[axis] + 1) // 2)
        assert (outward.diff(dim=axis) >= 0).all()
    # Every triangle touching the interior of the requested spawn area is flat.
    for j, y in enumerate(patch.y[:-1]):
        for i, x in enumerate(patch.x[:-1]):
            if (x < spawn_size[0]/2 and patch.x[i+1] > -spawn_size[0]/2
                    and y < spawn_size[1]/2 and patch.y[j+1] > -spawn_size[1]/2):
                assert (z[j:j+2, i:i+2] == z[cy, cx]).all()


def test_slope_requires_space_for_a_ramp_on_both_axes():
    with pytest.raises(ValueError, match="full ramp cell"):
        TerrainConfig.from_mapping(dict(
            resolution=1., spawn_size=(2.5, .5), spawn_margin=0.,
            category={"type": "Fixed", "params": {"values": {"slope": {"max_slope": .3}}}},
        ))


def test_invalid_allocation_checkpoint_schema_is_atomic():
    assignments = TerrainAssignments(TerrainConfig(), 0, 2)
    state = assignments.state_dict()
    with pytest.raises(ValueError):
        assignments.load_state_dict({})
    assert assignments.state_dict() == state


def test_terrain_dependencies_point_from_task_terms_to_backend_contracts():
    root = Path(__file__).resolve().parents[1]
    violations = []
    groups = [
        (root / "envs/simulators", ("envs.tasks",)),
        (root / "envs/tasks/managers/randomization", (
            "mujoco", "isaacsim", "omni", "pxr",
            "envs.simulators.mujoco", "envs.simulators.isaac_sim",
        )),
    ]
    for folder, forbidden in groups:
        for path in folder.rglob("*.py"):
            for node in ast.walk(ast.parse(path.read_text(encoding="utf-8-sig"))):
                if isinstance(node, ast.ImportFrom):
                    modules = [node.module or ""]
                elif isinstance(node, ast.Import):
                    modules = [alias.name for alias in node.names]
                else:
                    continue
                if any(module == name or module.startswith(name + ".")
                       for module in modules for name in forbidden):
                    violations.append(f"{path.relative_to(root)}:{node.lineno}")
    assert not violations, violations


@pytest.mark.parametrize("configuration", [
    {'difficulty': {'type': 'Fixed', 'params': {'values': []}}}, {'difficulty': {'type': 'Fixed', 'params': {'values': [1.1]}}},
    {'difficulty': {'type': 'Uniform', 'params': {'values': [0, 0]}}}, {"spawn_size": [4, 1]},
    {"spawn_size": [0, 1]}, {"spawn_size": [1]},
])
def test_invalid_difficulty_and_safe_spawn(configuration):
    with pytest.raises(ValueError):
        TerrainConfig.from_mapping(configuration)


@pytest.mark.parametrize("env_id", [-1, 2, True, 0.5])
def test_allocation_public_patch_rejects_invalid_id(env_id):
    allocation = TerrainAssignments(TerrainConfig(), 0, 2)
    before = allocation.state_dict()
    with pytest.raises(ValueError, match="environment IDs"):
        allocation.patch(env_id)
    assert allocation.state_dict() == before


@pytest.mark.parametrize("ids", [[-1], [2], [True], [0.5], [0, 0]])
def test_allocation_public_reset_rejects_invalid_ids_atomically(ids):
    allocation = TerrainAssignments(TerrainConfig(), 0, 2)
    before = allocation.state_dict()
    with pytest.raises(ValueError, match="environment IDs"):
        allocation.reset(ids)
    assert allocation.state_dict() == before


def test_shared_map_stair_edges_zero_difficulty_and_mixed_tiles():
    from envs.simulators.isaac_sim_terrain import IsaacSimTerrain
    from envs.tasks.managers.randomization.terms.terrain import TerrainRandomizationTerm

    config = TerrainConfig.from_mapping({
        "category": {"type": "Weighted", "params": {"values": {
            "plane": {}, "stairs": {"max_slope": .5, "min_tread_width": .25, "max_tread_width": .25, "num_steps": 2},
        }}},
        "difficulty": {"type": "Uniform", "params": {"values": [0., 1.]}},
    })
    geometry = TerrainRandomizationTerm.geometry_from_config(config)
    assert geometry is not None
    assert geometry.platform_capacity == 2
    catalog = geometry.catalog
    assert catalog is not None

    class CatalogWithCoveredGrid:
        conditions = catalog.conditions

        def patch(self, runtime_seed, key):
            patch = catalog.patch(runtime_seed, key)
            if not patch.extra_platform:
                return patch
            rows = tuple(
                tuple(.1 if 0 < i < len(patch.x) - 1 and 0 < j < len(patch.y) - 1 else 0.
                      for i in range(len(patch.x)))
                for j in range(len(patch.y))
            )
            return replace(patch, heights=rows)

    geometry = replace(geometry, platform_capacity=5, catalog=CatalogWithCoveredGrid())
    terrain = IsaacSimTerrain(geometry, 2, 17, (1, (1, 1), 1.), torch.device("cpu"))
    assert terrain._tile_platforms is not None and terrain._tile_platforms.shape[-2] == 2
    keys = [("stairs", 1., 0), ("stairs", 0., 0), ("plane", 1., 0)]
    offsets = torch.tensor([[0., 0.], [.5, 0.], [.501, 0.], [.75, 0.], [.751, 0.]])
    for key in keys:
        terrain.select(torch.tensor([0]), [key])
        lower, upper = terrain.bounds(torch.tensor([0]))
        xy = (lower + upper) / 2 + offsets
        tiers = terrain.get_patch(key).extra_platform
        h = tiers[0][2] if tiers else 0.
        expected = [2*h, max(2*h, h), h, max(h, 0.), 0.]
        torch.testing.assert_close(terrain.heights(xy), xy.new_tensor(expected))


@pytest.mark.parametrize("count", [None, 2])
def test_stair_sampling_matches_signed_run_and_fits_border(count):
    params = {"max_slope": .7, "min_tread_width": .18, "max_tread_width": .32}
    if count is not None:
        params["num_steps"] = count
    cfg = TerrainConfig.from_mapping({"category": {"type": "Fixed", "params": {"values": {"stairs": params}}}})
    assert TerrainConfig.from_mapping(cfg.to_mapping()) == cfg
    widths, signs = set(), set()
    run = (cfg.patch_size[0] - cfg.spawn_size[0]) / 2 - cfg.resolution
    for seed in range(32):
        def patch(difficulty):
            return generate_terrain_patch(cfg, seed, 0, "stairs", difficulty).geometry
        tiers = patch(1.).extra_platform
        width = tiers[-1][0] - cfg.spawn_size[0] / 2
        assert .18 <= width <= .32
        assert len(tiers) == (int(run / width) if count is None else count)
        assert abs(tiers[0][2]) <= width * .7
        widths.add(width)
        signs.add(tiers[0][2] > 0)
        assert tiers == patch(1.).extra_platform
        for (hx, hy, z), half in zip(tiers, patch(.5).extra_platform, strict=True):
            assert half == pytest.approx((hx, hy, z / 2))
        assert patch(0.).extra_platform == ()
    assert len(widths) == 32 and signs == {False, True}


@pytest.mark.parametrize("params", [
    {"min_tread_width": 0.}, {"max_tread_width": .1}, {"max_slope": float("nan")},
    {"num_steps": 0}, {"num_steps": True}, {"num_steps": 10}, {"max_tread_width": 2.},
])
def test_stair_sampling_rejects_invalid_dimensions(params):
    fields = {"max_slope": .5, "min_tread_width": .2, "max_tread_width": .3, **params}
    with pytest.raises(ValueError):
        TerrainConfig.from_mapping({"category": {"type": "Fixed", "params": {"values": {"stairs": fields}}}})

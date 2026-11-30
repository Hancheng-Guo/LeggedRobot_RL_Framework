"""Native terrain scan acceptance. Run each backend and phase in a fresh process."""
import argparse
import json
from pathlib import Path
import sys
from time import perf_counter

import torch
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from verify_command_curriculum import VerifyFinite, configure
from utils import Component, ComponentInfo, RuntimeContext, load_yaml


def verify_stair_surfaces(env, isaac):
    """Compare generated surfaces to native ground observations and wall hits."""
    sim = env.simulator
    lower, upper = sim.get_ground_bounds()
    centres = (lower + upper) / 2
    patches = env.task.randomization_manager.terms["terrain"].patches
    state = sim.get_state()
    expected_spawn_ground = centres.new_tensor([patch.geometry.extra_platform[-1][2] for patch in patches])
    assert state.ground_valid.all()
    torch.testing.assert_close(state.base_ground_height, expected_spawn_ground.to(state.base_ground_height))
    torch.testing.assert_close(
        state.foot_ground_heights,
        expected_spawn_ground[:, None].to(state.foot_ground_heights).expand_as(state.foot_ground_heights),
    )
    if isaac:
        # All prebuilt variants are reachable on the shared collision mesh.
        terrain = sim._require_backend()._terrain
        samples = [(0, terrain.origins[index, :2].to(centres), terrain.get_patch(key).extra_platform)
                   for key, index in terrain._region_ids.items() if key[0] == "stairs"]
    else:
        samples = [(i, centres[i], patch.geometry.extra_platform) for i, patch in enumerate(patches)]
    central_heights = []
    for i, centre, tiers in samples:
        central_heights.append(tiers[-1][2])
        hx, _, top = tiers[0]
        ids = torch.tensor([i], device=centres.device)
        expected = centres.new_tensor([tiers[-1][2], top, 0.])
        width = hx - tiers[1][0] if len(tiers) > 1 else hx
        xy = centre + centres.new_tensor([[0., 0.], [hx - width / 2, 0.], [hx + .02, 0.]])
        heights = sim.get_ground_heights(xy[None], ids)[0]
        torch.testing.assert_close(heights, expected, atol=2e-5, rtol=0)
        starts = torch.cat((xy, torch.ones_like(expected[:, None])), dim=1)[None]
        down = starts.new_tensor([0., 0., -1.]).expand(1, 3, 1, 3)
        distances = sim.query_ground_rays(starts, down, 2., ids)
        torch.testing.assert_close(distances.flatten(), 1 - expected, atol=2e-5, rtol=0)
        sign = 1 if top > 0 else -1
        start = starts[:, :1].clone()
        start[0, 0] = centres.new_tensor([0., 0., top / 2])
        start[0, 0, :2] += centre + centres.new_tensor([hx + sign * .02, 0.])
        direction = starts.new_tensor([-sign, 0., 0.]).reshape(1, 1, 1, 3)
        distance = sim.query_ground_rays(start, direction, .1, ids)
        torch.testing.assert_close(distance, torch.full_like(distance, .02), atol=2e-5, rtol=0)
        if isaac:
            from omni.physx import get_physx_scene_query_interface
            hit = get_physx_scene_query_interface().raycast_closest(
                tuple(start.flatten().tolist()), (-sign, 0., 0.), .1)
            assert hit["hit"] and abs(hit["distance"] - .02) < 2e-5
    assert min(central_heights) < 0 < max(central_heights)
    return {"min_stair_height": min(central_heights), "max_stair_height": max(central_heights)}


def verify_slope_surfaces(env):
    """Check the assigned patch against world heights and native downward rays."""
    sim = env.simulator
    lower, upper = sim.get_ground_bounds()
    centres = (lower + upper) / 2
    patches = env.task.randomization_manager.terms["terrain"].patches
    offsets, expected = [], []
    for assignment in patches:
        patch = assignment.geometry
        cx, cy = len(patch.x) // 2, len(patch.y) // 2
        vertices = [(cx, cy), (cx // 2, cy), (cx + cx // 2, cy),
                    (cx, cy // 2), (cx, cy + cy // 2), (0, cy), (cx, 0)]
        offsets.append([(patch.x[i], patch.y[j]) for i, j in vertices])
        expected.append([patch.heights[j][i] for i, j in vertices])
    heights = centres.new_tensor(expected)
    xy = centres[:, None] + centres.new_tensor(offsets)
    torch.testing.assert_close(sim.get_ground_heights(xy), heights, atol=5e-5, rtol=0)
    state = sim.get_state()
    torch.testing.assert_close(state.base_ground_height, heights[:, 0].to(state.base_ground_height))
    origins = torch.cat((xy, torch.ones_like(xy[..., :1])), dim=-1)
    down = origins.new_tensor([0., 0., -1.]).expand(*xy.shape[:2], 1, 3).contiguous()
    distance = sim.query_ground_rays(origins, down, 2., None)
    torch.testing.assert_close(distance[..., 0], 1 - heights, atol=5e-5, rtol=0)
    return {"slope_centre_heights": heights[:, 0].tolist()}


def verify_geometry(env, isaac, output, play_scan):
    from unittest.mock import patch

    sim = env.simulator
    state = sim.get_state()
    indices = torch.tensor([2, 0], device=state.qpos.device)
    partial = sim.get_state(indices)
    torch.testing.assert_close(partial.foot_terrain_scan_heights, state.foot_terrain_scan_heights[indices])
    # A failed reset after terrain/friction assignment must restore the measured surface.
    with patch.object(env.task, "reset", side_effect=RuntimeError("injected reset failure")):
        try:
            env.reset()
        except RuntimeError as error:
            assert str(error) == "injected reset failure"
        else:
            raise AssertionError("Expected injected failure")
    restored = sim.get_state()
    torch.testing.assert_close(restored.foot_terrain_scan_heights, state.foot_terrain_scan_heights)
    torch.testing.assert_close(restored.foot_terrain_scan_valid, state.foot_terrain_scan_valid)

    lower, upper = sim.get_ground_bounds(indices)
    centre = (lower + upper) / 2
    # Sample triangle interiors, edges, tile boundaries and the outer skirt.
    offsets = centre.new_tensor([[1.23, .37], [1.27, .33], [1.2, .4], [2., .4], [2.2, .4]])
    xy = centre[:, None] + offsets
    if isaac:
        terrain = sim._require_backend()._terrain
        border = terrain._map_upper.to(centre) + terrain.border_width
    else:
        border = centre.new_tensor(sim._terrain.origin[:2] + sim._terrain.outer_half_size)
    edges = torch.stack((border - .15, border + .25)).expand(len(indices), -1, -1)
    xy = torch.cat((xy, edges), dim=1)
    z = sim.get_ground_heights(xy, indices)
    expected = z.isfinite()
    points = torch.cat((xy, z.nan_to_num()[..., None]), dim=-1)
    direction = torch.nn.functional.normalize(centre.new_tensor([-.04, .03, -1.]), dim=0)
    origins = points - direction * .65
    rays = direction.expand(*points.shape[:-1], 1, 3).contiguous()
    distances, ground = sim.query_surface_rays(origins, rays, 1., indices, include_robot=False)
    torch.testing.assert_close(ground.squeeze(-1), expected)
    torch.testing.assert_close(distances.squeeze(-1)[expected], torch.full_like(z[expected], .65),
                               atol=5e-5, rtol=0.)
    data = {"geometry_rays": expected.numel()}
    if isaac:
        from omni.physx import get_physx_scene_query_interface
        physx = get_physx_scene_query_interface()
        # Identical batch for the GPU and PhysX timing; prepare host inputs outside timing.
        repeats = 61
        rays = rays.expand(-1, -1, repeats, -1).contiguous()
        starts = origins.cpu().tolist()
        vector = direction.cpu().tolist()
        sim.query_ground_rays(origins, rays, 1., indices)
        torch.cuda.synchronize()
        start = perf_counter()
        for _ in range(8):
            sim.query_ground_rays(origins, rays, 1., indices)
        torch.cuda.synchronize()
        gpu = (perf_counter() - start) / 8
        start = perf_counter()
        for row, row_valid in zip(starts, expected.tolist()):
            for origin, valid in zip(row, row_valid):
                for _ in range(repeats):
                    hit = physx.raycast_closest(tuple(origin), tuple(vector), 1.)
                assert hit["hit"] == valid
                if valid:
                    assert abs(hit["distance"] - .65) < 5e-5 and hit["collision"] == terrain.prim_path
        physics = perf_counter() - start
        assert gpu < physics
        data.update(gpu_batch_ms=1000*gpu, physx_batch_ms=1000*physics, batch_rays=rays.numel()//3)
    env.current_episode_steps[0] = env.max_episode_steps - 1
    action = state.ctrl.new_zeros((env.num_envs, env.action_dim))
    next_obs, terminal_obs, _, _, truncated, info = env.step(action)
    assert truncated[0] and not truncated[1:].any()
    slices = env.task.observation_manager.term_slices
    key = slices["foot_terrain_scan_heights"]
    torch.testing.assert_close(terminal_obs[:, key], info["state/foot_terrain_scan_heights"].flatten(1).clamp(-1., .6))
    torch.testing.assert_close(next_obs[:, key], sim.get_state().foot_terrain_scan_heights.flatten(1).clamp(-1., .6))
    render_scan(env, output, play_scan)
    return data


def verify_timing(env, obs):
    from unittest.mock import patch

    sim = env.simulator
    scan = sim.simulator_state_manager.terms["foot_terrain_scan"]
    buffer = scan.frame_buffer
    action = obs.new_zeros((env.num_envs, env.action_dim))
    initial = sim.get_state().clone()
    assert not initial.foot_terrain_scan_valid.any()
    with patch.object(sim, "query_surface_rays", wraps=sim.query_surface_rays) as query:
        sim.step(action)
        first = sim.get_state()
        # Reset capture at 0, due at 4. Tick 3 was also captured, due at 7.
        assert buffer.tick == 5 and query.call_count == 1
        torch.testing.assert_close(first.foot_terrain_scan_heights, buffer.fields.heights[:, 0])
        assert first.foot_terrain_scan_valid.any()
        sim.step(action)
        state = sim.get_state().clone()
        assert buffer.tick == 10 and query.call_count == 3
        # Tick 6 is deliverable, tick 9 is still queued.
        slot = 2
        torch.testing.assert_close(state.foot_terrain_scan_heights, buffer.fields.heights[:, slot])
        torch.testing.assert_close(state.foot_terrain_scan_valid, buffer.fields.valid[:, slot])
        ids = torch.tensor([2, 0], device=action.device)
        torch.testing.assert_close(sim.get_state(ids).foot_terrain_scan_heights,
                                   state.foot_terrain_scan_heights[ids])
        assert query.call_count == 3
    saved = sim.checkpoint_state_dict()
    done = torch.tensor([False, True, False, False], device=action.device)
    with patch.object(env.task, "compute_observation", side_effect=RuntimeError("timing rollback")):
        try:
            env._reset_done_envs(obs, done, torch.zeros_like(done))
        except RuntimeError as error:
            assert str(error) == "timing rollback"
        else:
            raise AssertionError("Expected reset failure")
    restored = sim.checkpoint_state_dict()["terms"]["foot_terrain_scan"]
    for name, value in saved["terms"]["foot_terrain_scan"].items():
        if isinstance(value, torch.Tensor):
            torch.testing.assert_close(restored[name], value)
        else:
            assert restored[name] == value
    env._reset_done_envs(obs, done, torch.zeros_like(done))
    reset = sim.get_state()
    assert not reset.foot_terrain_scan_valid[1].any()
    torch.testing.assert_close(reset.foot_terrain_scan_heights[~done],
                               state.foot_terrain_scan_heights[~done])
    sim.load_checkpoint_state_dict(saved)
    torch.testing.assert_close(sim.get_state().foot_terrain_scan_heights, state.foot_terrain_scan_heights)
    return {"physics_ticks": buffer.tick, "scheduled_captures": 3, "rollback_verified": True}


def verify_slow_timing(env, obs):
    from unittest.mock import patch

    sim = env.simulator
    scan = sim.simulator_state_manager.terms["foot_terrain_scan"]
    buffer = scan.frame_buffer
    action = obs.new_zeros((env.num_envs, env.action_dim))
    frames = {0: (buffer.fields.heights[:, 0].clone(), buffer.fields.valid[:, 0].clone())}
    measure = scan._measure

    def record(*args):
        result = measure(*args)
        frames[buffer.tick] = (result["foot_terrain_scan_heights"].clone(),
                               result["foot_terrain_scan_valid"].clone())
        return result

    delivered = [None, 0, 0, 13, 13, 13, 26]
    with patch.object(scan, "_measure", side_effect=record), patch.object(
        sim, "query_surface_rays", wraps=sim.query_surface_rays,
    ) as query:
        for control_step, expected in enumerate(delivered, start=1):
            sim.step(action)
            tick = control_step * 5
            for _ in range(2):
                state = sim.get_state()
                if expected is None:
                    assert not state.foot_terrain_scan_valid.any()
                    assert not state.foot_terrain_scan_heights.any()
                else:
                    heights, valid = frames[expected]
                    assert valid.any()
                    torch.testing.assert_close(state.foot_terrain_scan_heights, heights)
                    torch.testing.assert_close(state.foot_terrain_scan_valid, valid)
            assert buffer.tick == tick and query.call_count == tick // 13
    assert list(frames) == [0, 13, 26]
    return {"capture_ticks": list(frames), "delivered_capture_ticks": delivered}


def verify_synchronous_timing(env, obs):
    from unittest.mock import patch

    sim = env.simulator
    scan = sim.simulator_state_manager.terms["foot_terrain_scan"]
    action = obs.new_zeros((env.num_envs, env.action_dim))
    for _ in range(4):
        with patch.object(sim, "query_surface_rays", wraps=sim.query_surface_rays) as query:
            sim.step(action)
            state = sim.get_state()
            repeated = sim.get_state()
            assert query.call_count == 1
        # Use the same measurement from the ordinary full physical state at this tick.
        synchronous = scan._measure(*scan._state_pose(state), None)
        for key, value in synchronous.items():
            torch.testing.assert_close(state.term_values[key], value)
            torch.testing.assert_close(repeated.term_values[key], value)
    return {"synchronous_comparisons": 4}


def render_scan(env, output, play):
    from unittest.mock import patch
    import numpy as np
    from verify_scan_surfaces import draw_rays
    sim = env.simulator
    query = sim.query_surface_rays
    rays = {}

    def capture(*, origins, directions, max_distance, env_ids, include_robot):
        distance, ground = query(origins, directions, max_distance, env_ids, include_robot=include_robot)
        rays.update(origins=origins, directions=directions, distance=distance, ground=ground)
        return distance, ground

    _, local_axes = sim.resolve_scan_mounts(("scan_rf", "scan_lf", "scan_rh", "scan_lh"))
    def frame():
        state = sim.get_state()
        q = state.qpos[0, sim.model_context.base_quat_qpos_ids].cpu().numpy()
        local = local_axes.cpu().numpy()
        cross = 2 * np.cross(q[1:], local)
        axes = local + q[0] * cross + np.cross(q[1:], cross)
        return draw_rays(*(v[0].cpu().numpy() for v in rays.values()), axes, np.pi/2, "Terrain scan")

    with patch.object(sim, "query_surface_rays", capture):
        frame().save(output / "scan_geometry.png")
        if play:
            import tkinter as tk
            from PIL import ImageTk
            window = tk.Tk()
            panel = tk.Label(window)
            panel.pack()
            action = local_axes.new_zeros((env.num_envs, env.action_dim))
            def advance():
                env.step(action)
                image = ImageTk.PhotoImage(frame())
                panel.configure(image=image)
                panel.image = image
                window.after(50, advance)
            advance()
            window.mainloop()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backend", choices=["mujoco", "isaac_sim"])
    parser.add_argument("phase", choices=["source", "resume", "baseline", "benchmark", "plane", "slope", "geometry", "timing", "timing_slow", "timing_sync"])
    parser.add_argument("--output", type=Path, required=True)
    terrains = parser.add_mutually_exclusive_group()
    terrains.add_argument("--task-config", type=Path, help="Use an existing task YAML for ANYmal C acceptance")
    terrains.add_argument("--flat", action="store_true", help="Run ANYmal C on its original plane")
    terrains.add_argument("--fixed-slope", action="store_true", help="Use only slope tiles for ANYmal C acceptance")
    terrains.add_argument("--stairs", action="store_true", help="Use randomized stairs with an ANYmal C landing")
    parser.add_argument("--play-scan", action="store_true", help="Display live rays in the geometry phase")
    args = parser.parse_args()
    output = args.output.resolve() / args.backend
    output.mkdir(parents=True, exist_ok=True)
    isaac = args.backend == "isaac_sim"
    go1 = args.phase in ("plane", "slope")
    robot = "unitree_go1" if go1 else "anymal_c"
    suffix = "headless" if isaac else "rgb_array"
    sim = load_yaml(ROOT / f"configs/simulators/{args.backend}_{robot}_{suffix}.yaml")
    sim["render_mode"] = "rgb_array"
    task_name = "unitree_go1_standing" if go1 else "anymal_c_phase"
    task = load_yaml(ROOT / f"configs/tasks/locomotion_{task_name}.yaml")
    if args.task_config:
        if go1:
            parser.error("--task-config requires an ANYmal C phase")
        task = load_yaml(args.task_config)
    if args.flat:
        if args.phase not in ("source", "resume"):
            parser.error("--flat is for the ANYmal C source and resume phases")
        task["randomization_manager_config"]["terms"].clear()
    if args.stairs or args.fixed_slope:
        if go1:
            parser.error("Terrain overrides require an ANYmal C phase")
        terrain = task["randomization_manager_config"]["terms"]["terrain"]
        values = {"slope": {"max_slope": .3}} if args.fixed_slope else {"stairs": {
            "max_slope": .5, "min_tread_width": .18, "max_tread_width": .30,
        }}
        terrain["category"] = {"type": "Fixed", "params": {"values": values}}
        if args.fixed_slope and args.phase == "geometry":
            terrain["seed"] = 0  # The first two atlas variants have opposite signs.
    if go1:
        value = {} if args.phase == "plane" else {"max_slope": .3}
        task.setdefault("randomization_manager_config", {}).setdefault("terms", {})["terrain"] = {
            "category": {"type": "Fixed", "params": {"values": {args.phase: value}}},
            "patch_size": [4, 4], "resolution": .1, "spawn_size": [1.5, 1.2],
        }
    if args.phase == "geometry":
        task["randomization_manager_config"]["terms"]["friction"] = {
            "type": "Uniform", "params": {"factors": [.5, 1.2]}}
    if args.phase != "baseline":
        sim["simulator_state_manager_config"] = {"terms": {"foot_terrain_scan": {
            "mount_names": ["scan_rf", "scan_lf", "scan_rh", "scan_lh"],
            "reference_height": .27 if go1 else .5, "hit_mode": "visible_ground",
        }}}
        task["observation_manager_config"]["terms"].update(
            foot_terrain_scan_heights={"clip_range": [-1., .6]}, foot_terrain_scan_valid={})
    if args.phase == "timing":
        sim["frame_skip"] = 5
        sim["simulator_state_manager_config"]["terms"]["foot_terrain_scan"]["timing"] = {
            "sample_dt": round(3 * sim["sim_dt"], 12), "delay": round(4 * sim["sim_dt"], 12),
        }
    if args.phase == "timing_slow":
        sim["frame_skip"] = 5
        sim["simulator_state_manager_config"]["terms"]["foot_terrain_scan"]["timing"] = {
            "sample_dt": round(13 * sim["sim_dt"], 12), "delay": round(6 * sim["sim_dt"], 12),
        }
    if args.phase == "timing_sync":
        sim["simulator_state_manager_config"]["terms"]["foot_terrain_scan"]["timing"] = {
            "sample_dt": round(sim["frame_skip"] * sim["sim_dt"], 12),
        }
    def config(name, data):
        path = output / (name + ".yaml")
        path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
        return path
    component = Component(None,
        ComponentInfo("ppo", ROOT / "configs/algorithms/ppo_num_batch_4.yaml"),
        ComponentInfo("actor_critic", ROOT / "configs/policies/actor_critic_direct_actuation.yaml"),
        ComponentInfo("vector_env", config("env", {"num_envs": 4, "max_episode_steps": 32})),
        ComponentInfo(args.backend, config("sim", sim)), ComponentInfo("locomotion", config("task", task)))
    torch.manual_seed(5)
    torch.set_num_threads(4)
    device = torch.device("cuda:0" if isaac else "cpu")
    ctx = RuntimeContext(device, torch.float32, 4, 5, False, ROOT, output)
    checkpoint = output / "scan.pt"
    runner = configure(ctx, component, 2 if args.phase == "resume" else 1,
                       checkpoint if args.phase == "resume" else None)
    record = {}
    try:
        env = runner.environment
        obs = env.reset()
        if args.stairs:
            record.update(verify_stair_surfaces(env, isaac))
        if args.fixed_slope:
            record.update(verify_slope_surfaces(env))
            if args.phase == "geometry":
                central_heights = record["slope_centre_heights"]
                assert min(central_heights) < 0 < max(central_heights)
        if args.phase == "resume":
            state = env.simulator.get_state()
            expected = torch.load(output / "reset_scan.pt", map_location=device, weights_only=True)
            torch.testing.assert_close(state.foot_terrain_scan_heights, expected[0], atol=5e-5, rtol=0.)
            torch.testing.assert_close(state.foot_terrain_scan_valid, expected[1])
        if args.phase == "geometry":
            record.update(verify_geometry(env, isaac, output, args.play_scan))
        if args.phase == "timing":
            record.update(verify_timing(env, obs))
        if args.phase == "timing_slow":
            record.update(verify_slow_timing(env, obs))
        if args.phase == "timing_sync":
            record.update(verify_synchronous_timing(env, obs))
        action = obs.new_zeros((4, env.action_dim))
        for warmup_step in range(4):
            _, _, reward, terminated, truncated, _ = env.step(action)
            if args.stairs and args.phase != "geometry" and warmup_step == 0:
                assert torch.isfinite(reward).all()
                assert not (terminated | truncated).any(), "Stair spawn ended on the first control step"
            if isaac:
                free, total = torch.cuda.mem_get_info(device)
                record["sampled_device_used_bytes"] = max(record.get("sampled_device_used_bytes", 0), total - free)
        if isaac:
            torch.cuda.synchronize()
        start = perf_counter()
        for _ in range(24):
            obs, *_ = env.step(action)
            assert torch.isfinite(obs).all()
        if isaac:
            torch.cuda.synchronize()
            record["peak_torch_cuda_bytes"] = torch.cuda.max_memory_allocated()
        record["environment_steps_per_second"] = 96 / (perf_counter() - start)
        record["obs_dim"] = obs.shape[1]
        if args.phase in ("source", "resume"):
            checker = VerifyFinite(runner)
            runner.callbacks.append(checker)
            before = [p.detach().clone() for p in runner.algorithm.policy.parameters()]
            runner.train()
            assert checker.updates and any(not torch.equal(p, old) for p, old in zip(runner.algorithm.policy.parameters(), before))
            if args.phase == "source":
                runner.save(checkpoint)
                saved = torch.load(checkpoint, map_location=device, weights_only=False)
                env.load_checkpoint_state_dict(saved["runner"]["environment"])
                env.reset()
                state = env.simulator.get_state()
                torch.save((state.foot_terrain_scan_heights, state.foot_terrain_scan_valid),
                           output / "reset_scan.pt")
            runner.test(num_episodes=4)
            if args.phase == "source":
                runner.play(num_steps=4, formats="gif", num_plays=1, mode="configured")
                assert list(output.rglob("*.gif"))
        print(record, flush=True)
    finally:
        runner.close()
    (output / (args.phase + ".json")).write_text(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()

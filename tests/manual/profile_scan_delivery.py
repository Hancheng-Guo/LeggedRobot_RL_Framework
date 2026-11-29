"""Profile one native scan configuration per process; write JSON only after shutdown."""
import argparse
import ctypes
import json
from pathlib import Path
import sys
from statistics import median
from time import perf_counter
from unittest.mock import patch

import torch
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from verify_command_curriculum import VerifyFinite, configure
from utils import Component, ComponentInfo, RuntimeContext, load_yaml


def example(args, output):
    isaac = args.backend == "isaac_sim"
    robot = args.robot
    suffix = "headless" if isaac else "rgb_array"
    sim = load_yaml(ROOT / f"configs/simulators/{args.backend}_{robot}_{suffix}.yaml")
    sim["render_mode"] = None
    task_name = "anymal_c_phase" if robot == "anymal_c" else "unitree_go1_standing"
    task = load_yaml(ROOT / f"configs/tasks/locomotion_{task_name}.yaml")
    if args.scene == "flat":
        task.get("randomization_manager_config", {}).get("terms", {}).pop("terrain", None)
    if args.mode != "off":
        scan = load_yaml(Path(__file__).resolve().parent / "configs" / "foot_terrain_scan" / f"{robot}.yaml")
        scan["hit_mode"] = args.mode
        if args.perception:
            scan["timing"] = dict(sample_dt=.05, delay=.012, max_age=.10)
        sim["simulator_state_manager_config"] = {"terms": {"foot_terrain_scan": scan}}
        task["observation_manager_config"]["terms"].update(
            foot_terrain_scan_heights={"clip_range": [-1., .6]}, foot_terrain_scan_valid={})
    def write(name, data):
        path = output / (name + ".yaml")
        path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf8")
        return path
    return Component(
        runner=None,
        algorithm=ComponentInfo("ppo", ROOT / "configs/algorithms/ppo_num_batch_4.yaml"),
        policy=ComponentInfo("actor_critic", ROOT / "configs/policies/actor_critic_direct_actuation.yaml"),
        environment=ComponentInfo("vector_env", write("env", {"num_envs": args.envs, "max_episode_steps": 32})),
        simulator=ComponentInfo(args.backend, write("sim", sim)),
        task=ComponentInfo("locomotion", write("task", task)),
    )


def peak_rss_mib():
    if sys.platform != "win32":
        import resource
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return peak / (2**20 if sys.platform == "darwin" else 1024)
    from ctypes import wintypes
    class ProcessMemoryCounters(ctypes.Structure):
        _fields_ = [("size", wintypes.DWORD), ("faults", wintypes.DWORD),
                    ("peak_working_set", ctypes.c_size_t), ("remaining", ctypes.c_size_t * 7)]
    counters = ProcessMemoryCounters()
    counters.size = ctypes.sizeof(counters)
    if not ctypes.windll.psapi.GetProcessMemoryInfo(
        wintypes.HANDLE(-1), ctypes.byref(counters), counters.size
    ):
        raise ctypes.WinError()
    return counters.peak_working_set / 2**20


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def ray_cost(sim, device, backend):
    inputs = {}
    native = sim.query_surface_rays
    def capture(**kwargs):
        inputs.update(kwargs)
        return native(**kwargs)
    with patch.object(sim, "query_surface_rays", capture):
        sim.get_state()
    samples = []
    for _ in range(5):
        sync(device)
        start = perf_counter()
        native(**inputs)
        sync(device)
        samples.append(1000 * (perf_counter() - start))
    metrics = {"ray_batch_ms": median(samples)}
    if backend == "mujoco":
        import mujoco
        times = []
        multiray = mujoco.mj_multiRay
        def timed(**kwargs):
            start = perf_counter()
            result = multiray(**kwargs)
            times.append((perf_counter() - start) * 1e6)
            return result
        with patch.object(mujoco, "mj_multiRay", timed):
            native(**inputs)
        metrics["active_mount_calls"] = len(times)
        if times:
            metrics["median_mount_us"] = median(times)
        if device.type == "cuda":
            # Isolate the same conversions and shapes as MujocoRayQuery outside the timed rollout.
            origins, directions = inputs["origins"], inputs["directions"]
            import numpy as np
            shape = directions.shape[:-1]
            distances, ground = np.zeros(shape), np.zeros(shape, dtype=bool)
            copies = []
            for _ in range(8):
                sync(device)
                start = perf_counter()
                origins.to("cpu", torch.float64).numpy()
                directions.to("cpu", torch.float64).contiguous().numpy()
                torch.as_tensor(distances, dtype=origins.dtype, device=device)
                torch.as_tensor(ground, device=device)
                sync(device)
                copies.append(1000 * (perf_counter() - start))
            metrics["transfer_roundtrip_ms"] = median(copies)
    return metrics


def perception(env, moving):
    sim = env.simulator
    buffer = sim.simulator_state_manager.terms["foot_terrain_scan"].frame_buffer
    frames, deliveries, ages, coverage = [], [], [], []
    last = -1
    initial = sim.get_state()
    pos0 = initial.qpos[:, :3].clone()
    standing = initial.qpos[:, sim.model_context.joint_qpos_ids].clone()
    displacement = 0.
    for step in range(30):
        target = standing
        if moving:
            phase = torch.arange(standing.shape[1], device=standing.device) + step * .35
            target = standing + .18 * torch.sin(phase)
        sim.step(target)
        state = sim.get_state()
        captured = buffer.captured[0].tolist()
        frames.extend(t for t in captured if t >= 0 and t not in frames)
        slot, fresh = buffer.latest(buffer.env_ids)
        if fresh[0]:
            tick = int(buffer.captured[0, slot[0]])
            ages.append((buffer.tick - tick) * sim.sim_dt)
            if tick != last:
                deliveries.append(ages[-1])
                last = tick
            coverage.append(state.foot_terrain_scan_valid.float().mean((0, 2)).tolist())
        displacement = max(displacement, (state.qpos[:, :3] - pos0).norm(dim=-1).max().item())
    frames.sort()
    assert len(frames) > 2 and coverage
    frequency = (len(frames) - 1) / ((frames[-1] - frames[0]) * sim.sim_dt)
    foot_valid = torch.tensor(coverage).mean(0)
    assert abs(frequency - 20) < .2
    assert min(deliveries) >= .012 - 1e-8
    assert max(deliveries) <= .012 + sim.control_dt + 1e-8
    assert max(ages) <= .10 and ((foot_valid > 0) & (foot_valid <= 1)).all()
    return {
        "measured_hz": frequency,
        "first_read_delay_ms": [1000 * min(deliveries), 1000 * max(deliveries)],
        "max_frame_age_ms": 1000 * max(ages),
        "foot_valid": foot_valid.tolist(),
        "max_base_displacement_m": displacement,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backend", choices=["mujoco", "isaac_sim"])
    parser.add_argument("mode", choices=["off", "ground_only", "first_surface", "visible_ground"])
    parser.add_argument("--envs", type=int, required=True)
    parser.add_argument("--robot", choices=["anymal_c", "unitree_go1"], default="anymal_c")
    parser.add_argument("--scene", choices=["configured", "flat"], default="configured")
    parser.add_argument("--device", choices=["cpu", "cuda"])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--perception", action="store_true")
    parser.add_argument("--train", type=int, default=0, metavar="ITERATIONS")
    args = parser.parse_args()
    if args.envs <= 0 or args.train < 0:
        parser.error("--envs must be positive and --train must be non-negative")
    if args.perception and args.mode == "off":
        parser.error("--perception requires an enabled scan")
    device = torch.device(args.device or ("cuda" if args.backend == "isaac_sim" else "cpu"))
    if device.type == "cuda":
        device = torch.device("cuda:0")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    component = example(args, output)
    ctx = RuntimeContext(device, torch.float32, 4, 5, False, ROOT, output)
    torch.manual_seed(5)
    torch.set_num_threads(4)
    start = perf_counter()
    runner = configure(ctx, component, max(1, args.train))
    try:
        env = runner.environment
        obs = env.reset()
        sync(device)
        result = dict(backend=args.backend, mode=args.mode, envs=args.envs, device=str(device),
                      robot=args.robot, scene=args.scene, init_s=perf_counter() - start)
        action = obs.new_zeros((args.envs, env.action_dim))
        if args.perception:
            result.update(perception(env, moving=args.scene != "flat"))
            env.reset()
        for _ in range(4):
            env.step(action)
        sync(device)
        start = perf_counter()
        for _ in range(24):
            obs, *_ = env.step(action)
            assert torch.isfinite(obs).all()
        sync(device)
        result["env_steps_s"] = 24 * args.envs / (perf_counter() - start)
        selected = torch.arange(args.envs, device=device) < max(1, args.envs // 16)
        samples = []
        for _ in range(3):
            sync(device)
            start = perf_counter()
            env._reset_done_envs(obs, selected, torch.zeros_like(selected))
            sync(device)
            samples.append(1000 * (perf_counter() - start))
        result["reset_ms"] = median(samples)
        if args.mode != "off" and not args.perception:
            result.update(ray_cost(env.simulator, device, args.backend))
        result["obs_dim"] = obs.shape[1]
        result["peak_rss_mib"] = peak_rss_mib()
        if device.type == "cuda":
            free, total = torch.cuda.mem_get_info(device)
            result.update(torch_peak_mib=torch.cuda.max_memory_allocated(device) / 2**20,
                          device_used_mib=(total - free) / 2**20)
        if args.train:
            before = [p.detach().clone() for p in runner.algorithm.policy.parameters()]
            checker = VerifyFinite(runner)
            runner.callbacks.append(checker)
            runner.train()
            assert checker.updates == args.train
            assert any(not torch.equal(old, p) for old, p in zip(before, runner.algorithm.policy.parameters()))
            runner.save(output / "scan.pt")
            result["ppo_updates"] = checker.updates
    finally:
        runner.close()
    (output / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()

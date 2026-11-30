"""Stage-six ANYmal C terrain timings. Run one backend and surface per process."""
import argparse
import json
import sys
from pathlib import Path
from statistics import mean
from time import perf_counter
from unittest.mock import patch

import torch
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from profile_scan_delivery import peak_rss_mib
from envs.vector_env import VectorEnv
from utils import Component, ComponentInfo, RuntimeContext, load_yaml


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backend", choices=["mujoco", "isaac_sim"])
    parser.add_argument("surface", choices=["flat", "mixed", "check"])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    isaac = args.backend == "isaac_sim"
    count = 1024 if isaac else 64
    if args.surface == "check":
        base = args.output / args.backend
        flat, mixed = [json.loads((base / s / "measurements.json").read_text())
                       for s in ("flat", "mixed")]
        for row in (flat, mixed):
            assert row["num_envs"] == count
            assert row["init_ms"] <= 180_000 and row["peak_rss_gib"] <= 16, row
            if isaac:
                assert row["device_used_gib"] <= 16, row
        ratio = mixed["env_steps_per_s"] / flat["env_steps_per_s"]
        print(f"{args.backend} mixed/flat throughput: {ratio:.1%}")
        assert ratio >= .50, ratio
        return
    device = torch.device("cuda:0" if isaac else "cpu")
    output = args.output / args.backend / args.surface
    output.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(5)
    torch.set_num_threads(4)
    ctx = RuntimeContext(device, torch.float32, 4, 5, False, ROOT, output)
    task = load_yaml(ROOT / "configs/tasks/locomotion_anymal_c_phase.yaml")
    terms = task["randomization_manager_config"]["terms"]
    if args.surface == "flat":
        terms.clear()
    else:
        terms["terrain"]["category"]["params"]["values"]["stairs"] = {
            "max_slope": .5, "min_tread_width": .18, "max_tread_width": .30,
        }
        terms["friction"] = {"type": "Uniform", "params": {"factors": [.5, 1.2]}}
    task_path = output / "task.yaml"
    task_path.write_text(yaml.safe_dump(task, sort_keys=False), encoding="utf-8")
    suffix = "headless" if isaac else "rgb_array"
    sim_path = ROOT / f"configs/simulators/{args.backend}_anymal_c_{suffix}.yaml"
    if not isaac:
        sim_config = load_yaml(sim_path)
        sim_config.update(playback_only_textures=True, step_workers=24)
        sim_path = output / "sim.yaml"
        sim_path.write_text(yaml.safe_dump(sim_config), encoding="utf-8")
    component = Component(None, None, None, None, ComponentInfo(args.backend, sim_path),
                          ComponentInfo("locomotion", task_path))
    def timed(fn):
        if isaac:
            torch.cuda.synchronize()
        start = perf_counter()
        value = fn()
        if isaac:
            torch.cuda.synchronize()
        return value, (perf_counter() - start) * 1000

    env = VectorEnv(ctx)
    report = {"num_envs": count, "backend": args.backend, "surface": args.surface}
    try:
        _, report["init_ms"] = timed(lambda: env.config_update(component, num_envs=count, max_episode_steps=1000))
        obs = env.reset()
        sim = env.simulator
        action = obs.new_zeros((count, env.action_dim))
        for _ in range(5):
            env.step(action)
        durations = []
        for _ in range(24):
            result, duration = timed(lambda: env.step(action))
            assert torch.isfinite(result[0]).all() and torch.isfinite(result[2]).all()
            durations.append(duration)
        report["env_steps_per_s"] = count * 1000 / mean(durations)
        ctrl = sim.get_state().ctrl
        report["physics_ms"] = mean(timed(lambda: sim.step(ctrl))[1] for _ in range(8))
        report["state_ms"] = mean(timed(sim.get_state)[1] for _ in range(8))
        ids = torch.tensor([sim.playback_env_index], device=device)
        env.set_training_mode(False)
        report["reuse_reset_ms"] = mean(timed(lambda: env._reset_envs(ids))[1] for _ in range(5))
        if args.surface == "mixed":
            report["snapshot_ms"] = mean(timed(lambda: sim.capture_reset_state(ids))[1] for _ in range(5))
        sim.prepare_playback("rgb_array")
        sim.render()
        report["render_ms"] = mean(timed(sim.render)[1] for _ in range(3))
        if args.surface == "mixed":
            env.set_training_mode(True)
            terrain = env.task.randomization_manager.terms["terrain"]
            terrain.request_reallocation(ids)
            _, report["switch_reset_ms"] = timed(lambda: env._reset_envs(ids))
            if isaac:
                frame, report["render_after_switch_ms"] = timed(sim.render)
            else:
                import mujoco
                upload = mujoco.mjr_uploadHField

                def measure_upload(*args):
                    _, report["upload_call_ms"] = timed(lambda: upload(*args))

                with patch.object(mujoco, "mjr_uploadHField", side_effect=measure_upload):
                    frame, report["render_after_switch_ms"] = timed(sim.render)
                assert "upload_call_ms" in report
            assert frame is not None and frame.std() > 0
        report["peak_rss_gib"] = peak_rss_mib() / 1024
        if isaac:
            free, total = torch.cuda.mem_get_info()
            report["device_used_gib"] = (total - free) / 2**30
    finally:
        env.close()
    (output / "measurements.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

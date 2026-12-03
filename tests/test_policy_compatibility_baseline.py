import math
from dataclasses import replace
from pathlib import Path

import pytest
import torch
import yaml

from rl.algorithms.ppo import PPO
from rl.policies import ConfigurableActorCritic
from rl.policies.modules.network import ConfigurableNetwork
from runners import OnPolicyRunner
from tools.render_policy_topology import render_policy
from utils import Component, ComponentInfo, load_yaml


ROOT = Path(__file__).resolve().parents[1]
ANYMAL_OBSERVATION_WIDTHS = {
    "base_linear_velocity": 3,
    "base_angular_velocity": 3,
    "base_height": 1,
    "projected_gravity": 3,
    "command": 11,
    "joint_position": 12,
    "joint_position_diff": 12,
    "joint_velocity": 12,
    "quadrupedal_gait_phase": 4,
    "foot_contact_state": 4,
    "foot_height": 4,
    "last_action": 48,
    "track_linear_velocity_x_error_integral_tanh": 1,
    "track_linear_velocity_y_error_integral_tanh": 1,
    "track_angular_velocity_z_error_integral_tanh": 1,
}


@pytest.mark.parametrize("recurrent", [False, True])
@pytest.mark.parametrize("end_flag", ["terminated", "truncated"])
def test_policy_rollout_baseline(runtime_context, tmp_path, recurrent, end_flag):
    policy_config = tmp_path / "policy.yaml"
    actor = [{"type": "linear", "in_features": 1, "out_features": 1}]
    if recurrent:
        actor = [
            {"name": "memory", "type": "gru", "input_size": 1, "hidden_size": 2},
            {"type": "linear", "in_features": 2, "out_features": 1},
        ]
    policy_config.write_text(yaml.safe_dump({
        "actor": actor,
        "critic": [{"type": "linear", "in_features": 1, "out_features": 1}],
        "distribution": {"type": "diagonal_gaussian"},
    }), encoding="utf-8")
    algorithm = PPO(runtime_context)
    ppo_config = load_yaml(ROOT / "configs/algorithms/ppo_num_batch_4.yaml")
    ppo_config.update(gamma=0.5, gae_lambda=0.0, num_mini_batches=2, advantage_norm=False)
    algorithm.config_update(
        Component(None, None, ComponentInfo("actor_critic", policy_config), None, None, None),
        obs_dim=1, action_dim=1, **ppo_config,
    )
    policy = algorithm.policy
    assert isinstance(policy, ConfigurableActorCritic)
    policy.train()
    obs = torch.tensor([[[1.0], [4.0]], [[2.0], [5.0]], [[8.0], [6.0]]])
    transition_obs = torch.tensor([[[2.0], [5.0]], [[3.0], [6.0]], [[9.0], [7.0]]])
    ended = torch.tensor([[False, False], [True, False], [False, False]])
    no_end = torch.zeros_like(ended)
    outputs = []
    with torch.no_grad(), torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(0)
        for parameter in policy.actor.parameters():
            parameter.fill_(0.25)
        policy.critic[0].weight.fill_(1)
        policy.critic[0].bias.zero_()
        if recurrent:
            algorithm.act(torch.tensor([[0.5], [3.0]]), deterministic=True)
            initial_state = policy.get_recurrent_state()["memory"]
            assert torch.all(initial_state != 0)

        for step, step_obs in enumerate(obs):
            output = algorithm.act(step_obs)
            outputs.append(output)
            algorithm.process_transition(
                obs=step_obs,
                policy_output=output,
                reward=torch.zeros(2),
                next_obs=transition_obs[step],
                terminated=(ended if end_flag == "terminated" else no_end)[step],
                truncated=(ended if end_flag == "truncated" else no_end)[step],
            )
        algorithm.compute_returns(transition_obs[-1])

    expected_returns = torch.tensor([
        [1.0, 2.5],
        [0.0 if end_flag == "terminated" else 1.5, 3.0],
        [4.5, 3.5],
    ])
    rollout = algorithm.storage.tensors()
    torch.testing.assert_close(rollout.next_obs, transition_obs)
    assert torch.equal(getattr(rollout, end_flag), ended)
    other_flag = "truncated" if end_flag == "terminated" else "terminated"
    assert torch.equal(getattr(rollout, other_flag), no_end)
    actions = torch.stack([output.action for output in outputs])
    log_probs = torch.stack([output.log_prob for output in outputs])
    assert log_probs.unique().numel() == log_probs.numel()
    if recurrent:
        assert rollout.recurrent_states is not None
        torch.testing.assert_close(rollout.recurrent_states["memory"][2, 0], torch.zeros(2))
        assert torch.count_nonzero(rollout.recurrent_states["memory"][2, 1]) == 2

    seen_indices = []
    for batch in algorithm.storage.mini_batches(2):
        # Recover source indices from unique observation IDs, independent of shuffle order.
        matches = batch.obs[..., 0, None] == obs.flatten()
        assert torch.all(matches.sum(dim=-1) == 1)
        indices = matches.long().argmax(dim=-1)
        seen_indices.append(indices.flatten())
        torch.testing.assert_close(batch.actions, actions.flatten(0, 1)[indices])
        torch.testing.assert_close(batch.old_log_probs, log_probs.flatten()[indices])
        torch.testing.assert_close(batch.old_values, obs.flatten()[indices])
        torch.testing.assert_close(batch.returns, expected_returns.flatten()[indices])
        torch.testing.assert_close(batch.advantages, batch.returns - batch.old_values)
        if recurrent:
            env = int(indices[0, 0])
            assert torch.equal(indices[:, 0], torch.arange(env, 6, 2))
            assert batch.initial_recurrent_state is not None
            assert batch.reset_mask is not None
            torch.testing.assert_close(
                batch.initial_recurrent_state["memory"], initial_state[env:env + 1],
            )
            assert batch.reset_mask[:, 0].tolist() == [False, False, env == 0]
            replay, final_state = policy.evaluate_recurrent_sequences(
                obs=batch.obs, actions=batch.actions,
                initial_state=batch.initial_recurrent_state, reset_mask=batch.reset_mask,
            )
            torch.testing.assert_close(replay.log_prob, batch.old_log_probs)
            torch.testing.assert_close(
                final_state["memory"], policy.get_recurrent_state()["memory"][env:env + 1],
            )
    assert torch.equal(torch.cat(seen_indices).sort().values, torch.arange(6))


def anymal_c_component(tmp_path, scan_enabled, *, scan_height_scale=1.0):
    config_dir = ROOT / "configs"
    experiment = load_yaml(config_dir / "anymal_c_mujoco_cpu_velocity_phase.yaml")
    components = {}
    for name, (entry,) in experiment["component"].items():
        folder = "policies" if name == "policy" else f"{name}s"
        components[name] = ComponentInfo(
            entry["type"], config_dir / folder / f"{entry['config']}.yaml",
        )
    simulator = load_yaml(components["simulator"].config)
    simulator.update(
        model_path=str(ROOT / Path(simulator["model_path"].replace("\\", "/"))),
        render_mode=None,
        step_workers=1,
    )
    task = load_yaml(components["task"].config)
    if scan_enabled:
        scan = load_yaml(ROOT / "tests/manual/configs/foot_terrain_scan/anymal_c.yaml")
        simulator["simulator_state_manager_config"] = {"terms": {"foot_terrain_scan": scan}}
        task["observation_manager_config"]["terms"].update(
            foot_terrain_scan_heights={"clip_range": [-1.0, 0.6], "scale": scan_height_scale},
            foot_terrain_scan_valid={},
        )
    for name, data in (
        ("environment", {"num_envs": 2, "max_episode_steps": 3}),
        ("simulator", simulator),
        ("task", task),
    ):
        path = tmp_path / f"{name}.yaml"
        path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
        components[name] = ComponentInfo(components[name].type, path)
    return Component(**components)


@pytest.mark.mujoco
@pytest.mark.parametrize("scan_enabled", [False, True], ids=["default", "scan"])
def test_anymal_c_policy_baseline(runtime_context, tmp_path, monkeypatch, scan_enabled):
    pytest.importorskip("mujoco")
    component = anymal_c_component(tmp_path, scan_enabled)
    runner = OnPolicyRunner(runtime_context)
    resumed = OnPolicyRunner(runtime_context)
    try:
        runner.config_update(component, max_iterations=1, rollout_length=4, stage_index=0)
        env = runner.environment
        actual_obs = env.reset()
        slices = env.observation_slices
        widths = dict(ANYMAL_OBSERVATION_WIDTHS)
        if scan_enabled:
            widths.update(foot_terrain_scan_heights=244, foot_terrain_scan_valid=244)
        assert list(slices) == list(widths)
        offset = 0
        for key, width in widths.items():
            assert slices[key] == slice(offset, offset + width)
            offset += width
        assert actual_obs.shape == (2, offset)
        assert env.observation_dim == offset
        assert env.action_dim == 12

        if scan_enabled:
            scan_keys = ("foot_terrain_scan_heights", "foot_terrain_scan_valid")
            model = env.simulator.model_context
            assert [model.geom_names[i] for i in model.foot_geom_ids.tolist()] == [
                "RF", "LF", "RH", "LH",
            ]
            state = env.simulator.get_state()
            torch.testing.assert_close(
                actual_obs[:, slices[scan_keys[0]]],
                state.foot_terrain_scan_heights.flatten(1).clamp(-1.0, 0.6),
            )
            torch.testing.assert_close(
                actual_obs[:, slices[scan_keys[1]]],
                state.foot_terrain_scan_valid.flatten(1).to(actual_obs),
            )
            assert state.foot_terrain_scan_valid.any()
            branch = ConfigurableNetwork(
                [{"type": "identity", "inputs": ["obs." + key for key in scan_keys]}],
                variables={"obs_dim": env.observation_dim},
                input_slices=slices,
            )
            numbered = torch.arange(2 * env.observation_dim).reshape_as(actual_obs)
            selected = branch(numbered)
            assert selected.shape == (2, 488)
            torch.testing.assert_close(
                selected, torch.cat([numbered[:, slices[key]] for key in scan_keys], dim=-1),
            )

        policy = runner.algorithm.policy
        with torch.no_grad():
            for network in (policy.actor, policy.critic):
                for parameter in network.parameters():
                    parameter.zero_()
                for layer in (network[0], network[2]):
                    layer.weight[:2, :2] = torch.eye(2)
            policy.actor[4].weight[0, 0] = 0.5
            policy.actor[4].weight[1, 1] = -0.5
            policy.critic[4].weight[0, :2] = torch.tensor([1.0, -2.0])
        fixed_obs = torch.zeros_like(actual_obs)
        fixed_obs[:, :2] = torch.tensor([[0.5, 1.0], [-math.log(2.0), 0.25]])
        # ELU(-log(2)) = -0.5, then the second ELU gives exp(-0.5) - 1.
        negative_feature = math.expm1(-0.5)
        expected_action = torch.zeros(2, 12)
        expected_action[:, :2] = torch.tensor([
            [0.25, -0.5], [0.5 * negative_feature, -0.125],
        ])
        fixed_action = expected_action.clone()
        fixed_action[:, :2] += torch.tensor([0.25, -0.5])
        normal_at_mean = -12 * math.log(0.5 * math.sqrt(2 * math.pi))
        with torch.no_grad():
            output = policy.act(fixed_obs, deterministic=True)
            evaluation = policy.evaluate_actions(fixed_obs, fixed_action)
            assert torch.isfinite(policy.act(actual_obs, deterministic=True).action).all()
        torch.testing.assert_close(output.action, expected_action)
        torch.testing.assert_close(output.value, torch.tensor([-1.5, negative_feature - 0.5]))
        torch.testing.assert_close(output.log_prob, torch.full((2,), normal_at_mean))
        torch.testing.assert_close(evaluation.log_prob, torch.full((2,), normal_at_mean - 0.625))

        if not scan_enabled:
            observations = []
            step = env.step
            compute_returns = runner.algorithm.compute_returns

            def record_step(action):
                result = step(action)
                observations.append((result[0].clone(), result[1].clone()))
                return result

            def check_observations(last_obs):
                next_obs, transition_obs = zip(*observations, strict=True)
                rollout = runner.algorithm.storage.tensors()
                torch.testing.assert_close(rollout.next_obs, torch.stack(transition_obs))
                torch.testing.assert_close(rollout.obs[1:], torch.stack(next_obs[:-1]))
                torch.testing.assert_close(last_obs, next_obs[-1])
                assert any(
                    not torch.equal(reset, terminal)
                    for reset, terminal in observations[:-1]
                )
                compute_returns(last_obs)

            with monkeypatch.context() as patch:
                patch.setattr(env, "step", record_step)
                patch.setattr(runner.algorithm, "compute_returns", check_observations)
                runner.train()
            assert runner.current_iteration == 0
            optimizer = runner.algorithm.optimizer
            assert optimizer.state
            checkpoint = runner.save(tmp_path / "baseline.pt")
            resumed.prepare_checkpoint_load(checkpoint)
            resumed.config_update(component, max_iterations=2, rollout_length=4, stage_index=0)
            resumed.load()
            assert resumed.current_iteration == runner.current_iteration
            torch.testing.assert_close(resumed.algorithm.optimizer.state_dict(), optimizer.state_dict())
            with torch.no_grad():
                before = policy.act(fixed_obs, deterministic=True)
                restored_policy = resumed.algorithm.policy
                after = restored_policy.act(fixed_obs, deterministic=True)
                torch.testing.assert_close(
                    restored_policy.evaluate_actions(fixed_obs, fixed_action).log_prob,
                    policy.evaluate_actions(fixed_obs, fixed_action).log_prob,
                )
            for field in ("action", "value", "log_prob"):
                torch.testing.assert_close(getattr(after, field), getattr(before, field))
            resumed.train()
            assert resumed.current_iteration == 1
    finally:
        resumed.close()
        runner.close()


@pytest.mark.mujoco
def test_anymal_c_hex_terrain_policy(runtime_context, tmp_path):
    pytest.importorskip("mujoco")
    component = replace(
        anymal_c_component(tmp_path, scan_enabled=True, scan_height_scale=0.5),
        policy=ComponentInfo("actor_critic", ROOT / "tests/configs/actor_critic_hex_terrain.yaml"),
    )
    runner = OnPolicyRunner(runtime_context)
    try:
        runner.config_update(component, max_iterations=1, rollout_length=4, stage_index=0)
        env = runner.environment
        policy = runner.algorithm.policy
        scan = env.simulator.simulator_state_manager.terms["foot_terrain_scan"]
        encoder = policy.actor.get_submodule("g_e")
        assert encoder.get_extra_state()["axial_coordinates"] == scan.axial_coordinates
        assert encoder.layers == 4
        topology = render_policy(load_yaml(component.policy.config), {
            "obs_dim": env.observation_dim,
            "action_dim": env.action_dim,
            "observation_slices": {
                name: [extent.start, extent.stop] for name, extent in env.observation_slices.items()
            },
        }, networks=(policy.actor, policy.critic))
        assert f"g_e\n**hex_conv**\n{encoder.in_features} → {encoder.out_features}" in topology
        assert f"**linear**\n{env.observation_dim} → 256" in topology
        assert f"**linear**\n128 → {policy.actor.output_features}" in topology
        model = env.simulator.model_context
        height_term = env.task.observation_manager.terms["foot_terrain_scan_heights"]
        contract = height_term.checkpoint_state_dict()
        assert contract["scale"] == 0.5
        scan_layout = contract["scan_layout"]
        assert scan_layout == scan.checkpoint_state_dict()["scan"]
        assert scan_layout["feet"] == tuple(model.geom_names[i] for i in model.foot_geom_ids.tolist())
        assert scan_layout["axial_coordinates"] == scan.axial_coordinates
        assert scan_layout["spacing"] == 0.12
        height_term.validate_observation_contract(contract)
        validity_term = env.task.observation_manager.terms["foot_terrain_scan_valid"]
        validity_term.validate_observation_contract(validity_term.checkpoint_state_dict())
        torch.testing.assert_close(
            scan.offsets[1:7].norm(dim=-1), scan.offsets.new_full((6,), 0.12),
        )
        obs = env.reset()
        state = env.simulator.get_state()
        assert state.foot_terrain_scan_valid.any()
        with torch.no_grad():
            action, features = policy.actor_forward_with_outputs(
                obs, ["g_e", "terrain_activation", "terrain_features"],
            )
            scan_block = torch.cat((
                state.foot_terrain_scan_heights.flatten(1).clamp(-1, 0.6) * height_term.scale,
                state.foot_terrain_scan_valid.flatten(1).to(obs),
            ), dim=-1)
            torch.testing.assert_close(features["g_e"], encoder(scan_block))
            assert features["g_e"].shape == (2, 4 * 61 * 16)
            torch.testing.assert_close(
                features["terrain_activation"], torch.nn.functional.elu(features["g_e"]),
            )
            projection = policy.actor.get_submodule("terrain_features")
            assert features["terrain_features"].shape == (2, 128)
            torch.testing.assert_close(
                features["terrain_features"], projection(features["terrain_activation"]),
            )
            assert features["g_e"].device == action.device == obs.device
            assert action.shape == (2, 12)
            assert torch.isfinite(action).all()

        policy.save_module_artifacts(tmp_path / "modules")
        artifact = torch.load(tmp_path / "modules" / "actor" / "g_e.pt", weights_only=True)
        restored_config = load_yaml(component.policy.config)
        restored_config["actor"][0] = {
            "type": "g_e",
            "inputs": restored_config["actor"][0]["inputs"],
        }
        restored = ConfigurableActorCritic(runtime_context)
        restored.config_update(
            component=component, obs_dim=env.observation_dim, action_dim=env.action_dim,
            observation_slices=env.observation_slices, module_artifacts={"actor.g_e": artifact},
            **restored_config,
        )
        with torch.no_grad():
            _, restored_features = restored.actor_forward_with_outputs(obs, "g_e")
            torch.testing.assert_close(restored_features["g_e"], features["g_e"])
    finally:
        runner.close()

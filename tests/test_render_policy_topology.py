from pathlib import Path

import pytest
import yaml

from tools import render_policy_topology
from tools.render_policy_topology import main, render_experiment, render_policy
from utils import load_yaml


ROOT = Path(__file__).resolve().parents[1]
DIRECT = ROOT / "configs/policies/actor_critic_direct_actuation.yaml"
HEX = ROOT / "tests/configs/actor_critic_hex_terrain.yaml"


def test_direct_policy_cli_writes_a_symbolic_network(tmp_path):
    output = tmp_path / "direct.md"
    main([str(DIRECT), "-o", str(output)])
    diagram = output.read_text(encoding="utf-8")

    config = yaml.safe_load(diagram.split("---\n")[1])["config"]
    assert config["layout"] == "elk"
    assert config["htmlLabels"] is False
    assert config["markdownAutoWrap"] is False
    assert config["flowchart"]["minNodeWidth"] == 0
    assert config["flowchart"]["padding"] == 10
    assert "themeCSS" not in config
    assert "---\nflowchart LR" in diagram
    assert "classDef default height:70.8px,y:-35.4px" in diagram
    assert "classDef dataNode height:70.8px,y:-35.4px" in diagram
    assert "classDef routing height:70.8px,y:-35.4px" in diagram
    assert 'subgraph actor["`**Actor**`"]' in diagram
    assert 'subgraph critic["`**Critic**`"]' in diagram
    assert diagram.index('obs("`Observations') < diagram.index("subgraph actor")
    assert "\n    obs --> actor_0\n    obs --> critic_0\n" in diagram
    for network in ("actor", "critic"):
        for index in range(4):
            assert f"{network}_{index} --> {network}_{index + 1}" in diagram
    assert '**linear**\nobs.shape → 256' in diagram
    assert 'actor_4["`**linear**\n128 → action.shape`"]' in diagram
    assert 'actor_4 --> distribution["`**diagonal_gaussian**\naction.shape → action.shape`"]' in diagram
    assert 'critic_4 --> value("`State value\n1`"):::dataNode' in diagram
    assert "\u2800" not in diagram


def test_policy_topology_shows_deterministic_action_output():
    policy = load_yaml(DIRECT)
    policy["distribution"] = {"type": "deterministic"}
    diagram = render_policy(policy, {"obs_dim": 120, "action_dim": 12})

    assert 'actor_4 --> distribution["`**deterministic**\n12 → 12`"]' in diagram
    assert "diagonal_gaussian" not in diagram


def test_cli_deletes_only_its_preview_on_enter(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(render_policy_topology, "_PROJECT_ROOT", tmp_path)
    preview_root = tmp_path / "temp"
    preview_root.mkdir()
    keep = preview_root / "keep.md"
    keep.write_text("keep", encoding="utf-8")
    inputs = iter(("text", ""))
    paths = []

    def read_input():
        (path,) = preview_root.glob("policy-topology-*/policy_topology.md")
        assert "```mermaid" in path.read_text(encoding="utf-8")
        paths.append(path)
        return next(inputs)

    monkeypatch.setattr("builtins.input", read_input)
    main([str(DIRECT)])

    preview = paths[0]
    assert paths == [preview, preview]
    output = capsys.readouterr().out
    assert f"Preview: {preview.relative_to(tmp_path).as_posix()}" in output
    assert "file:" not in output
    assert "Press Enter to delete the preview and exit." in output
    assert "Temporary preview deleted." in output
    assert not preview.parent.exists()
    assert keep.read_text(encoding="utf-8") == "keep"


def test_cli_cleans_up_preview_when_input_is_closed(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(render_policy_topology, "_PROJECT_ROOT", tmp_path)

    def stop_input():
        raise EOFError

    monkeypatch.setattr("builtins.input", stop_input)
    main([str(DIRECT)])

    assert "Preview: temp/policy-topology-" in capsys.readouterr().out
    assert not list((tmp_path / "temp").iterdir())


def test_hex_policy_dimensions_and_input_order(tmp_path, capsys):
    dimensions = tmp_path / "dimensions.yaml"
    dimensions.write_text(
        "obs_dim: 608\naction_dim: 12\nobservation_slices:\n"
        "  base_linear_velocity: [0, 3]\n"
        "  command: [10, 21]\n"
        "  foot_terrain_scan_heights: [120, 364]\n"
        "  foot_terrain_scan_valid: [364, 608]\n",
        encoding="utf-8",
    )
    main([str(HEX), "--dimensions", str(dimensions), "--stdout"])
    diagram = capsys.readouterr().out

    assert 'Observations\n608' in diagram
    assert 'g_e\n**hex_conv**\n488 → 3904`' in diagram
    assert 'terrain_features\n**linear**\n3904 → 128' in diagram
    assert 'hidden\n**linear**\n142 → 128' in diagram
    assert '**linear**\n128 → 12' in diagram
    assert 'actor_field_0("`obs.foot_terrain_scan_heights\n244`"):::dataNode' in diagram
    assert 'actor_field_1("`obs.foot_terrain_scan_valid\n244`"):::dataNode' in diagram
    assert 'actor_obs_split["`**Split**\n608 → [244,244,3,11]`"]:::routing' in diagram
    assert '\n    obs --> actor_obs_split\n    obs --> critic_0\n' in diagram
    assert 'actor_0_concat["`**Concat**\n[244,244] → 488`"]:::routing' in diagram
    assert 'actor_field_0 --> actor_0_concat' in diagram
    assert 'actor_field_1 --> actor_0_concat' in diagram
    assert 'actor_3_concat["`**Concat**\n[3,11,128] → 142`"]:::routing' in diagram
    assert 'actor_2 --> actor_3_concat' in diagram
    assert '-->|' not in diagram and 'grids' not in diagram

    config = load_yaml(HEX)
    config["actor"][0]["inputs"].reverse()
    swapped = render_policy(config, load_yaml(dimensions))
    assert 'actor_field_0("`obs.foot_terrain_scan_valid\n244`"):::dataNode' in swapped
    assert 'actor_field_1("`obs.foot_terrain_scan_heights\n244`"):::dataNode' in swapped
    assert 'actor_field_0 --> actor_0_concat' in swapped
    assert 'actor_field_1 --> actor_0_concat' in swapped
    assert '**hex_conv**\n488 → 3904' in swapped


def test_nested_network_shows_slices_branch_edges_and_gru_state():
    config = load_yaml(DIRECT)
    config["actor"] = [
        {"name": "wide", "type": "linear", "in_features": "obs.shape", "out_features": 8},
        {
            "name": "encoder",
            "type": "sequential",
            "inputs": ["wide[2:6]", "obs.cmd"],
            "modules": [
                {"name": "memory", "type": "gru", "input_size": "obs.shape",
                 "hidden_size": 4, "num_layers": 2},
                {"name": "encoded", "type": "elu"},
            ],
        },
        {
            "type": "linear",
            "inputs": ["encoder", "wide[0:2]"],
            "in_features": 6,
            "out_features": "action.shape",
        },
    ]
    dimensions = {"obs_dim": 8, "action_dim": 2, "observation_slices": {"cmd": [6, 8]}}
    diagram = render_policy(config, dimensions)

    assert 'subgraph actor_1["encoder · sequential"]' in diagram
    assert 'actor_1_input("`Input\n6`"):::dataNode' in diagram
    assert 'actor_0_split["`**Split**\n8 → [4,2]`"]:::routing' in diagram
    assert 'actor_0_split --> actor_1_slice_0("`wide[2:6]\n4`"):::dataNode' in diagram
    assert 'actor_1_slice_0 --> actor_1_concat' in diagram
    assert 'actor_field_0 --> actor_1_concat' in diagram
    assert 'actor_1_concat --> actor_1_input' in diagram
    assert 'actor_1_input --> actor_1_0' in diagram
    assert 'actor_1_0["`memory\n**gru**\n6 → 4, state 8`"]' in diagram
    assert 'actor_1_1 --> actor_2_concat' in diagram
    assert 'actor_0_split --> actor_2_slice_1("`wide[0:2]\n2`"):::dataNode' in diagram
    assert 'actor_2_slice_1 --> actor_2_concat' in diagram

    config["actor"][1]["modules"][0]["inputs"] = "obs.cmd"
    with pytest.raises(ValueError, match=r"actor\.encoder\.memory:.*Unknown observation field 'cmd'"):
        render_policy(config, dimensions)


def test_experiment_expands_previous_stage_policy_modules(tmp_path):
    initial = load_yaml(DIRECT)
    initial["actor"] = [
        {
            "name": "encoder",
            "type": "sequential",
            "modules": [{"type": "linear", "in_features": "obs.shape", "out_features": 4}],
        },
        {"type": "linear", "in_features": 4, "out_features": "action.shape"},
    ]
    next_stage = {**initial, "actor": [
        {"type": "encoder", "in_features": "obs.shape", "out_features": 4},
        {"type": "linear", "in_features": 4, "out_features": "action.shape"},
    ], "distribution": {"type": "deterministic"}}
    policy_entries = []
    for name, policy in (("first", initial), ("second", next_stage)):
        path = tmp_path / f"{name}.yaml"
        path.write_text(yaml.safe_dump(policy), encoding="utf-8")
        policy_entries.append({"type": "actor_critic", "config_path": str(path)})
    config = {
        "stage": [{"learn": {}}, {"reuse": {}}, {"continue": {}}],
        "component": {"policy": policy_entries},
    }
    markdown = render_experiment(config, ROOT, {"obs_dim": 8, "action_dim": 2}, layout="dagre")
    assert markdown.count("```mermaid") == 3
    assert markdown.count("layout: dagre") == 3
    assert markdown.count('subgraph actor["`**Actor**`"]') == 3
    assert markdown.count('subgraph critic["`**Critic**`"]') == 3
    assert markdown.count('subgraph actor_0["encoder · sequential"]') == 3
    assert markdown.count('actor_0_0["`**linear**\n8 → 4`"]') == 3
    assert markdown.count('actor_1 --> distribution["`**diagonal_gaussian**\n2 → 2`"]') == 1
    assert markdown.count('actor_1 --> distribution["`**deterministic**\n2 → 2`"]') == 2
    assert "## 3. continue" in markdown
    assert "obs.shape" not in markdown and "action.shape" not in markdown


@pytest.mark.mujoco
def test_experiment_cli_gets_dimensions_from_anymal_environment(tmp_path, capsys, monkeypatch):
    pytest.importorskip("mujoco")
    monkeypatch.chdir(ROOT)
    experiment = load_yaml(ROOT / "configs/anymal_c_mujoco_cpu_velocity_phase.yaml")
    experiment["stage"].append({"fewer_observations": {}})
    task = load_yaml(ROOT / "configs/tasks/locomotion_anymal_c_phase.yaml")
    del task["observation_manager_config"]["terms"]["base_height"]
    task_path = tmp_path / "task.yaml"
    task_path.write_text(yaml.safe_dump(task, sort_keys=False), encoding="utf-8")
    experiment["component"]["task"].append({"type": "locomotion", "config_path": str(task_path)})
    experiment_path = tmp_path / "anymal_experiment.yaml"
    experiment_path.write_text(yaml.safe_dump(experiment, sort_keys=False), encoding="utf-8")
    main([str(experiment_path), "--stdout"])
    diagram = capsys.readouterr().out
    assert diagram.count("```mermaid") == 2
    assert "## 1. velocity_tracking" in diagram
    assert "## 2. fewer_observations" in diagram
    first, second = diagram.split("## 2. fewer_observations")
    assert 'actor_0["`**linear**\n120 → 256`"]' in first
    assert 'actor_0["`**linear**\n119 → 256`"]' in second
    assert diagram.count('actor_4["`**linear**\n128 → 12`"]') == 2


def test_invalid_reference_reports_network_module_and_input(tmp_path, capsys):
    broken = tmp_path / "broken.yaml"
    broken.write_text(
        "distribution: {type: diagonal_gaussian}\n"
        "actor: [{name: broken, type: elu, inputs: missing}]\n"
        "critic: [{type: linear, in_features: obs.shape, out_features: 1}]\n",
        encoding="utf-8",
    )
    output = tmp_path / "output.md"
    with pytest.raises(SystemExit) as error:
        main([str(broken), "-o", str(output)])
    assert error.value.code == 2
    assert "actor.broken:" in capsys.readouterr().err
    assert not output.exists()
    with pytest.raises(ValueError, match=r"actor\.broken:.*unavailable input 'missing'"):
        render_policy(load_yaml(broken))

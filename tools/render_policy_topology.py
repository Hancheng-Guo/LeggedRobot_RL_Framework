"""Render experiment stages and Actor-Critic policies as Mermaid diagrams."""

import argparse
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from html import escape
from inspect import signature
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import yaml

from rl.policies.modules import ConfigurableNetwork
from rl.policies.modules.terms.hex_conv import HexConv
from utils import Component, RuntimeContext, create_component, hex_layers_for_points, load_yaml


Width = int | str
_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_NODE_HEIGHT = 70.8  # Height of a three-line SVG label and its node padding.
_NODE_GEOMETRY = f"height:{_NODE_HEIGHT}px,y:{-_NODE_HEIGHT / 2}px"
_HEX_PARAMETERS = signature(HexConv).parameters
_SHAPE_PRESERVING = frozenset({
    "relu", "tanh", "elu", "gelu", "silu", "layer_norm", "dropout", "identity",
})


@dataclass(frozen=True, slots=True)
class _Endpoint:
    id: str
    width: Width


def _positive_width(value: Any, name: str) -> int:
    if type(value) is not int or value <= 0:
        raise ValueError(f"{name} must be a positive integer.")
    return value


def _label(text: str) -> str:
    return escape(" ".join(text.splitlines()), quote=True)


def _node_label(name: str, kind: str, shape: str) -> str:
    rows = [_label(name), f"**{_label(kind)}**" if kind else "", _label(shape)]
    label = "\n".join(row for row in rows if row)
    return f"`{label}`"


def _data_node(node: str, name: str, width: Width) -> str:
    return f'{node}("{_node_label(name, "", str(width))}"):::dataNode'


def _input_width(endpoint: _Endpoint, source: str, extent: slice | None) -> Width:
    if extent is None:
        return endpoint.width
    if isinstance(endpoint.width, int) and extent.stop > endpoint.width:
        raise ValueError(
            f"Input slice {source}[{extent.start}:{extent.stop}] "
            f"exceeds its {endpoint.width} available features."
        )
    return extent.stop - extent.start


def _dimension_parameters(
    config: Mapping[str, Any], variables: Mapping[str, Width],
) -> dict[str, Any]:
    inline = {key: value for key, value in config.items() if key not in {"type", "params"}}
    nested = config.get("params", {})
    if not isinstance(nested, Mapping):
        raise ValueError("Module 'params' must be a mapping.")
    duplicate = sorted(inline.keys() & nested.keys())
    if duplicate:
        raise ValueError(f"Duplicate module parameters: {', '.join(duplicate)}.")
    return {
        name: variables.get(value, value) if isinstance(value, str) else value
        for name, value in (inline | dict(nested)).items()
    }


def _layer_width(
    kind: str, params: Mapping[str, Any], widths: Sequence[Width], merged: Width,
) -> tuple[Width, str]:
    """Describe the widths of built-in layers without constructing them."""
    if kind == "gru":
        hidden = params.get("hidden_size", "?")
        layers = params.get("num_layers", 1)
        if type(hidden) is int and type(layers) is int:
            state = hidden * layers
        else:
            state = f"{layers} × {hidden}"
        return hidden, f", state {state}"
    if kind in _SHAPE_PRESERVING:
        return merged, ""
    if kind == "add":
        known = {width for width in widths if isinstance(width, int)}
        if len(widths) < 2 or len(known) > 1:
            raise ValueError("Add needs at least two inputs of equal width.")
        return next(iter(known), widths[0]), ""
    if kind == "hex_conv":
        grids = params.get("grid_count", _HEX_PARAMETERS["grid_count"].default)
        channels = params.get("channels", _HEX_PARAMETERS["channels"].default)
        for name, value in (("grid_count", grids), ("channels", channels)):
            if not isinstance(value, str):
                _positive_width(value, name)
        known = {width for width in widths if isinstance(width, int)}
        if len(widths) != 2 or len(known) > 1:
            raise ValueError("Hex convolution needs value and validity inputs of equal width.")
        if not known or not isinstance(grids, int):
            return "?", ""
        block = known.pop()
        points, remainder = divmod(block, grids)
        if remainder:
            raise ValueError(f"Hex convolution input width {block} is not divisible by grid_count {grids}.")
        hex_layers_for_points(points)
        width = block * channels if isinstance(channels, int) else f"{block} × {channels}"
        return width, ""
    return params.get("out_features", "?"), ""


class _MermaidGraph:
    def __init__(
        self, observation_width: Width, field_widths: Mapping[str, int], layout: str,
    ):
        self.observation_width = observation_width
        self.field_widths = field_widths
        self.inputs: dict[str, _Endpoint] = {}
        self.header = [
            "---",
            "config:",
            f"  layout: {layout}",
            "  htmlLabels: false",
            "  markdownAutoWrap: false",
            "  flowchart:",
            "    minNodeWidth: 0",
            "    padding: 10",
            "    wrappingWidth: 1000",
            "---",
            "flowchart LR",
        ]
        self.lines: list[str] = []
        self.observation_edges: list[str] = []
        self.splits: dict[str, tuple[_Endpoint, dict[str, Width]]] = {}

    def _add_edge(self, source: str, target: str, lines: list[str]) -> None:
        if source == "obs":
            self.observation_edges.append(f"    obs --> {target}")
        else:
            lines.append(f"        {source} --> {target}")

    def _split(self, source: _Endpoint, label: str, width: Width, lane: str) -> str:
        split_id = f"{lane}_obs_split" if source.id == "obs" else f"{source.id}_split"
        _, widths = self.splits.setdefault(split_id, (source, {}))
        widths[label] = width
        return split_id

    def _split_lines(self) -> list[str]:
        lines = []
        for split_id, (source, widths) in self.splits.items():
            parts = ",".join(map(str, widths.values()))
            label = _node_label("", "Split", f"{source.width} → [{parts}]")
            lines.append(f'        {split_id}["{label}"]:::routing')
            self._add_edge(source.id, split_id, lines)
        return lines

    def _observation_field(self, source: str, group: str) -> _Endpoint:
        if source not in self.inputs:
            field = source.removeprefix("obs.")
            width: Width = self.field_widths[field] if field in self.field_widths else f"{source}.shape"
            self.inputs[source] = _Endpoint(f"{group}_field_{len(self.inputs)}", width)
        return self.inputs[source]

    def add_branch(
        self, modules: Any, group: str, title: str, fields: Mapping[str, int] | None,
        variables: Mapping[str, Width], actual: ConfigurableNetwork | None,
    ) -> _Endpoint:
        self.inputs.clear()
        self.splits.clear()
        root = _Endpoint("obs", self.observation_width)
        output = self._add_network(modules, group, title, root, fields, variables, group, actual)
        field_lines = []
        for name, endpoint in self.inputs.items():
            split = self._split(root, name, endpoint.width, group)
            field_lines.extend([
                f"        {_data_node(endpoint.id, name, endpoint.width)}",
                f"        {split} --> {endpoint.id}",
            ])
        self.lines[-1:-1] = [*self._split_lines(), *field_lines]
        return output

    def _add_network(
        self,
        modules: Any,
        group: str,
        title: str,
        root: _Endpoint,
        fields: Mapping[str, int] | None,
        variables: Mapping[str, Width],
        path: str,
        actual: ConfigurableNetwork | None = None,
    ) -> _Endpoint:
        try:
            ConfigurableNetwork.validate_module_configs(modules)
        except (ValueError, TypeError) as error:
            raise ValueError(f"{path}: {error}") from error

        label = _label(title)
        if root.id == "obs":
            label = f"`**{label}**`"
        self.lines.append(f'    subgraph {group}["{label}"]')
        self.lines.append("        direction LR")
        if root.id != "obs":
            self.lines.append(f"        {_data_node(root.id, 'Input', root.width)}")
        lane = path.split(".", 1)[0]
        local_variables = dict(variables)
        for alias in ("obs_dim", "obs.shape", "obs.shape[-1]"):
            local_variables[alias] = root.width
        outputs: dict[str, _Endpoint] = {"obs": root}
        previous = root
        actual_modules = list(actual.named_children()) if actual is not None else []
        for index, raw in enumerate(modules):
            module_path = f"{path}.{raw.get('name') or index}"
            try:
                if actual is None:
                    spec = ConfigurableNetwork.parse_module_spec(
                        raw, index, outputs.keys(), artifacts={}, observation_fields=fields,
                    )
                    name, config, references = spec.name, spec.config, spec.inputs
                    named = raw.get("name") is not None
                    child = None
                    resolved_width = None
                else:
                    name, child = actual_modules[index]
                    info = actual.describe_module(name)
                    config, references = info.config, info.inputs
                    named = info.has_explicit_name
                    resolved_width = info.output_features
                    module_path = f"{path}.{name}"
                kind = config.get("type")
                if not isinstance(kind, str) or not kind:
                    raise ValueError("Module config requires a non-empty 'type'.")
                sources = []
                widths = []
                for reference in references:
                    source = reference.source
                    if source.startswith("obs."):
                        endpoint = self._observation_field(source, lane)
                    elif source == "$previous":
                        endpoint = previous
                    else:
                        endpoint = outputs[source]
                    sources.append(endpoint)
                    if reference.observation_slices:
                        widths.append(sum(
                            span.stop - span.start for span in reference.observation_slices
                        ))
                    elif reference.excluded_fields:
                        widths.append("obs_except.shape")
                    else:
                        widths.append(_input_width(endpoint, source, reference.feature_slice))
                merged: Width = widths[0]
                if len(widths) > 1:
                    merged = " + ".join(map(str, widths))
                    if all(isinstance(width, int) for width in widths):
                        merged = sum(width for width in widths if isinstance(width, int))

                node = f"{group}_{index}"
                title = f"{name} · {kind}" if named else kind
                if kind == "sequential":
                    unsupported = sorted(config.keys() - {"type", "modules"})
                    if unsupported:
                        raise ValueError(f"Unsupported sequential parameters: {', '.join(unsupported)}.")
                    incoming = _Endpoint(f"{node}_input", merged)
                    nested_fields = fields if (
                        sources == [root]
                        and references[0].feature_slice is None
                        and not references[0].excluded_fields
                    ) else {}
                    nested = child if isinstance(child, ConfigurableNetwork) else None
                    previous = self._add_network(
                        config.get("modules"), node, title, incoming,
                        nested_fields, local_variables, module_path, nested,
                    )
                else:
                    if resolved_width is None:
                        params = _dimension_parameters(
                            config, {**local_variables, "input.shape": merged},
                        )
                        width, details = _layer_width(kind, params, widths, merged)
                    else:
                        width = resolved_width
                        state_size = getattr(child, "state_size", None)
                        details = f", state {state_size}" if state_size is not None else ""
                    incoming = previous = _Endpoint(node, width)
                    label = _node_label(name if named else "", kind, f"{merged} → {width}{details}")
                    self.lines.append(f'        {node}["{label}"]')
                target = incoming.id
                if len(sources) > 1:
                    target = f"{node}_concat"
                    parts = ",".join(map(str, widths))
                    label = _node_label("", "Concat", f"[{parts}] → {merged}")
                    self.lines.append(f'        {target}["{label}"]:::routing')
                    self.lines.append(f"        {target} --> {incoming.id}")
                for position, (source, reference, width) in enumerate(zip(sources, references, widths)):
                    origin = source.id
                    if reference.excluded_fields:
                        fields_label = ", ".join(reference.excluded_fields)
                        label = f"obs_except({fields_label})"
                        split_id = self._split(source, label, width, lane)
                        origin = f"{node}_slice_{position}"
                        self.lines.append(f"        {split_id} --> {_data_node(origin, label, width)}")
                    elif reference.feature_slice is not None:
                        start, stop = reference.feature_slice.start, reference.feature_slice.stop
                        split_id = self._split(source, f"{start}:{stop}", width, lane)
                        origin = f"{node}_slice_{position}"
                        label = f"{reference.source}[{start}:{stop}]"
                        self.lines.append(f"        {split_id} --> {_data_node(origin, label, width)}")
                    self._add_edge(origin, target, self.lines)
            except (KeyError, TypeError, ValueError) as error:
                raise ValueError(f"{module_path}: {error}") from error
            outputs[name] = previous
            for suffix in ("out_features", "shape", "shape[-1]"):
                local_variables[f"{name}.{suffix}"] = previous.width

        self.lines.append("    end")
        return previous


def render_policy(
    config: Mapping[str, Any],
    dimensions: Mapping[str, Any] | None = None,
    *,
    layout: str = "elk",
    networks: tuple[ConfigurableNetwork, ConfigurableNetwork] | tuple[None, None] = (None, None),
) -> str:
    """Render the declared graph and any dimensions available from its inputs."""
    dimensions = dimensions or {}
    observation_width = dimensions.get("obs_dim", "obs.shape")
    if "obs_dim" in dimensions:
        _positive_width(observation_width, "obs_dim")
    action_width = dimensions.get("action_dim", "action.shape")
    if "action_dim" in dimensions:
        _positive_width(action_width, "action_dim")
    slices = dimensions.get("observation_slices", {})
    if not isinstance(slices, Mapping):
        raise ValueError("observation_slices must map field names to [start, stop].")
    field_widths = {}
    for field, extent in slices.items():
        if (
            not isinstance(field, str) or not field
            or not isinstance(extent, (list, tuple)) or len(extent) != 2
            or any(type(index) is not int for index in extent)
            or not 0 <= extent[0] < extent[1]
        ):
            raise ValueError(f"Observation field {field!r} requires an integer [start, stop] slice.")
        if isinstance(observation_width, int) and extent[1] > observation_width:
            raise ValueError(f"Observation field {field!r} exceeds obs_dim {observation_width}.")
        field_widths[field] = extent[1] - extent[0]

    distribution = config.get("distribution")
    if (
        not isinstance(distribution, Mapping)
        or not isinstance(distribution.get("type"), str)
        or not distribution["type"]
    ):
        raise ValueError("Policy distribution requires a 'type'.")
    variables = {
        "action_dim": action_width,
        "action.shape": action_width,
        "action.shape[-1]": action_width,
    }
    for field, width in field_widths.items():
        variables.setdefault(field, width)
        variables[f"obs.{field}.shape"] = width
        variables[f"obs.{field}.shape[-1]"] = width

    graph = _MermaidGraph(observation_width, field_widths, layout)
    fields = field_widths if "observation_slices" in dimensions else None
    actor = graph.add_branch(
        config.get("actor"), "actor", "Actor", fields, variables, networks[0],
    )
    critic = graph.add_branch(
        config.get("critic"), "critic", "Critic", fields, variables, networks[1],
    )

    inputs = [
        f"    {_data_node('obs', 'Observations', observation_width)}",
        f"    classDef default {_NODE_GEOMETRY}",
        f"    classDef dataNode {_NODE_GEOMETRY},rx:{_NODE_HEIGHT / 2}px,ry:{_NODE_HEIGHT / 2}px",
        f"    classDef routing {_NODE_GEOMETRY},stroke-dasharray: 5 4",
    ]
    distribution_label = _node_label("", distribution["type"], f"{actor.width} → {action_width}")
    ends = [
        f'    {actor.id} --> distribution["{distribution_label}"]',
        f"    {critic.id} --> {_data_node('value', 'State value', critic.width)}",
    ]
    return "\n".join([
        "# Policy topology", "", "```mermaid", *graph.header,
        *inputs, *graph.lines, *graph.observation_edges, *ends, "```", "",
    ])


def _experiment_stages(config: Mapping[str, Any], root: Path) -> list[tuple[str, Component]]:
    stages, components = config.get("stage"), config.get("component")
    if not isinstance(stages, list) or not stages or not isinstance(components, Mapping):
        raise ValueError("Experiment requires a non-empty stage list and a component mapping.")
    for name, entries in components.items():
        if (
            not isinstance(entries, list) or not 1 <= len(entries) <= len(stages)
            or any(not isinstance(entry, Mapping) for entry in entries)
        ):
            raise ValueError(f"Invalid experiment component list: {name!r}.")
    result = []
    for index, stage in enumerate(stages):
        if not isinstance(stage, Mapping) or len(stage) != 1:
            raise ValueError("Each stage must contain exactly one name.")
        name = next(iter(stage))
        if not isinstance(name, str) or not name:
            raise ValueError("Stage names must be non-empty strings.")
        resolved = {
            key: entries[min(index, len(entries) - 1)] for key, entries in components.items()
        }
        result.append((name, create_component(resolved, root)))
    return result


def _environment_dimensions(component: Component, context: RuntimeContext) -> dict[str, Any]:
    from envs import ENV_TYPE_MAP
    import torch

    if component.environment is None or component.simulator is None or component.task is None:
        raise ValueError("Experiment requires environment, simulator and task components.")
    env_config = load_yaml(component.environment.config)
    sim_config = load_yaml(component.simulator.config)
    sim_config["render_mode"] = None
    if "train_render_mode" in sim_config:
        sim_config["train_render_mode"] = None
    if "model_path" in sim_config:
        sim_config["model_path"] = str(
            (context.load_dir / sim_config["model_path"].replace("\\", "/")).resolve()
        )
    if component.simulator.type == "mujoco":
        sim_config["step_workers"] = 1
        context = replace(context, device=torch.device("cpu"))
    with TemporaryDirectory(prefix="policy-topology-model-") as directory:
        sim_path = Path(directory) / "simulator.yaml"
        sim_path.write_text(yaml.safe_dump(sim_config, sort_keys=False), encoding="utf-8")
        resolved = replace(component, simulator=replace(component.simulator, config=sim_path))
        environment = ENV_TYPE_MAP[component.environment.type](context=context)
        try:
            environment.config_update(
                component=resolved, **(env_config | {"num_envs": 1}),
            )
            return {
                "obs_dim": environment.observation_dim,
                "action_dim": environment.action_dim,
                "observation_slices": {
                    key: (value.start, value.stop)
                    for key, value in environment.observation_slices.items()
                },
            }
        finally:
            if hasattr(environment, "simulator"):
                environment.close()


def render_experiment(
    config: Mapping[str, Any], root: Path, dimensions: Mapping[str, Any] | None = None,
    *, layout: str = "elk",
) -> str:
    import torch
    from rl.policies import ConfigurableActorCritic

    runtime = config.get("runtime", {})
    if not isinstance(runtime, Mapping):
        raise ValueError("Experiment runtime must be a mapping.")
    dtypes = {"float32": torch.float32, "float64": torch.float64}
    dtype = runtime.get("dtype", "float32")
    if not isinstance(dtype, str) or dtype not in dtypes:
        raise ValueError(f"Unsupported experiment dtype: {dtype!r}.")
    cpu = torch.device("cpu")
    context = RuntimeContext(
        device=cpu if dimensions is not None else torch.device(runtime.get("device", "cpu")),
        dtype=dtypes[dtype],
        num_threads=0,
        seed=0,
        deterministic_ops=False,
        load_dir=root,
        save_dir=root,
    )
    policy = ConfigurableActorCritic(replace(context, device=cpu))
    cache = {}
    previous = None
    lines = ["# Experiment policy topology", ""]
    for index, (stage, component) in enumerate(_experiment_stages(config, root), 1):
        try:
            if component.policy is None or component.policy.type != "actor_critic":
                raise ValueError("Stage requires an actor_critic policy component.")
            resolved = dimensions
            if resolved is None:
                key = (component.environment, component.simulator, component.task)
                if key not in cache:
                    cache[key] = _environment_dimensions(component, context)
                resolved = cache[key]
            policy_config = load_yaml(component.policy.config)
            if previous != (component.policy, resolved):
                with torch.random.fork_rng(devices=[]):
                    policy.config_update(
                        component=component, obs_dim=resolved["obs_dim"],
                        action_dim=resolved["action_dim"], **policy_config,
                        observation_slices={
                            name: slice(*extent)
                            for name, extent in resolved.get("observation_slices", {}).items()
                        },
                    )
            previous = (component.policy, resolved)
            diagram = render_policy(
                policy_config, resolved, layout=layout, networks=(policy.actor, policy.critic),
            )
        except Exception as error:
            raise ValueError(f"Stage {stage!r}: {error}") from error
        lines.extend([f"## {index}. {escape(' '.join(stage.splitlines()))}", "", diagram.split("\n\n", 1)[1]])
    return "\n".join(lines)


def _preview(markdown: str) -> None:
    root = _PROJECT_ROOT / "temp"
    resolved = root.resolve()
    if resolved == _PROJECT_ROOT or not resolved.is_relative_to(_PROJECT_ROOT):
        raise ValueError("The preview directory must be inside the project root.")
    root.mkdir(exist_ok=True)
    preview = TemporaryDirectory(prefix="policy-topology-", dir=root)
    with preview as directory:
        path = Path(directory) / "policy_topology.md"
        path.write_text(markdown, encoding="utf-8")
        print(f"Preview: {path.relative_to(_PROJECT_ROOT).as_posix()}")
        print("Press Enter to delete the preview and exit.", flush=True)
        while True:
            input_closed = False
            try:
                if input():
                    continue
            except (EOFError, KeyboardInterrupt) as exit_signal:
                input_closed = isinstance(exit_signal, EOFError)
                print()
            try:
                preview.cleanup()
            except OSError as error:
                if input_closed:
                    raise
                print(
                    f"Could not delete preview: {error}. Close the file and press Enter again.",
                    file=sys.stderr,
                )
            else:
                break

    print("Temporary preview deleted.")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path, help="Main experiment YAML or a standalone policy YAML")
    parser.add_argument("--dimensions", type=Path, help="YAML with obs_dim, action_dim and observation_slices")
    parser.add_argument("--layout", choices=("elk", "dagre"), default="elk")
    output = parser.add_mutually_exclusive_group()
    output.add_argument("-o", "--output", type=Path, help="Save Markdown to a file")
    output.add_argument("--stdout", action="store_true", help="Write Markdown to stdout without a preview")
    args = parser.parse_args(argv)
    inputs = [args.config]
    if args.dimensions is not None:
        inputs.append(args.dimensions)
    if args.output is not None and any(
        (path if path.suffix else path.with_suffix(".yaml")).resolve() == args.output.resolve()
        for path in inputs
    ):
        parser.error("The output must be separate from the input YAML files.")
    try:
        dimensions = load_yaml(args.dimensions) if args.dimensions is not None else None
        config = load_yaml(args.config)
        if "stage" in config or "component" in config:
            markdown = render_experiment(config, Path.cwd(), dimensions, layout=args.layout)
        else:
            markdown = render_policy(config, dimensions, layout=args.layout)
        if args.output is not None:
            args.output.write_text(markdown, encoding="utf-8")
        elif args.stdout:
            print(markdown, end="")
        else:
            _preview(markdown)
    except (OSError, ValueError, TypeError, yaml.YAMLError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()

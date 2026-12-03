"""Register and construct policy module terms."""

import torch.nn as nn
from collections.abc import Callable, Mapping
from typing import Any, TypeVar

MODULE_TYPE_MAP: dict[str, type[nn.Module]] = {}


ModuleType = TypeVar("ModuleType", bound=nn.Module)
ModuleBuilder = Callable[
    [dict[str, Any], tuple[int, ...]], tuple[nn.Module, dict[str, Any]]
]
_MODULE_BUILDERS: dict[str, ModuleBuilder] = {}


def register_module(
    name: str,
    *,
    build_from_inputs: ModuleBuilder | None = None,
) -> Callable[[type[ModuleType]], type[ModuleType]]:
    """Register a module and discover its builder unless one is given explicitly."""

    if not name:
        raise ValueError("Module registration name cannot be empty.")

    def decorator(
        module_type: type[ModuleType],
    ) -> type[ModuleType]:
        if name in MODULE_TYPE_MAP:
            raise ValueError(f"Module type {name!r} is already registered.")
        builder = build_from_inputs
        if builder is None:
            builder = getattr(module_type, "build_from_inputs", None)
        if builder is not None and not callable(builder):
            raise TypeError(f"Module type {name!r} must define a callable input builder.")
        MODULE_TYPE_MAP[name] = module_type
        if builder is not None:
            _MODULE_BUILDERS[name] = builder
        return module_type

    return decorator


def build_module(
    config: Mapping[str, Any],
    variables: Mapping[str, Any] | None = None,
) -> nn.Module:
    module, _ = build_module_from_inputs(config, variables=variables)
    return module


def build_module_from_inputs(
    config: Mapping[str, Any],
    variables: Mapping[str, Any] | None = None,
    *,
    input_dimensions: tuple[int, ...] | None = None,
) -> tuple[nn.Module, dict[str, Any]]:
    """Build a module and return its config with any inferred artifact parameters."""

    module_config = dict(config)
    module_type_name = module_config.pop("type", None)

    if not isinstance(module_type_name, str) or not module_type_name:
        raise ValueError("Module config requires a non-empty 'type'.")
    if module_type_name not in MODULE_TYPE_MAP:
        valid_names = ", ".join(MODULE_TYPE_MAP)
        raise ValueError(
            f"Invalid module type: {module_type_name!r}. "
            f"Expected one of: {valid_names}."
        )

    nested_params = module_config.pop("params", {})
    if not isinstance(nested_params, Mapping):
        raise TypeError("Module 'params' must be a mapping.")
    duplicate_names = set(module_config).intersection(nested_params)
    if duplicate_names:
        names = ", ".join(sorted(duplicate_names))
        raise ValueError(f"Duplicate module parameters: {names}.")
    module_config.update(nested_params)

    if variables is not None:
        module_config = {
            name: variables.get(value, value)
            if isinstance(value, str)
            else value
            for name, value in module_config.items()
        }

    module_type = MODULE_TYPE_MAP[module_type_name]
    builder = _MODULE_BUILDERS.get(module_type_name)
    try:
        if builder is not None and input_dimensions is not None:
            module, inferred = builder(module_config, input_dimensions)
            return module, {**config, **inferred}
        return module_type(**module_config), dict(config)
    except TypeError as error:
        raise TypeError(
            f"Invalid parameters for module {module_type_name!r}: "
            f"{module_config!r}."
        ) from error

import torch
from torch import nn
from collections.abc import Mapping
from typing import Any

from .registry import register_module
from utils import HEX_KERNEL_OFFSETS, hex_axial_coordinates, hex_layers_for_points


@register_module("hex_conv")
class HexConv(nn.Module):
    """Convolve hex grids with shared weights and flatten the point features.

    The last input dimension contains one value block followed by an equally
    wide validity block. The first input binds the layout unless the policy
    network has already resolved the two block widths at construction time.
    """

    def __init__(
        self,
        grid_count: int = 1,
        channels: int = 16,
    ) -> None:

        super().__init__()

        for name, value in (("grid_count", grid_count), ("channels", channels)):
            if type(value) is not int or value <= 0:
                raise ValueError(f"Hex convolution {name} must be a positive integer.")

        self.grid_count = grid_count
        self.layers: int | None = None
        self.point_count: int | None = None
        self.in_features: int | None = None
        self.out_features: int | None = None
        self._layout: dict[str, Any] | None = None
        self.neighborhood_indices: torch.Tensor | None
        self.register_buffer("neighborhood_indices", None, persistent=False)
        self.conv = nn.Linear(2 * len(HEX_KERNEL_OFFSETS), channels)


    def _configure_layout(
        self,
        block_width: int,
        checkpoint_layout: Mapping[str, Any] | None = None,
    ) -> None:

        point_count, remainder = divmod(block_width, self.grid_count)
        if remainder:
            raise ValueError(
                f"Hex convolution input width {block_width} is not divisible "
                f"by grid_count {self.grid_count}."
            )
        layers = hex_layers_for_points(point_count)
        coordinates = hex_axial_coordinates(layers)
        layout = {
            "axial_coordinates": coordinates,
            "kernel_offsets": HEX_KERNEL_OFFSETS,
        }
        if checkpoint_layout is not None and checkpoint_layout != layout:
            raise ValueError("Hex convolution checkpoint point order does not match.")

        indices = {coordinate: index for index, coordinate in enumerate(coordinates)}
        padding_index = 2 * block_width
        packed_indices = []
        for grid_start in range(0, block_width, point_count):
            for q, r in coordinates:
                for dq, dr in HEX_KERNEL_OFFSETS:
                    neighbor = indices.get((q + dq, r + dr))
                    if neighbor is None:
                        packed_indices.extend((padding_index, padding_index))
                    else:
                        value_index = grid_start + neighbor
                        packed_indices.extend((value_index, block_width + value_index))
        # A later training step may need to save these indices for backward.
        with torch.inference_mode(False):
            self.neighborhood_indices = torch.tensor(
                packed_indices, device=self.conv.weight.device,
            )
        self.layers = layers
        self.point_count = point_count
        self.in_features = 2 * block_width
        self.out_features = block_width * self.conv.out_features
        self._layout = layout


    @classmethod
    def build_from_inputs(
        cls,
        params: dict[str, Any],
        input_dimensions: tuple[int, ...],
    ) -> tuple["HexConv", dict[str, Any]]:

        if len(input_dimensions) != 2 or input_dimensions[0] != input_dimensions[1]:
            raise ValueError(
                "Hex convolution needs value and validity inputs of equal width "
                f"to infer the layout, got {input_dimensions}."
            )
        module = cls(**params)
        module._configure_layout(input_dimensions[0])
        return module, {}


    def get_extra_state(self) -> dict[str, Any] | None:
        return None if self._layout is None else dict(self._layout)


    def set_extra_state(
        self,
        state: Any,
    ) -> None:
        if state is None:
            return
        if self._layout is None and isinstance(state, Mapping):
            coordinates = state.get("axial_coordinates")
            if isinstance(coordinates, tuple):
                self._configure_layout(
                    len(coordinates) * self.grid_count,
                    checkpoint_layout=state,
                )
        if state != self._layout:
            raise ValueError("Hex convolution checkpoint point order does not match.")


    def forward(
        self,
        inputs: torch.Tensor,
    ) -> torch.Tensor:

        if inputs.ndim == 0 or inputs.shape[-1] % 2:
            raise ValueError(
                "Hex convolution expects equal-width value and validity blocks."
            )
        if self.in_features is None:
            self._configure_layout(inputs.shape[-1] // 2)
        elif inputs.shape[-1] != self.in_features:
            raise ValueError(
                f"Hex convolution requires {self.in_features} final input features."
            )
        assert self.neighborhood_indices is not None
        values, valid = inputs.chunk(2, dim=-1)
        invalid = valid == 0
        values = values.masked_fill(invalid, 0.0)
        # Both entries for a missing neighbor refer to the trailing zero.
        padding = torch.zeros_like(values[..., :1])
        packed = torch.cat((values, (~invalid).to(values.dtype), padding), dim=-1)
        neighborhoods = packed.index_select(-1, self.neighborhood_indices).unflatten(
            -1, (values.shape[-1], self.conv.in_features),
        )
        features = self.conv(neighborhoods)
        return features.masked_fill(invalid.unsqueeze(-1), 0.0).flatten(-2)

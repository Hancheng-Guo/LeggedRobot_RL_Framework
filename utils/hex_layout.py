"""Axial coordinates shared by terrain scanners and policy encoders."""

MAX_HEX_LAYERS = 10
MAX_HEX_POINTS = 1 + 3 * MAX_HEX_LAYERS * (MAX_HEX_LAYERS + 1)

HEX_KERNEL_OFFSETS = (
    (0, 0), (1, 0), (0, 1), (-1, 1), (-1, 0), (0, -1), (1, -1),
)


def hex_layers_for_points(points: int) -> int:
    """Return the layer count of a complete hex layout with this many points."""

    for layers in range(MAX_HEX_LAYERS + 1):
        if 1 + 3 * layers * (layers + 1) == points:
            return layers
    raise ValueError(
        f"{points} points per grid do not form a complete hex layout "
        f"with 0 to {MAX_HEX_LAYERS} layers."
    )


def hex_axial_coordinates(layers: int) -> tuple[tuple[int, int], ...]:
    """Return (q, r) coordinates in the scanner's (layer, r, q) order."""

    if type(layers) is not int or layers < 0:
        raise ValueError("Hex layout layers must be a non-negative integer.")
    if layers > MAX_HEX_LAYERS:
        raise ValueError(f"Hex layout supports at most {MAX_HEX_LAYERS} layers.")

    points = []
    for r in range(-layers, layers + 1):
        for q in range(-layers, layers + 1):
            layer = max(abs(q), abs(r), abs(q + r))
            if layer <= layers:
                points.append((layer, r, q))
    return tuple((q, r) for _, r, q in sorted(points))

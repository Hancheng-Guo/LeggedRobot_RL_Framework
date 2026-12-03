import pytest
import torch

from rl.policies.modules import ConfigurableNetwork
from rl.policies.modules.terms import HexConv
from utils.hex_layout import HEX_KERNEL_OFFSETS, hex_axial_coordinates


ENCODER_CONFIG = {"type": "hex_conv"}


def test_hex_encoder_layer_limit():
    encoder = HexConv()
    assert encoder(torch.zeros(1, 662)).shape == (1, 331 * 16)
    assert encoder.point_count == 331
    with pytest.raises(ValueError, match="0 to 10 layers"):
        HexConv()(torch.zeros(1, 794))


def test_hex_kernel_direction_and_boundary():
    encoder = HexConv(channels=1)
    assert encoder.grid_count == 1
    heights = torch.tensor([[1.0, 6.0, 7.0, 5.0, 2.0, 4.0, 3.0]])
    valid = torch.ones_like(heights)
    with torch.no_grad():
        encoder.conv.weight.zero_()
        encoder.conv.weight[0, ::2] = torch.arange(1, 8)
        encoder.conv.bias.zero_()
        features = encoder(torch.cat((heights, valid), -1))
        indices = encoder.neighborhood_indices.view(7, 7, 2)
        assert indices[0, :, 0].tolist() == [0, 4, 6, 5, 3, 1, 2]
        assert indices[0, :, 1].tolist() == [7, 11, 13, 12, 10, 8, 9]
        assert indices[4, :, 0].tolist() == [4, 14, 14, 6, 0, 2, 14]
        assert features.shape == (1, 7)
        torch.testing.assert_close(features[:, 0], torch.tensor([140.0]))

        valid[0, 2] = 0
        heights[0, 2] = float("nan")
        features = encoder(torch.cat((heights, valid), -1))
        torch.testing.assert_close(features[:, 0], torch.tensor([91.0]))
        torch.testing.assert_close(features[:, 2], torch.zeros(1))

        valid[0, 2] = 1
        heights[0, 2] = 7
        encoder.conv.weight[0, ::2] = 1
        features = encoder(torch.cat((heights, valid), -1))
        torch.testing.assert_close(features[:, 4], torch.tensor([13.0]))
        valid[0, 4] = 0
        features = encoder(torch.cat((heights, valid), -1))
        torch.testing.assert_close(features[:, 4], torch.zeros(1))


def test_zero_layer_mask_gradients_and_grid_isolation():
    encoder = HexConv(grid_count=2, channels=1)
    assert set(encoder.state_dict()) == {"conv.weight", "conv.bias", "_extra_state"}
    with torch.no_grad():
        encoder.conv.weight.zero_()
        encoder.conv.weight[0, :2] = torch.tensor([1.0, 2.0])
        encoder.conv.bias.fill_(1)

    inputs = torch.tensor([
        [0.0, 12.0, 1.0, 0.0],
        [0.5, 0.0, 1.0, 1.0],
        [0.0, 0.5, 1.0, 1.0],
        [-4.0, 0.0, 1.0, 1.0],
        [1.0, float("nan"), 0.0, 0.0],
    ], requires_grad=True)
    with torch.inference_mode():
        encoder(inputs)

    output = encoder(inputs)
    torch.testing.assert_close(
        output, torch.tensor([[3.0, 0.0], [3.5, 3.0], [3.0, 3.5], [-1.0, 3.0], [0.0, 0.0]]),
    )
    output.sum().backward()
    torch.testing.assert_close(inputs.grad[:, :2], inputs[:, 2:])
    assert encoder.conv.weight.grad[0, 0] != 0


def test_packed_neighborhoods_match_per_grid_gather_and_gradients():
    coordinates = hex_axial_coordinates(2)
    point_count = len(coordinates)
    indices = {coordinate: index for index, coordinate in enumerate(coordinates)}
    neighbors = torch.tensor([
        [indices.get((q + dq, r + dr), point_count) for dq, dr in HEX_KERNEL_OFFSETS]
        for q, r in coordinates
    ])
    grid_count = 3
    encoder = HexConv(grid_count=grid_count, channels=4)
    generator = torch.Generator().manual_seed(0)
    values = torch.randn(2, 3, grid_count, point_count, generator=generator)
    valid = torch.rand(values.shape, generator=generator) > 0.25
    values = values.masked_fill(~valid, float("nan"))
    obs = torch.cat((values.flatten(-2), valid.flatten(-2)), dim=-1).requires_grad_()

    values, valid = obs.unflatten(-1, (2, grid_count, point_count)).unbind(-3)
    valid = valid != 0
    points = torch.stack((torch.where(valid, values, 0.0), valid.to(values.dtype)), dim=-1)
    padded = torch.cat((points, torch.zeros_like(points[..., :1, :])), dim=-2)
    expected = encoder.conv(padded[..., neighbors, :].flatten(-2))
    expected = torch.where(valid.unsqueeze(-1), expected, 0.0).flatten(-3)
    output = encoder(obs)
    torch.testing.assert_close(output, expected)

    cotangent = torch.randn(output.shape, generator=generator)
    diff_targets = (obs, encoder.conv.weight, encoder.conv.bias)
    actual_grads = torch.autograd.grad(output, diff_targets, cotangent)
    expected_grads = torch.autograd.grad(expected, diff_targets, cotangent)
    torch.testing.assert_close(actual_grads, expected_grads)


def hex_network(config, artifacts=None, input_slices=None):
    slices = input_slices or {"heights": slice(0, 7), "valid": slice(7, 14)}
    return ConfigurableNetwork(
        [{"name": "g_e", "inputs": ["obs.heights", "obs.valid"], **config}],
        variables={"obs_dim": max(bounds.stop for bounds in slices.values())},
        input_slices=slices,
        module_artifacts=artifacts,
    )


def test_named_hex_branch_replay_and_disk_reload(tmp_path):
    network = hex_network(ENCODER_CONFIG)
    assert network.g_e.grid_count == 1
    obs = torch.cat((torch.arange(28).reshape(2, 2, 7) / 28, torch.ones(2, 2, 7)), -1)
    with torch.no_grad():
        named = torch.stack([network.forward_with_outputs(step, "g_e")[1]["g_e"] for step in obs])
        sequence, state = network.forward_sequence(
            obs, initial_state={}, reset_mask=torch.tensor([[False, False], [True, False]]),
        )
        torch.testing.assert_close(sequence, named)
        torch.testing.assert_close(network.g_e(obs), named)
    assert state == {}
    assert network.output_features == 7 * 16

    path = tmp_path / "g_e.pt"
    torch.save(network.export_module_artifacts()["g_e"], path)
    artifacts = {"g_e": torch.load(path, weights_only=True)}
    assert "layers" not in artifacts["g_e"]["config"]
    assert "scan" not in artifacts["g_e"]["config"]
    assert "scan" not in artifacts["g_e"]["state_dict"]["_extra_state"]
    restored = hex_network({"type": "g_e"}, artifacts)
    torch.testing.assert_close(restored(obs[0]), named[0])
    with pytest.raises(ValueError, match="checkpoint point order"):
        hex_network(
            {"type": "g_e"}, artifacts,
            input_slices={"heights": slice(0, 19), "valid": slice(19, 38)},
        )
    inherited = hex_network({
        **ENCODER_CONFIG, "inherit": True,
    })
    inherited.inherit_modules_from(network)
    torch.testing.assert_close(inherited(obs[0]), named[0])

    extra = artifacts["g_e"]["state_dict"]["_extra_state"]
    extra["axial_coordinates"] = tuple(reversed(extra["axial_coordinates"]))
    with pytest.raises(ValueError, match="point order"):
        hex_network({"type": "g_e"}, artifacts)


def test_hex_branch_rejects_unequal_input_slices():
    with pytest.raises(ValueError, match=r"equal width.*\(6, 8\)"):
        hex_network(
            ENCODER_CONFIG,
            input_slices={"heights": slice(0, 6), "valid": slice(6, 14)},
        )


@pytest.mark.parametrize("width, layers", [(4, 0), (244, 4), (1324, 10)])
def test_hex_branch_infers_layers_from_each_grid(width, layers):
    network = hex_network(
        {"type": "hex_conv", "params": {"grid_count": 4}},
        input_slices={"heights": slice(0, width), "valid": slice(width, 2 * width)},
    )
    assert network.g_e.layers == layers


@pytest.mark.parametrize("width, message", [
    (245, "not divisible"),
    (248, "do not form a complete hex layout"),
    (1588, "0 to 10 layers"),
])
def test_hex_branch_rejects_invalid_inferred_layout(width, message):
    with pytest.raises(ValueError, match=message):
        hex_network(
            {"type": "hex_conv", "grid_count": 4},
            input_slices={"heights": slice(0, width), "valid": slice(width, 2 * width)},
        )


def test_hex_branch_rejects_layers_as_a_configuration_parameter():
    with pytest.raises(TypeError, match="Invalid parameters for module 'hex_conv'"):
        hex_network({**ENCODER_CONFIG, "layers": 2})


def test_direct_hex_conv_rejects_malformed_inputs_and_later_width_changes():
    encoder = HexConv()
    with pytest.raises(ValueError, match="equal-width"):
        encoder(torch.zeros(1, 13))
    with pytest.raises(ValueError, match="complete hex layout"):
        encoder(torch.zeros(1, 12))
    assert encoder.in_features is None
    assert encoder(torch.zeros(2, 14)).shape == (2, 7 * 16)
    with pytest.raises(ValueError, match="requires 14 final input features"):
        encoder(torch.zeros(2, 38))


def test_standalone_hex_checkpoint_restores_inferred_layout():
    source = HexConv()
    obs = torch.ones(2, 14)
    expected = source(obs)
    restored = HexConv()
    restored.load_state_dict(source.state_dict())
    assert restored.layers == 1
    assert restored.out_features == 7 * 16
    torch.testing.assert_close(restored(obs), expected)

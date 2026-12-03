"""Register native PyTorch modules under their policy YAML names."""

import torch.nn as nn

from .registry import register_module


register_module("linear")(nn.Linear)
register_module("relu")(nn.ReLU)
register_module("tanh")(nn.Tanh)
register_module("elu")(nn.ELU)
register_module("gelu")(nn.GELU)
register_module("silu")(nn.SiLU)
register_module("layer_norm")(nn.LayerNorm)
register_module("dropout")(nn.Dropout)
register_module("identity")(nn.Identity)

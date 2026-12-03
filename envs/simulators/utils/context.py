import torch
from dataclasses import dataclass, field


@dataclass(frozen=True)
class ModelContext:

    nq: int
    nv: int
    nu: int
    na: int

    body_names: tuple[str | None, ...]
    gravity: torch.Tensor

    # base_name: str
    base_id: int
    base_pos_qpos_ids: torch.Tensor
    base_quat_qpos_ids: torch.Tensor
    base_lin_vel_qvel_ids: torch.Tensor
    base_ang_vel_qvel_ids: torch.Tensor

    # joint_names: tuple[str, ...]
    # joint_ids: torch.Tensor
    joint_qpos_ids: torch.Tensor
    joint_qvel_ids: torch.Tensor
    joint_default_pos: torch.Tensor
    joint_pos_limits: torch.Tensor
    leg_joint_qpos_ids: torch.Tensor

    # actuator_names: tuple[str, ...]
    # actuator_ids: torch.Tensor
    actuator_ctrl_range: torch.Tensor
    actuator_default_ctrl: torch.Tensor

    geom_names: tuple[str | None, ...]
    geom_body_ids: torch.Tensor
    foot_geom_ids: torch.Tensor
    floor_geom_ids: torch.Tensor
    # fatal_body_ids: torch.Tensor

    state_term_output_shapes: dict[str, dict[str, tuple[int, ...]]] = field(default_factory=dict)
    state_term_output_metadata: dict[str, dict[str, object]] = field(default_factory=dict)

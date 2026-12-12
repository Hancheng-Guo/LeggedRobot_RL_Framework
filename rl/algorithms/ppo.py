import torch
from collections.abc import Mapping
from typing import Any

from .base import OnPolicyAlgorithm, PolicyOutput
from rl.policies import (
    POLICY_TYPE_MAP,
    BasePolicy,
    RecurrentPolicy,
    RecurrentState,
)
from rl.utils import (
    RolloutBatch,
    RolloutStorage,
    compute_gae,
    explained_variance,
)
from utils import (
    Component,
    ComponentInfo,
    load_yaml,
    update_attributes,
)


class PPO(OnPolicyAlgorithm):

    def __init__(
        self,
        *args, **kwargs,
    ) -> None:

        super().__init__(*args, **kwargs)

        self.optimizer: torch.optim.Optimizer
        self._pending_recurrent_state: RecurrentState

        self.init_learning_rate: float
        self.learning_rate: float
        self.obs_dim: int
        self.action_dim: int
        self.observation_slices: dict[str, slice] = {}
        self.gamma: float
        self.gae_lambda: float
        self.clip_range: float
        self.entropy_coef: float
        self.value_coef: float
        self.max_grad_norm: float
        self.num_epochs: int
        self.num_mini_batches: int
        self.advantage_norm: bool = False


    def config_update(
        self,
        component: Component,
        obs_dim: int | None = None,
        action_dim: int | None = None,
        observation_slices: Mapping[str, slice] | None = None,
        init_learning_rate: float | None = None,
        gamma: float | None = None,
        gae_lambda: float | None = None,
        clip_range: float | None = None,
        entropy_coef: float | None = None,
        value_coef: float | None = None,
        max_grad_norm: float | None = None,
        num_epochs: int | None = None,
        num_mini_batches: int | None = None,
        advantage_norm: bool | None = None,
    ) -> None:

        update_attributes(
            self,
            obs_dim=obs_dim,
            action_dim=action_dim,
            init_learning_rate=init_learning_rate,
            gamma=gamma,
            gae_lambda=gae_lambda,
            clip_range=clip_range,
            entropy_coef=entropy_coef,
            value_coef=value_coef,
            max_grad_norm=max_grad_norm,
            num_epochs=num_epochs,
            num_mini_batches=num_mini_batches,
            advantage_norm=advantage_norm,
        )
        self.learning_rate = self.init_learning_rate
        self._validate_config()
        if observation_slices is not None:
            self.observation_slices = dict(observation_slices)
        self._build(component=component)


    def _validate_config(self) -> None:
        
        if self.init_learning_rate <= 0.0:
            raise ValueError("'init_learning_rate' must be greater than 0.")
        if self.obs_dim <= 0:
            raise ValueError("'obs_dim' must be greater than 0.")
        if self.action_dim <= 0:
            raise ValueError("'action_dim' must be greater than 0.")
        if not 0.0 <= self.gamma <= 1.0:
            raise ValueError("'gamma' must be in [0, 1].")
        if not 0.0 <= self.gae_lambda <= 1.0:
            raise ValueError("'gae_lambda' must be in [0, 1].")
        if self.clip_range <= 0.0:
            raise ValueError("'clip_range' must be greater than 0.")
        if self.entropy_coef < 0.0:
            raise ValueError("'entropy_coef' must be nonnegative.")
        if self.value_coef < 0.0:
            raise ValueError("'value_coef' must be nonnegative.")
        if self.max_grad_norm <= 0.0:
            raise ValueError("'max_grad_norm' must be greater than 0.")
        if self.num_epochs <= 0:
            raise ValueError("'num_epochs' must be greater than 0.")
        if self.num_mini_batches <= 0:
            raise ValueError("'num_mini_batches' must be greater than 0.")


    def _build(
        self,
        component: Component
    ) -> None:

        policy = component.policy
        
        if policy is None:

            if not hasattr(self, "policy"):
                raise RuntimeError("policy is not built.")
            if not hasattr(self, "optimizer"):
                raise RuntimeError("optimizer is not built.")
            if not hasattr(self, "storage"):
                raise RuntimeError("storage is not built.")
            
            self._update_optimizer_learning_rate()
            self.storage.clear()
            return

        policy_type = self._check_policy_rebuild(policy=policy)
        if policy_type is not None:
            if hasattr(self, "policy"):
                self.policy.close()
            self.policy = policy_type(context=self.context)

        pending_state = self._pending_checkpoint_state
        if pending_state is not None:
            self.policy.prepare_checkpoint_load(pending_state["policy"])
        policy_config = load_yaml(policy.config)
        self._update_policy_config(
            component=component,
            obs_dim=self.obs_dim,
            action_dim=self.action_dim,
            observation_slices=self.observation_slices,
            **policy_config,
        )

        trainable_parameters = [
            parameter
            for parameter in self.policy.parameters()
            if parameter.requires_grad
        ]
        if not trainable_parameters:
            raise ValueError(
                "Policy must contain at least one trainable parameter."
            )
        self.optimizer = torch.optim.Adam(trainable_parameters)
        self._update_optimizer_learning_rate()

        if hasattr(self, "storage"):
            self.storage.clear()
        else:
            self.storage = RolloutStorage(context=self.context)


    def _update_policy_config(
        self,
        component: Component,
        *args, **kwargs,
    ) -> None:

        if not hasattr(self, "policy"):
            raise RuntimeError("policy instance is required.")
        self.policy.config_update(
            component=component,
            **kwargs
        )


    def checkpoint_state_dict(self) -> dict[str, Any]:
        state = super().checkpoint_state_dict()
        state.update({
            "learning_rate": self.learning_rate,
            "optimizer": self.optimizer.state_dict(),
        })
        return state


    def load_checkpoint_state_dict(
        self,
        state: Mapping[str, Any],
        load_optimizer: bool = False,
    ) -> None:
        
        super().load_checkpoint_state_dict(state, load_optimizer)
        if load_optimizer and "optimizer" in state:
            self.optimizer.load_state_dict(state["optimizer"])
        if "learning_rate" in state:
            self.learning_rate = float(state["learning_rate"])
            self._update_optimizer_learning_rate()


    def set_learning_rate(
        self,
        learning_rate: float
    ) -> None:
        
        if learning_rate <= 0.0:
            raise ValueError("'learning_rate' must be greater than 0.")
        
        self.learning_rate = float(learning_rate)
        self._update_optimizer_learning_rate()


    def _update_optimizer_learning_rate(self) -> None:

        for param_group in self.optimizer.param_groups:
            param_group["lr"] = self.learning_rate


    def _check_policy_rebuild(
        self,
        policy: ComponentInfo
    ) -> type[BasePolicy] | None:
        
        policy_type_name = policy.type
        if policy_type_name not in POLICY_TYPE_MAP:
            raise ValueError(
                f"Invalid policy type: {policy_type_name!r}."
            )

        policy_type = POLICY_TYPE_MAP[policy_type_name]
        if (
            hasattr(self, "policy") is False
            or not isinstance(self.policy, policy_type)
        ):
            return policy_type
        return None


    def act(
        self,
        obs: torch.Tensor,
        deterministic: bool = False,
    ) -> PolicyOutput:

        if self._is_recurrent_policy:
            assert isinstance(self.policy, RecurrentPolicy)
            if self.policy.training:
                self._pending_recurrent_state = (
                    self.policy.get_recurrent_state(
                        batch_size=obs.shape[0],
                    )
                )
            elif hasattr(self, "_pending_recurrent_state"):
                del self._pending_recurrent_state

        policy_output = self.policy.act(
            obs=obs,
            deterministic=deterministic,
        )

        return PolicyOutput(
            action=policy_output.action,
            log_prob=policy_output.log_prob,
            value=policy_output.value,
        )
    

    def process_transition(
        self,
        obs: torch.Tensor,
        policy_output: PolicyOutput,
        reward: torch.Tensor,
        terminated: torch.Tensor,
        truncated: torch.Tensor,
        next_obs: torch.Tensor,
        info: Mapping[str, Any] | None = None,
    ) -> None:

        recurrent_state = (
            self._pending_recurrent_state
            if self._is_recurrent_policy
            else None
        )
        self.storage.add(
            obs=obs,
            action=policy_output.action,
            log_prob=policy_output.log_prob,
            value=policy_output.value,
            reward=reward,
            terminated=terminated,
            truncated=truncated,
            next_obs=next_obs,
            recurrent_state=recurrent_state,
        )

        if self._is_recurrent_policy:
            done_ids = torch.nonzero(
                terminated | truncated,
                as_tuple=False,
            ).flatten()
            if done_ids.numel() > 0:
                self.reset_policy_state(done_ids)
            del self._pending_recurrent_state


    def compute_returns(
        self,
        last_obs: torch.Tensor,
    ) -> None:

        rollout = self.storage.tensors()
        invalid_rewards = ~torch.isfinite(rollout.rewards)
        if invalid_rewards.any():
            positions = invalid_rewards.nonzero(as_tuple=False)
            raise FloatingPointError(
                f"PPO rollout contains {positions.shape[0]} non-finite rewards before GAE. "
                f"First [rollout step, env id] pairs (zero-based): {positions[:8].tolist()}."
            )
        values = rollout.values

        with torch.no_grad():
            next_values = torch.empty_like(values)
            if values.shape[0] > 1:
                next_values[:-1] = values[1:]
            next_values[-1] = self.policy.predict_values(last_obs)

            if torch.any(rollout.truncated):
                truncated_obs = rollout.next_obs[rollout.truncated]
                next_values[rollout.truncated] = (
                    self.policy.predict_values(truncated_obs)
                )

        returns, advantages = compute_gae(
            rewards=rollout.rewards,
            values=rollout.values,
            next_values=next_values,
            terminated=rollout.terminated,
            truncated=rollout.truncated,
            gamma=self.gamma,
            gae_lambda=self.gae_lambda,
        )

        if self.advantage_norm:
            advantage_mean = advantages.mean()
            advantage_std = advantages.std(unbiased=False)
            advantages = (
                advantages - advantage_mean
            ) / advantage_std.clamp_min(1.0e-8)

        self.storage.set_returns(
            returns=returns,
            advantages=advantages,
        )


    def update(self) -> dict[str, float]:

        if self.storage.returns is None:
            raise RuntimeError("returns have not been computed.")
        rollout = self.storage.tensors()
        rollout_explained_variance = explained_variance(
            values=rollout.values,
            returns=self.storage.returns,
        )

        totals = {
            "loss": 0.0,
            "policy_loss": 0.0,
            "value_loss": 0.0,
            "entropy": 0.0,
            "approx_kl": 0.0,
            "clip_fraction": 0.0,
            "grad_norm": 0.0,
        }
        num_updates = 0

        for _ in range(self.num_epochs):
            for batch in self.storage.mini_batches(
                num_mini_batches=self.num_mini_batches,
            ):
                loss, metrics = self._compute_loss(batch)

                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                grad_norm = torch.nn.utils.clip_grad_norm_(
                    self.policy.parameters(),
                    self.max_grad_norm,
                )   # grad will be modified in place
                self.optimizer.step()

                totals["loss"] += float(loss.detach().item())
                totals["grad_norm"] += float(grad_norm.detach().item())
                for name, value in metrics.items():
                    totals[name] += float(value.detach().item())
                num_updates += 1

        if num_updates == 0:
            raise RuntimeError("storage produced no mini-batches.")

        info = {
            f"rollout/{name}": value / num_updates
            for name, value in totals.items()
        } | {
            "rollout/learning_rate": self.learning_rate,
            "rollout/explained_variance": rollout_explained_variance,
        }
        self.storage.clear()
        return info


    def _compute_loss(
        self,
        batch: RolloutBatch,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:

        if batch.initial_recurrent_state is None:
            
            evaluation = self.policy.evaluate_actions(
                obs=batch.obs,
                actions=batch.actions,
            )

        else:
            if batch.reset_mask is None:
                raise RuntimeError("Recurrent batch requires a reset mask.")
            if not self._is_recurrent_policy:
                raise RuntimeError(
                    "Storage contains recurrent state for a non-recurrent "
                    "policy."
                )
            assert isinstance(self.policy, RecurrentPolicy)

            evaluation, _ = self.policy.evaluate_recurrent_sequences(
                obs=batch.obs,
                actions=batch.actions,
                initial_state=batch.initial_recurrent_state,
                reset_mask=batch.reset_mask,
            )

        log_ratio = (
            evaluation.log_prob - batch.old_log_probs
        )
        ratio = torch.exp(log_ratio)

        unclipped_loss = -batch.advantages * ratio
        clipped_loss = -batch.advantages * torch.clamp(
            ratio,
            1.0 - self.clip_range,
            1.0 + self.clip_range,
        )
        policy_loss = torch.maximum(
            unclipped_loss,
            clipped_loss,
        ).mean()

        value_loss = torch.nn.functional.mse_loss(
            evaluation.value,
            batch.returns,
        )
        entropy_mean = evaluation.entropy.mean()

        loss = (
            policy_loss
            + self.value_coef * value_loss
            - self.entropy_coef * entropy_mean
        )

        with torch.no_grad():
            approx_kl = (ratio - 1.0 - log_ratio).mean()
            clip_fraction = (
                torch.abs(ratio - 1.0) > self.clip_range
            ).float().mean()

        return loss, {
            "policy_loss": policy_loss,
            "value_loss": value_loss,
            "entropy": entropy_mean,
            "approx_kl": approx_kl,
            "clip_fraction": clip_fraction,
        }


    def close(self) -> None:

        if hasattr(self, "policy"):
            self.policy.close()
            del self.policy

        if hasattr(self, "optimizer"):
            del self.optimizer

        if hasattr(self, "storage"):
            self.storage.close()
            del self.storage

        if hasattr(self, "_pending_recurrent_state"):
            del self._pending_recurrent_state


    @property
    def _is_recurrent_policy(self) -> bool:

        if not hasattr(self, "policy"):
            return False
        
        return (
            isinstance(self.policy, RecurrentPolicy)
            and self.policy.is_recurrent
        )

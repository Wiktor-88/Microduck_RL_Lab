"""Gaussian Actor-Critic agent with running observation normalization and ONNX export.

Theoretical foundation:
- Value function approximation V_phi(o) ~= v^pi(s): Sutton & Barto, Ch. 9.
- Policy Gradient Theorem & Actor-Critic separation: Sutton & Barto, Sec. 13.1-13.5.
- Continuous diagonal Gaussian policy pi_theta(a|o): Sutton & Barto, Sec. 13.7.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Sequence

import torch
from torch import nn
from torch.distributions import Normal

from ducklab.agents.base import BaseAgent


def build_orthogonal_mlp(
    in_dim: int,
    out_dim: int,
    hidden_dims: Sequence[int],
    output_gain: float = 1.0,
) -> nn.Sequential:
    """Build an ELU MLP with orthogonal weight initialization.

    Uses ELU activations for smooth gradients in continuous control and applies
    a small orthogonal gain (e.g., 0.01) on the actor head so initial actions
    start close to zero without saturating joint targets.
    """
    layers: list[nn.Module] = []
    curr_dim = in_dim
    hidden_gain = math.sqrt(2.0)

    for hidden_dim in hidden_dims:
        linear = nn.Linear(curr_dim, hidden_dim)
        nn.init.orthogonal_(linear.weight, gain=hidden_gain)
        nn.init.constant_(linear.bias, 0.0)
        layers.append(linear)
        layers.append(nn.ELU())
        curr_dim = hidden_dim

    out_layer = nn.Linear(curr_dim, out_dim)
    nn.init.orthogonal_(out_layer.weight, gain=output_gain)
    nn.init.constant_(out_layer.bias, 0.0)
    layers.append(out_layer)
    return nn.Sequential(*layers)


class RunningMeanStd(nn.Module):
    """Online channel-wise observation normalizer using Chan's parallel variance formula.

    Statistics are registered as persistent float32 buffers so they are:
    1. Automatically saved/restored via state_dict().
    2. Moved seamlessly across CPU / CUDA via .to(device).
    3. Embedded directly into exported ONNX graphs for Sim2Real parity.

    Safe for constant/zero-padded observation channels (such as MockEnv indices [51:61])
    thanks to epsilon stabilization and output clamping.
    """

    mean: torch.Tensor
    var: torch.Tensor
    count: torch.Tensor

    def __init__(self, dim: int, eps: float = 1e-8, clip_obs: float = 10.0) -> None:
        super().__init__()
        self.dim = dim
        self.eps = float(eps)
        self.clip_obs = float(clip_obs)

        self.register_buffer("mean", torch.zeros(dim, dtype=torch.float32))
        self.register_buffer("var", torch.ones(dim, dtype=torch.float32))
        self.register_buffer("count", torch.tensor(0.0, dtype=torch.float32))

    @torch.no_grad()
    def update(self, obs: torch.Tensor) -> None:
        """Update running mean and variance from a batch of observations (..., dim)."""
        flat = obs.detach().reshape(-1, self.dim).to(device=self.mean.device, dtype=torch.float32)
        batch_count = flat.shape[0]
        if batch_count == 0:
            return

        batch_mean = flat.mean(dim=0)
        batch_var = flat.var(dim=0, unbiased=False)

        if float(self.count.item()) == 0.0:
            self.mean.copy_(batch_mean)
            self.var.copy_(batch_var)
            self.count.fill_(float(batch_count))
            return

        old_count = self.count
        new_count = old_count + float(batch_count)
        delta = batch_mean - self.mean

        new_mean = self.mean + delta * (float(batch_count) / new_count)
        m_a = self.var * old_count
        m_b = batch_var * float(batch_count)
        m_2 = m_a + m_b + delta.pow(2) * (old_count * float(batch_count) / new_count)
        new_var = torch.clamp(m_2 / new_count, min=0.0)

        self.mean.copy_(new_mean)
        self.var.copy_(new_var)
        self.count.copy_(new_count)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        """Normalize observations without mutating running statistics."""
        std = torch.sqrt(self.var + self.eps)
        normalized = (obs - self.mean) / std
        return torch.clamp(normalized, -self.clip_obs, self.clip_obs)


class _OnnxActorPolicy(nn.Module):
    """Deployment-only wrapper exporting frozen observation normalization + deterministic actor."""

    def __init__(
        self,
        obs_normalizer: RunningMeanStd | None,
        actor_mean: nn.Module,
        clip_actions: bool = False,
        action_limit: float = 1.0,
    ) -> None:
        super().__init__()
        self.obs_normalizer = obs_normalizer
        self.actor_mean = actor_mean
        self.clip_actions = clip_actions
        self.action_limit = float(action_limit)

    def forward(self, observed: torch.Tensor) -> torch.Tensor:
        x = self.obs_normalizer(observed) if self.obs_normalizer is not None else observed
        action = self.actor_mean(x)
        if self.clip_actions:
            action = torch.clamp(action, -self.action_limit, self.action_limit)
        return action


class ActorCriticAgent(BaseAgent):
    """Diagonal Gaussian Actor-Critic network for continuous control with PPO.

    - Actor pi_theta(a|o) = Normal(mu_theta(o_norm), diag(sigma^2)) with linear output
      (no Tanh squashing on mu_theta; environment handles physical actuator clamping).
    - Critic V_phi(o) = scalar state-value estimate with separate network parameters phi.
    - Compatible with BaseAgent.act(observed), single/vectorized MockEnv, 4096-env
      Isaac Lab tensors, and Sim2Real ONNX export.
    """

    def __init__(
        self,
        in_dim: int,
        action_dim: int,
        actor_hidden_dims: Sequence[int] = (256, 128, 64),
        critic_hidden_dims: Sequence[int] = (256, 128, 64),
        init_noise_std: float = 0.5,
        min_log_std: float = -5.0,
        max_log_std: float = 2.0,
        normalize_obs: bool = True,
        clip_obs: float = 10.0,
    ) -> None:
        super().__init__(in_dim=in_dim, action_dim=action_dim)
        if init_noise_std <= 0.0:
            raise ValueError(f"init_noise_std must be positive, got {init_noise_std}")

        self.actor_hidden_dims = tuple(actor_hidden_dims)
        self.critic_hidden_dims = tuple(critic_hidden_dims)
        self.init_noise_std = float(init_noise_std)
        self.min_log_std = float(min_log_std)
        self.max_log_std = float(max_log_std)
        self.normalize_obs_enabled = bool(normalize_obs)
        self.clip_obs = float(clip_obs)

        self.obs_normalizer: RunningMeanStd | None = (
            RunningMeanStd(dim=in_dim, clip_obs=clip_obs) if normalize_obs else None
        )

        # Actor: mu_theta(o_norm) in R^{action_dim}, small output gain=0.01 for calm initial exploration
        self.actor_mean = build_orthogonal_mlp(
            in_dim=in_dim,
            out_dim=action_dim,
            hidden_dims=self.actor_hidden_dims,
            output_gain=0.01,
        )
        # Learnable state-independent log standard deviation for each of the 14 active joints
        self.log_std = nn.Parameter(
            torch.full((action_dim,), math.log(self.init_noise_std), dtype=torch.float32)
        )

        # Critic: V_phi(o_norm) in R^1, separate weights phi to decouple value & policy gradients
        self.critic = build_orthogonal_mlp(
            in_dim=in_dim,
            out_dim=1,
            hidden_dims=self.critic_hidden_dims,
            output_gain=1.0,
        )

    @property
    def action_std(self) -> torch.Tensor:
        """Current clamped exploration standard deviation sigma = exp(log_std) of shape (action_dim,)."""
        return torch.exp(torch.clamp(self.log_std, self.min_log_std, self.max_log_std))

    def _prepare_obs(self, observed: torch.Tensor) -> tuple[torch.Tensor, bool]:
        """Ensure float32 tensor with leading batch dimension and apply normalization."""
        squeeze_batch = observed.ndim == 1
        x = observed.unsqueeze(0) if squeeze_batch else observed
        x = x.to(device=self.log_std.device, dtype=torch.float32)
        if self.obs_normalizer is not None:
            x = self.obs_normalizer(x)
        return x, squeeze_batch

    @torch.no_grad()
    def update_obs_stats(self, observed: torch.Tensor) -> None:
        """Update running observation statistics (call only during rollout collection)."""
        if self.obs_normalizer is not None:
            self.obs_normalizer.update(observed)

    def _distribution_from_norm(self, obs_norm: torch.Tensor) -> Normal:
        """Construct diagonal Gaussian policy N(mu_theta(o), diag(sigma^2)) [Eq. (6)]."""
        mean = self.actor_mean(obs_norm)
        std = self.action_std.expand_as(mean)
        return Normal(loc=mean, scale=std)

    @torch.no_grad()
    def act(self, observed: torch.Tensor, deterministic: bool = False) -> torch.Tensor:
        """Select actions given observations (BaseAgent interface).

        Args:
            observed: Tensor of shape (num_envs, in_dim) or (in_dim,).
            deterministic: If True, returns mu_theta(o) without exploration noise.

        Returns:
            Action tensor of shape (num_envs, action_dim) or (action_dim,).
        """
        obs_norm, squeeze_batch = self._prepare_obs(observed)
        dist = self._distribution_from_norm(obs_norm)
        actions = dist.mean if deterministic else dist.sample()
        return actions.squeeze(0) if squeeze_batch else actions

    @torch.no_grad()
    def act_with_info(
        self, observed: torch.Tensor, deterministic: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Single-pass inference for rollout collection returning (actions, log_probs, values)."""
        obs_norm, squeeze_batch = self._prepare_obs(observed)
        dist = self._distribution_from_norm(obs_norm)
        actions = dist.mean if deterministic else dist.sample()
        log_probs = dist.log_prob(actions).sum(dim=-1)  # Eq. (7)
        values = self.critic(obs_norm).squeeze(-1)
        if squeeze_batch:
            return actions.squeeze(0), log_probs.squeeze(0), values.squeeze(0)
        return actions, log_probs, values

    def get_value(self, observed: torch.Tensor) -> torch.Tensor:
        """Compute Critic state-value estimate V_phi(o) [Sutton & Barto Ch. 9]."""
        obs_norm, squeeze_batch = self._prepare_obs(observed)
        values = self.critic(obs_norm).squeeze(-1)
        return values.squeeze(0) if squeeze_batch else values

    def evaluate_actions(
        self, observed: torch.Tensor, actions: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Evaluate actions under current policy for PPO update.

        Returns:
            log_probs: sum_j log N(a_j | mu_j(o), sigma_j^2), shape (batch,) [Eq. (7)].
            entropy:   0.5 * sum_j ln(2*pi*e*sigma_j^2),      shape (batch,) [Eq. (8)].
            values:    V_phi(o),                               shape (batch,).
        """
        obs_norm, _ = self._prepare_obs(observed)
        act_tensor = actions.to(device=obs_norm.device, dtype=torch.float32)
        dist = self._distribution_from_norm(obs_norm)

        log_probs = dist.log_prob(act_tensor).sum(dim=-1)
        entropy = dist.entropy().sum(dim=-1)
        values = self.critic(obs_norm).squeeze(-1)
        return log_probs, entropy, values

    def get_config(self) -> dict[str, object]:
        """Return serializable architecture metadata for reproducible checkpoint loading."""
        return {
            "in_dim": self.in_dim,
            "action_dim": self.action_dim,
            "actor_hidden_dims": list(self.actor_hidden_dims),
            "critic_hidden_dims": list(self.critic_hidden_dims),
            "init_noise_std": self.init_noise_std,
            "min_log_std": self.min_log_std,
            "max_log_std": self.max_log_std,
            "normalize_obs": self.normalize_obs_enabled,
            "clip_obs": self.clip_obs,
        }

    def save(self, path: str | Path, extra: dict[str, object] | None = None) -> Path:
        """Save model weights, observation normalizer buffers, and architecture config."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, object] = {
            "config": self.get_config(),
            "state_dict": self.state_dict(),
        }
        if extra is not None:
            payload["extra"] = extra
        torch.save(payload, out_path)
        return out_path

    @classmethod
    def load(
        cls,
        path: str | Path,
        map_location: str | torch.device = "cpu",
    ) -> ActorCriticAgent:
        """Reconstruct an ActorCriticAgent and restore its trained weights + obs stats."""
        checkpoint = torch.load(Path(path), map_location=map_location, weights_only=False)
        cfg = checkpoint["config"]
        agent = cls(
            in_dim=int(cfg["in_dim"]),
            action_dim=int(cfg["action_dim"]),
            actor_hidden_dims=tuple(cfg["actor_hidden_dims"]),
            critic_hidden_dims=tuple(cfg["critic_hidden_dims"]),
            init_noise_std=float(cfg["init_noise_std"]),
            min_log_std=float(cfg["min_log_std"]),
            max_log_std=float(cfg["max_log_std"]),
            normalize_obs=bool(cfg["normalize_obs"]),
            clip_obs=float(cfg["clip_obs"]),
        )
        agent.load_state_dict(checkpoint["state_dict"])
        agent.to(map_location)
        return agent

    def export_onnx(
        self,
        path: str | Path,
        opset_version: int = 17,
        clip_actions: bool = False,
        action_limit: float = 1.0,
    ) -> Path:
        """Export deployment-ready deterministic Actor + frozen RunningMeanStd to ONNX.

        Drops the Critic network and exploration noise so the exported graph meets
        the 50 Hz (<20 ms) inference target on Rockchip RK3566.
        """
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)

        was_training = self.training
        orig_device = self.log_std.device
        self.eval()

        # Export on CPU for maximum portability across inference runtimes
        self.to("cpu")
        wrapper = _OnnxActorPolicy(
            obs_normalizer=self.obs_normalizer,
            actor_mean=self.actor_mean,
            clip_actions=clip_actions,
            action_limit=action_limit,
        )
        wrapper.eval()

        dummy_obs = torch.zeros(1, self.in_dim, dtype=torch.float32)
        try:
            torch.onnx.export(
                wrapper,
                (dummy_obs,),
                str(out_path),
                export_params=True,
                opset_version=opset_version,
                do_constant_folding=True,
                input_names=["obs"],
                output_names=["actions"],
                dynamic_axes={"obs": {0: "batch_size"}, "actions": {0: "batch_size"}},
            )
        finally:
            self.to(orig_device)
            if was_training:
                self.train()

        return out_path
"""Vectorized RolloutBuffer (GAE) and PPO-Clip Trainer for Microduck-RL.

Implements:
- Exact separation of task termination vs. time-limit truncation [Eq. (5), (10)].
- Generalized Advantage Estimation GAE(gamma, lambda) [Schulman et al., 2015, Eq. (9)-(11)].
- PPO-Clip surrogate objective, Critic MSE/clipped value loss, entropy bonus,
  and KL diagnostics [Schulman et al., 2017, Eq. (12)-(16)].
- Transparent adapter supporting both 4-tuple MockEnv (with selective per-env MuJoCo
  resets) and 5-tuple Isaac Lab / Gymnasium vectorized GPU environments.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import torch
from torch import nn

from ducklab.agents.actor_critic import ActorCriticAgent


@dataclass
class PPOConfig:
    """Hyperparameters for PPO-Clip training and GAE rollout collection."""

    num_steps_per_env: int = 24
    num_epochs: int = 5
    num_minibatches: int = 4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_eps: float = 0.2
    clip_value_loss: bool = True
    value_loss_coef: float = 0.5
    entropy_coef: float = 0.01
    learning_rate: float = 3e-4
    max_grad_norm: float = 1.0
    normalize_advantages: bool = True
    target_kl: float | None = 0.03
    seed: int = 67
    device: str = "auto"
    save_interval: int = 50
    checkpoint_dir: str = "results/checkpoints"

    @classmethod
    def from_yaml(cls, path: str | Path) -> PPOConfig:
        """Load PPOConfig from a YAML file (reads optional top-level 'ppo' section)."""
        import yaml  # pyyaml

        with Path(path).open("r", encoding="utf-8") as handle:
            raw = yaml.safe_load(handle) or {}
        ppo_dict = raw.get("ppo", raw)
        valid_fields = {f for f in cls.__dataclass_fields__}
        filtered = {k: v for k, v in ppo_dict.items() if k in valid_fields}
        return cls(**filtered)


class RolloutBuffer:
    """Pre-allocated vectorized rollout storage for (num_steps, num_envs) transitions."""

    def __init__(
        self,
        num_steps: int,
        num_envs: int,
        obs_dim: int,
        action_dim: int,
        device: torch.device,
    ) -> None:
        self.num_steps = num_steps
        self.num_envs = num_envs
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.device = device

        self.obs = torch.zeros((num_steps, num_envs, obs_dim), dtype=torch.float32, device=device)
        self.actions = torch.zeros((num_steps, num_envs, action_dim), dtype=torch.float32, device=device)
        self.log_probs = torch.zeros((num_steps, num_envs), dtype=torch.float32, device=device)
        self.rewards = torch.zeros((num_steps, num_envs), dtype=torch.float32, device=device)
        self.values = torch.zeros((num_steps, num_envs), dtype=torch.float32, device=device)
        self.next_values = torch.zeros((num_steps, num_envs), dtype=torch.float32, device=device)
        self.terminated = torch.zeros((num_steps, num_envs), dtype=torch.float32, device=device)
        self.truncated = torch.zeros((num_steps, num_envs), dtype=torch.float32, device=device)

        self.advantages = torch.zeros((num_steps, num_envs), dtype=torch.float32, device=device)
        self.returns = torch.zeros((num_steps, num_envs), dtype=torch.float32, device=device)
        self.ptr = 0

    def reset(self) -> None:
        self.ptr = 0

    def add(
        self,
        obs: torch.Tensor,
        actions: torch.Tensor,
        log_probs: torch.Tensor,
        rewards: torch.Tensor,
        values: torch.Tensor,
        next_values: torch.Tensor,
        terminated: torch.Tensor,
        truncated: torch.Tensor,
    ) -> None:
        """Store one vectorized step across all num_envs environments."""
        if self.ptr >= self.num_steps:
            raise IndexError("RolloutBuffer is full; call reset() before adding more steps.")

        self.obs[self.ptr].copy_(obs)
        self.actions[self.ptr].copy_(actions)
        self.log_probs[self.ptr].copy_(log_probs)
        self.rewards[self.ptr].copy_(rewards)
        self.values[self.ptr].copy_(values)
        self.next_values[self.ptr].copy_(next_values)
        self.terminated[self.ptr].copy_(terminated.float())
        self.truncated[self.ptr].copy_(truncated.float())
        self.ptr += 1

    def compute_gae(self, gamma: float, gae_lambda: float) -> None:
        """Compute GAE(gamma, lambda) advantages [Eq. (5), (9)-(10)] and targets [Eq. (11)].

        Key distinction:
        - Bootstrap in TD residual delta_t uses (1 - terminated_t) and pre-reset next_values,
          so time-limit truncations properly preserve future value V_phi(O_t^next).
        - Advantage carry-over uses (1 - done_t) where done_t = clamp(terminated + truncated, 0, 1),
          so future advantages from a newly reset episode never leak across episode boundaries.
        """
        if self.ptr != self.num_steps:
            raise RuntimeError(f"Expected full rollout ({self.num_steps} steps), got {self.ptr}.")

        gae = torch.zeros(self.num_envs, dtype=torch.float32, device=self.device)
        for t in reversed(range(self.num_steps)):
            not_terminated = 1.0 - self.terminated[t]
            not_done = 1.0 - torch.clamp(self.terminated[t] + self.truncated[t], 0.0, 1.0)

            # Eq. (5): TD error with exact termination vs. truncation bootstrapping
            delta = self.rewards[t] + gamma * not_terminated * self.next_values[t] - self.values[t]

            # Eq. (10): Backward GAE recursion stopped at any episode boundary
            gae = delta + gamma * gae_lambda * not_done * gae
            self.advantages[t] = gae

        # Eq. (11): Critic regression target R_hat_t = A_hat_t + V_phi(O_t)
        self.returns = self.advantages + self.values

    def iter_minibatches(
        self, num_minibatches: int
    ) -> Iterator[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]:
        """Flatten (T, N, ...) into (T*N, ...) and yield shuffled mini-batches."""
        batch_size = self.num_steps * self.num_envs
        if num_minibatches <= 0 or num_minibatches > batch_size:
            raise ValueError(f"num_minibatches={num_minibatches} invalid for batch_size={batch_size}")

        flat_obs = self.obs.reshape(batch_size, self.obs_dim)
        flat_actions = self.actions.reshape(batch_size, self.action_dim)
        flat_log_probs = self.log_probs.reshape(batch_size)
        flat_advantages = self.advantages.reshape(batch_size)
        flat_returns = self.returns.reshape(batch_size)
        flat_values = self.values.reshape(batch_size)

        indices = torch.randperm(batch_size, device=self.device)
        minibatch_size = batch_size // num_minibatches

        for start in range(0, minibatch_size * num_minibatches, minibatch_size):
            mb_idx = indices[start : start + minibatch_size]
            yield (
                flat_obs[mb_idx],
                flat_actions[mb_idx],
                flat_log_probs[mb_idx],
                flat_advantages[mb_idx],
                flat_returns[mb_idx],
                flat_values[mb_idx],
            )


class PPOTrainer:
    """On-policy PPO-Clip trainer decoupled from the ActorCriticAgent representation."""

    def __init__(
        self,
        env: Any,
        agent: ActorCriticAgent,
        config: PPOConfig | None = None,
    ) -> None:
        self.env = env
        self.config = config or PPOConfig()
        self.device = self._resolve_device(self.config.device)

        torch.manual_seed(self.config.seed)
        np.random.seed(self.config.seed)

        self.agent = agent.to(self.device)
        self.optimizer = torch.optim.Adam(self.agent.parameters(), lr=self.config.learning_rate, eps=1e-5)

        self.num_envs = int(getattr(env, "num_envs", 1))
        self.obs_dim = int(getattr(env, "obs_dim", agent.in_dim))
        self.action_dim = int(getattr(env, "action_dim", agent.action_dim))

        self.buffer = RolloutBuffer(
            num_steps=self.config.num_steps_per_env,
            num_envs=self.num_envs,
            obs_dim=self.obs_dim,
            action_dim=self.action_dim,
            device=self.device,
        )

        self._obs = self._reset_env()
        self._ep_returns = torch.zeros(self.num_envs, dtype=torch.float32, device=self.device)
        self._ep_lengths = torch.zeros(self.num_envs, dtype=torch.float32, device=self.device)
        self._best_mean_return = -float("inf")
        self.total_steps = 0

    @staticmethod
    def _resolve_device(device_str: str) -> torch.device:
        if device_str == "auto":
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")
        return torch.device(device_str)

    def _to_obs_tensor(self, raw_obs: Any) -> torch.Tensor:
        """Extract policy observation tensor from raw Tensor, dict (Isaac Lab), or ndarray."""
        if isinstance(raw_obs, dict):
            raw_obs = raw_obs.get("policy", next(iter(raw_obs.values())))
        if isinstance(raw_obs, torch.Tensor):
            tensor = raw_obs.to(device=self.device, dtype=torch.float32)
        else:
            tensor = torch.as_tensor(raw_obs, dtype=torch.float32, device=self.device)
        if tensor.ndim == 1:
            tensor = tensor.unsqueeze(0)
        return tensor

    def _reset_env(self) -> torch.Tensor:
        """Reset environment supporting both Tensor-return (MockEnv) and (obs, info) (Gym/IsaacLab)."""
        out = self.env.reset()
        raw_obs = out[0] if isinstance(out, tuple) else out
        return self._to_obs_tensor(raw_obs)

    def _reset_mock_env_indices(self, done_mask: torch.Tensor) -> torch.Tensor | None:
        """Selectively reset done MuJoCo instances when env is MockEnv (which lacks auto-reset).

        Returns the refreshed post-reset observation tensor, or None if env is not MockEnv.
        """
        if not (hasattr(self.env, "datas") and hasattr(self.env, "model") and hasattr(self.env, "_get_obs")):
            return None

        done_indices = torch.nonzero(done_mask, as_tuple=False).squeeze(-1).tolist()
        if not done_indices:
            return None

        import mujoco  # Imported lazily so unit tests without MuJoCo remain lightweight

        for idx in done_indices:
            self.env.step_count[idx] = 0
            self.env.prev_actions[idx] = 0.0
            d = self.env.datas[idx]
            mujoco.mj_resetData(self.env.model, d)
            d.qpos[7 : 7 + self.env.action_dim] = np.random.uniform(-0.03, 0.03, size=self.env.action_dim)
            mujoco.mj_forward(self.env.model, d)

        return self._to_obs_tensor(self.env._get_obs())

    def _step_env(
        self, actions: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, dict[str, Any]]:
        """Execute one environment step and normalize 4-tuple (MockEnv) or 5-tuple (IsaacLab) outputs.

        Returns:
            next_obs:     Observation for the next rollout step (post-reset for done envs).
            terminal_obs: Pre-reset observation used for exact V_phi(O_t^next) bootstrap on truncations.
            rewards:      Reward tensor of shape (num_envs,).
            terminated:   Bool tensor of true task terminations (falls), shape (num_envs,).
            truncated:    Bool tensor of time-limit truncations, shape (num_envs,).
            info:         Raw environment info dictionary.
        """
        step_out = self.env.step(actions)

        if len(step_out) == 5:
            raw_obs, raw_rewards, raw_term, raw_trunc, info = step_out
            next_obs = self._to_obs_tensor(raw_obs)
            terminated = torch.as_tensor(raw_term, dtype=torch.bool, device=self.device).reshape(self.num_envs)
            truncated = torch.as_tensor(raw_trunc, dtype=torch.bool, device=self.device).reshape(self.num_envs)

            # Use explicit pre-reset final observation if provided by the wrapper/env
            terminal_obs = next_obs
            if isinstance(info, dict) and "final_observation" in info and info["final_observation"] is not None:
                terminal_obs = self._to_obs_tensor(info["final_observation"])
        elif len(step_out) == 4:
            raw_obs, raw_rewards, raw_dones, info = step_out
            pre_reset_obs = self._to_obs_tensor(raw_obs)
            dones = torch.as_tensor(raw_dones, dtype=torch.bool, device=self.device).reshape(self.num_envs)

            if isinstance(info, dict) and "fallen" in info:
                terminated = torch.as_tensor(info["fallen"], dtype=torch.bool, device=self.device).reshape(self.num_envs)
                truncated = dones & (~terminated)
            elif isinstance(info, dict) and "time_outs" in info:
                truncated = torch.as_tensor(info["time_outs"], dtype=torch.bool, device=self.device).reshape(self.num_envs)
                terminated = dones & (~truncated)
            else:
                terminated = dones
                truncated = torch.zeros_like(dones)

            terminal_obs = pre_reset_obs
            refreshed = self._reset_mock_env_indices(dones)
            next_obs = refreshed if refreshed is not None else pre_reset_obs
        else:
            raise ValueError(f"Unsupported env.step() return arity: {len(step_out)} (expected 4 or 5).")

        rewards = torch.as_tensor(raw_rewards, dtype=torch.float32, device=self.device).reshape(self.num_envs)
        return next_obs, terminal_obs, rewards, terminated, truncated, (info if isinstance(info, dict) else {})

    @torch.no_grad()
    def collect_rollout(self) -> dict[str, float]:
        """Collect num_steps_per_env vectorized steps and compute GAE advantages."""
        self.agent.eval()
        self.buffer.reset()

        completed_returns: list[float] = []
        completed_lengths: list[float] = []
        completed_distances: list[float] = []

        for _ in range(self.config.num_steps_per_env):
            self.agent.update_obs_stats(self._obs)
            actions, log_probs, values = self.agent.act_with_info(self._obs, deterministic=False)

            next_obs, terminal_obs, rewards, terminated, truncated, info = self._step_env(actions)
            next_values = self.agent.get_value(terminal_obs)

            self.buffer.add(
                obs=self._obs,
                actions=actions,
                log_probs=log_probs,
                rewards=rewards,
                values=values,
                next_values=next_values,
                terminated=terminated,
                truncated=truncated,
            )

            self._ep_returns += rewards
            self._ep_lengths += 1.0
            dones = terminated | truncated

            if dones.any():
                done_idx = torch.nonzero(dones, as_tuple=False).squeeze(-1)
                completed_returns.extend(self._ep_returns[done_idx].cpu().tolist())
                completed_lengths.extend(self._ep_lengths[done_idx].cpu().tolist())
                if "pos_x" in info:
                    pos_x = torch.as_tensor(info["pos_x"], dtype=torch.float32, device=self.device)
                    completed_distances.extend(pos_x[done_idx].cpu().tolist())
                self._ep_returns[done_idx] = 0.0
                self._ep_lengths[done_idx] = 0.0

            self._obs = next_obs
            self.total_steps += self.num_envs

        self.buffer.compute_gae(gamma=self.config.gamma, gae_lambda=self.config.gae_lambda)

        stats: dict[str, float] = {
            "completed_episodes": float(len(completed_returns)),
            "mean_step_reward": float(self.buffer.rewards.mean().item()),
        }
        if completed_returns:
            stats["mean_episode_return"] = float(np.mean(completed_returns))
            stats["mean_episode_length"] = float(np.mean(completed_lengths))
        if completed_distances:
            stats["mean_episode_distance_m"] = float(np.mean(completed_distances))
        return stats

    def update(self) -> dict[str, float]:
        """Run num_epochs of mini-batch PPO-Clip optimization on the current RolloutBuffer."""
        self.agent.train()

        policy_losses: list[float] = []
        value_losses: list[float] = []
        entropies: list[float] = []
        approx_kls: list[float] = []
        clip_fractions: list[float] = []
        grad_norms: list[float] = []

        early_stopped = False
        for _ in range(self.config.num_epochs):
            for (
                mb_obs,
                mb_actions,
                mb_old_log_probs,
                mb_advantages,
                mb_returns,
                mb_old_values,
            ) in self.buffer.iter_minibatches(self.config.num_minibatches):
                if self.config.normalize_advantages and mb_advantages.numel() > 1:
                    mb_advantages = (mb_advantages - mb_advantages.mean()) / (
                        mb_advantages.std(unbiased=False) + 1e-8
                    )

                new_log_probs, entropy, new_values = self.agent.evaluate_actions(mb_obs, mb_actions)

                # Eq. (12): Importance sampling ratio rho_t(theta)
                log_ratio = new_log_probs - mb_old_log_probs
                ratio = torch.exp(log_ratio)

                # Eq. (13): PPO-Clip surrogate objective (negated for minimization)
                surr1 = ratio * mb_advantages
                surr2 = torch.clamp(ratio, 1.0 - self.config.clip_eps, 1.0 + self.config.clip_eps) * mb_advantages
                policy_loss = -torch.min(surr1, surr2).mean()

                # Eq. (14): Critic value loss (with optional PPO value clipping)
                if self.config.clip_value_loss:
                    v_clipped = mb_old_values + torch.clamp(
                        new_values - mb_old_values, -self.config.clip_eps, self.config.clip_eps
                    )
                    v_loss_unclipped = (new_values - mb_returns).pow(2)
                    v_loss_clipped = (v_clipped - mb_returns).pow(2)
                    value_loss = 0.5 * torch.max(v_loss_unclipped, v_loss_clipped).mean()
                else:
                    value_loss = 0.5 * (new_values - mb_returns).pow(2).mean()

                entropy_mean = entropy.mean()

                # Eq. (15): Combined objective L(theta, phi)
                loss = (
                    policy_loss
                    + self.config.value_loss_coef * value_loss
                    - self.config.entropy_coef * entropy_mean
                )

                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                grad_norm = nn.utils.clip_grad_norm_(self.agent.parameters(), self.config.max_grad_norm)
                self.optimizer.step()

                with torch.no_grad():
                    # Eq. (16): Unbiased positive KL estimator k3
                    approx_kl = ((ratio - 1.0) - log_ratio).mean().item()
                    clip_frac = ((ratio - 1.0).abs() > self.config.clip_eps).float().mean().item()

                policy_losses.append(float(policy_loss.item()))
                value_losses.append(float(value_loss.item()))
                entropies.append(float(entropy_mean.item()))
                approx_kls.append(float(approx_kl))
                clip_fractions.append(float(clip_frac))
                grad_norms.append(float(grad_norm.item()))

            if self.config.target_kl is not None and np.mean(approx_kls) > 1.5 * self.config.target_kl:
                early_stopped = True
                break

        with torch.no_grad():
            y_true = self.buffer.returns.reshape(-1)
            y_pred = self.buffer.values.reshape(-1)
            var_y = torch.var(y_true, unbiased=False)
            explained_var = (
                float((1.0 - torch.var(y_true - y_pred, unbiased=False) / (var_y + 1e-8)).item())
                if var_y.item() > 1e-8
                else 0.0
            )

        return {
            "policy_loss": float(np.mean(policy_losses)),
            "value_loss": float(np.mean(value_losses)),
            "entropy": float(np.mean(entropies)),
            "approx_kl": float(np.mean(approx_kls)),
            "clip_fraction": float(np.mean(clip_fractions)),
            "grad_norm": float(np.mean(grad_norms)),
            "explained_variance": explained_var,
            "mean_action_std": float(self.agent.action_std.mean().item()),
            "early_stopped": float(early_stopped),
        }

    def train(self, num_iterations: int, log_interval: int = 10) -> list[dict[str, float]]:
        """Run end-to-end PPO training loop for num_iterations and save checkpoints."""
        history: list[dict[str, float]] = []
        ckpt_root = Path(self.config.checkpoint_dir)

        for iteration in range(1, num_iterations + 1):
            rollout_stats = self.collect_rollout()
            update_stats = self.update()
            metrics: dict[str, float] = {
                "iteration": float(iteration),
                "total_steps": float(self.total_steps),
                **rollout_stats,
                **update_stats,
            }
            history.append(metrics)

            mean_ret = metrics.get("mean_episode_return")
            if mean_ret is not None and mean_ret > self._best_mean_return:
                self._best_mean_return = mean_ret
                self.agent.save(
                    ckpt_root / "model_best.pt",
                    extra={"iteration": iteration, "ppo_config": asdict(self.config), "metrics": metrics},
                )

            if self.config.save_interval > 0 and iteration % self.config.save_interval == 0:
                self.agent.save(
                    ckpt_root / f"model_iter_{iteration:05d}.pt",
                    extra={"iteration": iteration, "ppo_config": asdict(self.config), "metrics": metrics},
                )

            if log_interval > 0 and (iteration == 1 or iteration % log_interval == 0 or iteration == num_iterations):
                ret_str = f"{mean_ret:.2f}" if mean_ret is not None else "n/a"
                len_val = metrics.get("mean_episode_length")
                len_str = f"{len_val:.1f}" if len_val is not None else "n/a"
                print(
                    f"[Iter {iteration:4d}/{num_iterations}] steps={self.total_steps} | "
                    f"ep_ret={ret_str} | ep_len={len_str} | "
                    f"pi_loss={metrics['policy_loss']:.4f} | v_loss={metrics['value_loss']:.4f} | "
                    f"kl={metrics['approx_kl']:.4f} | std={metrics['mean_action_std']:.3f} | "
                    f"ev={metrics['explained_variance']:.2f}"
                )

        return history
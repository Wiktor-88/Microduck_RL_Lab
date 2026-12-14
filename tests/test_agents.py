"""Unit and integration tests for ActorCriticAgent, RolloutBuffer (GAE), and PPOTrainer."""

from __future__ import annotations

import math
import tempfile
import unittest
from pathlib import Path

import torch

from ducklab.agents.actor_critic import ActorCriticAgent, RunningMeanStd
from ducklab.agents.base import BaseAgent
from ducklab.agents.baseline import RandomAgent
from ducklab.environments.factory import MockEnv
from ducklab.training.trainer import PPOConfig, PPOTrainer, RolloutBuffer


class TestActorCriticMathAndShapes(unittest.TestCase):
    """Verify BaseAgent contract, tensor shapes, and exact Gaussian equations."""

    def test_inheritance_and_baseline_compatibility(self) -> None:
        ac = ActorCriticAgent(in_dim=61, action_dim=14)
        rnd = RandomAgent(in_dim=61, action_dim=14)
        self.assertIsInstance(ac, BaseAgent)
        self.assertIsInstance(rnd, BaseAgent)

        obs = torch.randn(16, 61)
        self.assertEqual(ac.act(obs).shape, (16, 14))
        self.assertEqual(rnd.act(obs).shape, (16, 14))

    def test_vectorized_isaaclab_scale_shapes(self) -> None:
        agent = ActorCriticAgent(in_dim=61, action_dim=14)
        obs = torch.randn(4096, 61)

        actions, log_probs, values = agent.act_with_info(obs, deterministic=False)
        self.assertEqual(actions.shape, (4096, 14))
        self.assertEqual(log_probs.shape, (4096,))
        self.assertEqual(values.shape, (4096,))

        eval_lp, entropy, eval_v = agent.evaluate_actions(obs, actions)
        self.assertEqual(eval_lp.shape, (4096,))
        self.assertEqual(entropy.shape, (4096,))
        self.assertEqual(eval_v.shape, (4096,))
        self.assertTrue(torch.allclose(log_probs, eval_lp, atol=1e-5))
        self.assertTrue(torch.allclose(values, eval_v, atol=1e-5))

    def test_running_mean_std_handles_zero_padded_channels(self) -> None:
        norm = RunningMeanStd(dim=61, eps=1e-8, clip_obs=10.0)
        obs = torch.randn(128, 61)
        obs[:, 51:61] = 0.0  # Matches MockEnv zero-padded channels

        norm.update(obs)
        out = norm(obs)
        self.assertTrue(torch.isfinite(out).all())
        self.assertTrue(torch.allclose(out[:, 51:61], torch.zeros(128, 10), atol=1e-6))

    def test_closed_form_gaussian_log_prob_and_entropy(self) -> None:
        """Cross-check evaluate_actions() against analytical Eq. (7) and Eq. (8)."""
        torch.manual_seed(0)
        agent = ActorCriticAgent(in_dim=61, action_dim=14, init_noise_std=0.5, normalize_obs=False)
        obs = torch.randn(8, 61)
        actions = torch.randn(8, 14)

        log_prob, entropy, _ = agent.evaluate_actions(obs, actions)
        mu = agent.actor_mean(obs)
        sigma = agent.action_std.unsqueeze(0)

        # Analytical Eq. (7)
        expected_lp = -0.5 * (
            ((actions - mu) / sigma).pow(2) + 2.0 * torch.log(sigma) + math.log(2.0 * math.pi)
        ).sum(dim=-1)
        # Analytical Eq. (8)
        expected_ent = (0.5 * torch.log(2.0 * math.pi * math.e * sigma.pow(2))).sum(dim=-1).expand(8)

        self.assertTrue(torch.allclose(log_prob, expected_lp, atol=1e-5))
        self.assertTrue(torch.allclose(entropy, expected_ent, atol=1e-5))

    def test_save_and_load_exact_parity(self) -> None:
        agent = ActorCriticAgent(in_dim=61, action_dim=14, normalize_obs=True)
        agent.update_obs_stats(torch.randn(64, 61) * 3.0 + 1.5)
        test_obs = torch.randn(10, 61)
        expected = agent.act(test_obs, deterministic=True)

        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt_path = Path(tmpdir) / "agent.pt"
            agent.save(ckpt_path)
            restored = ActorCriticAgent.load(ckpt_path, map_location="cpu")

        actual = restored.act(test_obs, deterministic=True)
        self.assertTrue(torch.allclose(expected, actual, atol=1e-6))

    def test_onnx_export_matches_pytorch_deterministic_actor(self) -> None:
        try:
            import onnx  # noqa: F401
        except ImportError:
            self.skipTest("onnx package not installed in local test environment")

        agent = ActorCriticAgent(in_dim=61, action_dim=14, normalize_obs=True)
        agent.update_obs_stats(torch.randn(32, 61))
        test_obs = torch.randn(4, 61)
        expected = agent.act(test_obs, deterministic=True)

        with tempfile.TemporaryDirectory() as tmpdir:
            onnx_path = agent.export_onnx(Path(tmpdir) / "microduck_actor.onnx")
            self.assertTrue(onnx_path.exists())
            self.assertGreater(onnx_path.stat().st_size, 0)

            try:
                import onnxruntime as ort
            except ImportError:
                return

            session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
            ort_out = session.run(["actions"], {"obs": test_obs.numpy()})[0]
            self.assertTrue(torch.allclose(expected, torch.from_numpy(ort_out), atol=1e-5))


class TestGAEAndPPOIntegration(unittest.TestCase):
    """Verify exact termination vs. truncation GAE math and MockEnv training integration."""

    def test_gae_terminated_vs_truncated_bootstrapping(self) -> None:
        """Env 0 terminates (fall -> no bootstrap); Env 1 truncates (timeout -> bootstrap V(s'))."""
        gamma, lam = 0.99, 0.95
        buf = RolloutBuffer(num_steps=2, num_envs=2, obs_dim=4, action_dim=2, device=torch.device("cpu"))

        z_obs = torch.zeros(2, 4)
        z_act = torch.zeros(2, 2)
        z_lp = torch.zeros(2)

        # Step 0: both envs finish (env 0 terminated, env 1 truncated); next_value = 10.0, value = 2.0, r = 1.0
        buf.add(
            obs=z_obs,
            actions=z_act,
            log_probs=z_lp,
            rewards=torch.tensor([1.0, 1.0]),
            values=torch.tensor([2.0, 2.0]),
            next_values=torch.tensor([10.0, 10.0]),
            terminated=torch.tensor([1.0, 0.0]),
            truncated=torch.tensor([0.0, 1.0]),
        )
        # Step 1: brand new episode with huge reward = 100.0 (must NOT leak back into step 0!)
        buf.add(
            obs=z_obs,
            actions=z_act,
            log_probs=z_lp,
            rewards=torch.tensor([100.0, 100.0]),
            values=torch.tensor([0.0, 0.0]),
            next_values=torch.tensor([0.0, 0.0]),
            terminated=torch.tensor([1.0, 1.0]),
            truncated=torch.tensor([0.0, 0.0]),
        )

        buf.compute_gae(gamma=gamma, gae_lambda=lam)

        # Env 0 (terminated): delta_0 = 1.0 + 0 - 2.0 = -1.0, no carry-over from step 1
        self.assertAlmostEqual(buf.advantages[0, 0].item(), -1.0, places=5)
        # Env 1 (truncated): delta_0 = 1.0 + 0.99 * 10.0 - 2.0 = 8.9, no carry-over from step 1
        self.assertAlmostEqual(buf.advantages[0, 1].item(), 1.0 + gamma * 10.0 - 2.0, places=5)

    def test_ppo_trainer_end_to_end_on_mock_env(self) -> None:
        """Smoke-test rollout collection, selective MuJoCo resets, and gradient flow on MockEnv."""
        with tempfile.TemporaryDirectory() as tmpdir:
            env = MockEnv(num_envs=8, max_steps=40)
            agent = ActorCriticAgent(
                in_dim=env.obs_dim,
                action_dim=env.action_dim,
                actor_hidden_dims=(64, 64),
                critic_hidden_dims=(64, 64),
            )
            cfg = PPOConfig(
                num_steps_per_env=16,
                num_epochs=2,
                num_minibatches=2,
                device="cpu",
                save_interval=2,
                checkpoint_dir=tmpdir,
            )
            trainer = PPOTrainer(env=env, agent=agent, config=cfg)

            params_before = [p.detach().clone() for p in agent.parameters()]
            history = trainer.train(num_iterations=2, log_interval=0)

            self.assertEqual(len(history), 2)
            for key in ("policy_loss", "value_loss", "entropy", "approx_kl", "grad_norm"):
                self.assertTrue(math.isfinite(history[-1][key]), msg=f"Non-finite {key}")

            # Confirm weights in actor_mean, log_std, and critic actually updated
            updated = [not torch.equal(a, b) for a, b in zip(params_before, agent.parameters())]
            self.assertTrue(all(updated), msg="Not all ActorCriticAgent parameter tensors received gradients")
            self.assertTrue((Path(tmpdir) / "model_iter_00002.pt").exists())


if __name__ == "__main__":
    unittest.main()
"""Numerical checks and short MuJoCo training runs for both action spaces."""

from __future__ import annotations

import contextlib
import copy
import csv
import io
import itertools
import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import gymnasium as gym
import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical, Normal

from pendulum_rl import ars, ppo
from pendulum_rl.env import make_env


class ControlTestCase(unittest.TestCase):
    def setUp(self):
        # Keep test order from affecting seeds or a caller's random state.
        numpy_state = np.random.get_state()
        torch_state = torch.random.get_rng_state()
        self.addCleanup(np.random.set_state, numpy_state)
        self.addCleanup(torch.random.set_rng_state, torch_state)
        np.random.seed(123)
        torch.manual_seed(123)
        directory = tempfile.TemporaryDirectory(prefix="pendulum_rl-tests-")
        self.addCleanup(directory.cleanup)
        self.output = Path(directory.name)

    def assertArrayClose(self, actual, expected, message):
        np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-7, err_msg=message)


class ARSTests(ControlTestCase):
    def test_continuous_action(self):
        """Continuous action shape, range, and value."""
        policy = ars.LinearPolicy(
            2, 1, discrete=False, action_low=np.array([-3.0]), action_high=np.array([3.0])
        )
        policy.norm.mean[:] = [1.0, -2.0]
        policy.norm.square_mean[:] = [5.0, 13.0]  # variances 4 and 9
        obs = np.array([5.0, 4.0])  # normalized observation is [2, 2]
        policy.set_weights(np.array([[0.25, -0.5]]))
        action = policy.act(obs)
        self.assertIsInstance(action, np.ndarray, "return an array for continuous actions")
        self.assertEqual(action.shape, (1,), "continuous action shape should be (1,)")
        self.assertEqual(action.dtype, np.float32, "continuous actions should be float32")
        self.assertArrayClose(
            action, [3.0 * np.tanh(-0.5)], "normalize, multiply by W, then apply scaled tanh"
        )
        for weights, expected in (
            ([[0.0, 0.0]], 0.0),
            ([[100.0, 100.0]], 3.0),
            ([[-100.0, -100.0]], -3.0),
        ):
            with self.subTest(weights=weights):
                policy.set_weights(np.array(weights))
                action = policy.act(obs)
                self.assertTrue(np.isfinite(action).all(), "actions must be finite")
                self.assertTrue(
                    ((action >= -3.0) & (action <= 3.0)).all(), "action is outside [-3, 3]"
                )
                self.assertArrayClose(action, [expected], "wrong zero/saturated action")

    def test_discrete_action(self):
        """Discrete action selection."""
        policy = ars.LinearPolicy(2, 3, discrete=True)
        policy.norm.mean[:] = [1.0, -2.0]
        policy.norm.square_mean[:] = [5.0, 13.0]
        policy.set_weights(np.array([[1.0, -1.0], [-1.0, 2.0], [0.5, 0.25]]))
        action = policy.act(np.array([5.0, 4.0]))
        self.assertIs(type(action), int, "discrete actions should be Python ints")
        self.assertEqual(action, 1, "argmax must use the normalized observation")
        self.assertTrue(0 <= action < 3, "discrete action is out of range")
        policy.set_weights(np.zeros((3, 2)))
        self.assertEqual(
            policy.act(np.zeros(2)),
            0,
            "tied scores should follow np.argmax's first-index convention",
        )

    def frozen_iteration(self, pos=None, neg=None, *, seed=13):
        """Exercise the actual training loop once, replacing only external rollouts.

        The fake rollout recovers the direction from the perturbed weights, v = (W - W0) / delta,
        and answers with that direction's frozen return. Directions are numbered in the order
        they are first seen, and the first sign seen counts as "+". Swapping v -> -v together
        with J+ <-> J- leaves the ranking and the update unchanged, so any rollout order and any
        way of drawing the directions from rng gives the same expected result.
        """
        pos = [1.0, 8.0, 7.0, -4.0] if pos is None else pos
        neg = [9.0, 2.0, 6.0, -5.0] if neg is None else neg
        policy = ars.LinearPolicy(2, 2, discrete=True)
        initial = np.array([[0.3, -0.2], [0.4, 0.1]])
        policy.set_weights(initial.copy())
        cfg = ars.ARSConfig(n_delta=4, n_top=2, delta_std=0.2, lr=0.1, n_eval=1, seed=seed)
        directions, perturbed = [], []

        def fake_episode_return(env, policy, W, seed=None):
            W = np.array(W, dtype=float)
            perturbed.append(W)
            v = (W - initial) / cfg.delta_std
            for k, known in enumerate(directions):
                if np.allclose(v, -known):
                    reward = neg[k]
                    break
            else:
                directions.append(v)
                reward = pos[len(directions) - 1]
            # Unequal lengths (1, 2, ..., 8) make missed episode counts detectable.
            return reward, len(perturbed)

        iterations = []
        with contextlib.ExitStack() as stack:
            stack.enter_context(
                patch("pendulum_rl.ars._episode_return", side_effect=fake_episode_return)
            )
            evaluation = stack.enter_context(
                patch("pendulum_rl.ars.evaluate", return_value=(0.0, 0.0))
            )
            stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
            ars.train_ars(
                object(),
                policy,
                1,
                cfg,
                self.output / "ars.csv",
                on_iteration=lambda steps, act: iterations.append(steps),
            )
        with (self.output / "ars.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        return (
            policy.get_weights(),
            initial,
            cfg,
            directions,
            perturbed,
            rows,
            iterations,
            evaluation.call_count,
        )

    def test_seeded_direction_sampling(self):
        """Seeded perturbation directions."""
        _, initial, cfg, directions, perturbed, *_ = self.frozen_iteration(seed=13)
        self.assertEqual(len(perturbed), 8, "evaluate both signs of all four directions")
        expected = np.random.default_rng(13).normal(size=(4, 2, 2))
        for i, direction in enumerate(expected):
            hits = [
                W
                for W in perturbed
                if np.allclose(W, initial + cfg.delta_std * direction)
                or np.allclose(W, initial - cfg.delta_std * direction)
            ]
            self.assertEqual(
                len(hits),
                2,
                "draw the directions from rng with N(0, 1) entries, e.g. "
                "rng.normal(size=(cfg.n_delta, *W.shape)); "
                f"direction {i} of that draw was not evaluated as W +/- delta * v",
            )
        _, _, _, repeated, *_ = self.frozen_iteration(seed=13)
        _, _, _, different, *_ = self.frozen_iteration(seed=14)
        for first, second in zip(directions, repeated):
            self.assertArrayClose(first, second, "the same seed should reproduce directions")
        self.assertFalse(
            np.allclose(directions[0], different[0]),
            "changing the seed should change the directions",
        )

    def test_both_perturbation_signs(self):
        """Positive and negative perturbations."""
        _, initial, cfg, directions, perturbed, *_ = self.frozen_iteration()
        self.assertEqual(len(perturbed), 8, "need two rollouts per direction")
        self.assertEqual(
            len(directions), 4, "evaluate W + delta * v_i and W - delta * v_i for every direction"
        )
        for direction in directions:
            for sign in (1, -1):
                self.assertEqual(
                    sum(
                        np.allclose(W, initial + sign * cfg.delta_std * direction)
                        for W in perturbed
                    ),
                    1,
                    "incorrect sign, perturbation scale, or starting W",
                )

    def test_step_counter(self):
        """Environment step count."""
        *_, rows, iterations, evaluations = self.frozen_iteration()
        self.assertEqual(
            [int(row["timesteps"]) for row in rows],
            [0, 36],
            "training steps should sum the eight lengths 1 through 8",
        )
        self.assertEqual(iterations, [0, 36], "callback should receive the actual step count")
        self.assertEqual(evaluations, 2)

    def test_top_directions_and_exact_update(self):
        """Exact update with frozen returns."""
        actual, initial, _, d, *_ = self.frozen_iteration()
        # max(pos, neg) = [9, 8, 7, -4]: keep directions 0 and 1.
        # Selected returns [1, 8, 9, 2] have mean 5 and variance 12.5.
        expected = initial + (0.1 / (2 * math.sqrt(12.5))) * (
            (1.0 - 9.0) * d[0] + (8.0 - 2.0) * d[1]
        )
        self.assertArrayClose(
            actual, expected, "wrong top directions, sigma, sign, learning rate, or n_top divisor"
        )

    def test_negative_returns(self):
        """Negative returns."""
        actual, initial, _, d, *_ = self.frozen_iteration(
            [-1.0, -8.0, -3.0, -100.0], [-2.0, -7.0, -4.0, -90.0]
        )
        # max(pos, neg) = [-1, -7, -3, -90]: keep directions 0 and 2.
        # Selected returns [-1, -3, -2, -4] have mean -2.5 and variance 1.25.
        expected = initial + (0.1 / (2 * math.sqrt(1.25))) * (
            (-1.0 + 2.0) * d[0] + (-3.0 + 4.0) * d[2]
        )
        self.assertArrayClose(actual, expected, "incorrect update for all-negative returns")

    def test_equal_returns(self):
        """Equal returns leave weights unchanged."""
        actual, initial, *_ = self.frozen_iteration([7.0] * 4, [7.0] * 4)
        self.assertTrue(np.isfinite(actual).all(), "guard a zero return standard deviation")
        self.assertArrayClose(actual, initial, "equal positive/negative returns give zero update")


class PPOTests(ControlTestCase):
    @staticmethod
    def fixture(discrete):
        """Use small networks so the reference can be computed directly."""
        act_dim = 3 if discrete else 2
        model = ppo.PolicyWithBaseline(2, act_dim, discrete=discrete, hidden=4)
        model.policy_net = nn.Linear(2, act_dim)
        model.baseline_net = nn.Linear(2, 1)
        with torch.no_grad():
            model.policy_net.weight.copy_(
                torch.tensor([[0.2, -0.3], [0.4, 0.1], [-0.1, 0.5]])[:act_dim]
            )
            model.policy_net.bias.copy_(torch.tensor([0.1, -0.2, 0.05])[:act_dim])
            model.baseline_net.weight.copy_(torch.tensor([[0.3, -0.2]]))
            model.baseline_net.bias.fill_(0.05)
            if not discrete:
                model.log_std.copy_(torch.tensor([-0.4, 0.2]))
        batch = {
            "obs": np.array([[-1.0, 0.5], [0.2, -0.3], [1.5, 0.7], [-0.4, -1.2]], dtype=np.float32),
            "act": (
                np.array([0, 2, 1, 0])
                if discrete
                else np.array([[0.3, -0.5], [-0.8, 0.9], [1.2, 0.4], [0.1, -1.1]], dtype=np.float32)
            ),
            "ret": np.array([1.1, -0.8, 0.4, 2.0], dtype=np.float32),
            "base": np.array([0.2, -0.1, 0.7, 0.4], dtype=np.float32),
        }
        with torch.no_grad():
            logp, _ = PPOTests.reference_distribution(model, batch)
        # Ratios must differ from one, or ignoring old_logp could accidentally pass.
        batch["logp"] = logp.numpy() + np.array([0.3, -0.2, 0.4, -0.1], dtype=np.float32)
        return model, batch

    @staticmethod
    def reference_distribution(model, batch):
        obs = torch.as_tensor(batch["obs"])
        scores = obs @ model.policy_net.weight.T + model.policy_net.bias
        actions = torch.as_tensor(batch["act"])
        if model.discrete:
            logs = torch.log_softmax(scores, dim=-1)
            logp = logs.gather(1, actions.long().unsqueeze(1)).squeeze(1)
            entropy = -(logs.exp() * logs).sum(-1)
        else:
            # Independent Gaussian formula; neither reference calls model.dist().
            logp = (
                -0.5 * ((actions - scores) / model.log_std.exp()).square()
                - model.log_std
                - 0.5 * math.log(2 * math.pi)
            ).sum(-1)
            entropy = (model.log_std + 0.5 * math.log(2 * math.pi * math.e)).sum().expand(len(obs))
        return logp, entropy

    @staticmethod
    def reference_losses(model, batch, cfg):
        logp, entropy = PPOTests.reference_distribution(model, batch)
        advantages = batch["ret"] - batch["base"]
        advantages = torch.as_tensor(
            (advantages - advantages.mean()) / (advantages.std(ddof=1) + 1e-8)
        )
        ratio = torch.exp(logp - torch.as_tensor(batch["logp"]))
        policy_loss = -(ratio * advantages + cfg.kl_lambda * logp).mean()
        obs = torch.as_tensor(batch["obs"])
        baseline = (obs @ model.baseline_net.weight.T + model.baseline_net.bias).squeeze(-1)
        baseline_loss = 0.5 * (torch.as_tensor(batch["ret"]) - baseline).square().mean()
        return policy_loss, baseline_loss, entropy.mean()

    def test_categorical(self):
        """Categorical action distribution."""
        model, batch = self.fixture(True)
        for n in (1, 4):
            with self.subTest(batch_size=n):
                obs = torch.as_tensor(batch["obs"][:n])
                distribution = model.dist(obs)
                self.assertIsInstance(distribution, Categorical)
                self.assertEqual(tuple(distribution.probs.shape), (n, 3))
                scores = obs @ model.policy_net.weight.T + model.policy_net.bias
                torch.testing.assert_close(
                    distribution.probs,
                    scores.softmax(-1),
                    msg="categorical probabilities should be softmax(scores)",
                )

    def test_gaussian(self):
        """Gaussian action distribution."""
        model, batch = self.fixture(False)
        for n in (1, 4):
            with self.subTest(batch_size=n):
                obs = torch.as_tensor(batch["obs"][:n])
                distribution = model.dist(obs)
                self.assertIsInstance(distribution, Normal)
                self.assertEqual(tuple(distribution.mean.shape), (n, 2))
                scores = obs @ model.policy_net.weight.T + model.policy_net.bias
                torch.testing.assert_close(distribution.mean, scores, msg="incorrect Gaussian mean")
                torch.testing.assert_close(
                    distribution.stddev,
                    torch.tensor([math.exp(-0.4), math.exp(0.2)]).expand(n, 2),
                    msg="standard deviation must be exp(log_std)",
                )

    def test_returns_and_bootstrap(self):
        """Discounted returns and bootstrapping."""
        actual = ppo.compute_returns(np.ones(4), np.array([False, True, False, False]), 10.0, 0.5)
        self.assertIsInstance(actual, np.ndarray, "return a NumPy array")
        self.assertEqual(actual.shape, (4,))
        self.assertArrayClose(
            actual, [1.5, 1.0, 4.0, 6.0], "handle terminal boundaries and the final bootstrap value"
        )
        actual = ppo.compute_returns(
            np.array([2.0, -1.0, 3.0, 4.0, -2.0]),
            np.array([False, True, False, True, False]),
            6.0,
            0.5,
        )
        self.assertArrayClose(
            actual, [1.5, -1.0, 5.0, 4.0, 1.0], "returns must not leak across episodes"
        )

    def test_terminal_and_zero_discount(self):
        """Terminal steps and zero discount."""
        for done, expected in ((True, 2.0), (False, 7.0)):
            with self.subTest(terminal=done):
                self.assertArrayClose(
                    ppo.compute_returns(np.array([2.0]), np.array([done]), 10.0, 0.5),
                    [expected],
                    "incorrect single-step bootstrap",
                )
        rewards = np.array([2.0, -3.0, 1.0])
        self.assertArrayClose(
            ppo.compute_returns(rewards, np.array([False, True, False]), 100.0, 0.0),
            rewards,
            "gamma=0 should return the immediate rewards",
        )

    def check_losses(self, discrete):
        for penalty in (0.0, 0.7):
            with self.subTest(kl_lambda=penalty):
                model, batch = self.fixture(discrete)
                cfg = ppo.PPOConfig(n_epochs=1, minibatch_size=4, kl_lambda=penalty)
                expected = self.reference_losses(model, batch, cfg)
                # Keep parameters fixed while checking the reported pre-update losses.
                stats = ppo.ppo_update(
                    model, torch.optim.SGD(model.parameters(), lr=0.0), batch, cfg
                )
                for key, value in zip(("policy_loss", "baseline_loss", "entropy"), expected):
                    self.assertAlmostEqual(
                        stats[key],
                        float(value.detach()),
                        places=5,
                        msg=f"{key} does not match the fixed-batch formula",
                    )

    def test_discrete_losses(self):
        """Discrete policy and baseline losses."""
        self.check_losses(True)

    def test_continuous_losses(self):
        """Continuous policy and baseline losses."""
        self.check_losses(False)

    def check_parameter_updates(self, discrete, max_grad_norm):
        actual, batch = self.fixture(discrete)
        expected = copy.deepcopy(actual)
        before = {name: parameter.detach().clone() for name, parameter in actual.named_parameters()}
        cfg = ppo.PPOConfig(
            n_epochs=1,
            minibatch_size=4,
            kl_lambda=0.7,
            baseline_coef=0.8,
            ent_coef=0.15,
            max_grad_norm=max_grad_norm,
        )
        learning_rate = 0.02
        optimizer = torch.optim.SGD(actual.parameters(), lr=learning_rate)
        # Two calls also detect accumulating gradients instead of zeroing them.
        for _ in range(2):
            expected.zero_grad()
            policy_loss, baseline_loss, entropy = self.reference_losses(expected, batch, cfg)
            objective = policy_loss + cfg.baseline_coef * baseline_loss - cfg.ent_coef * entropy
            objective.backward()
            norm = torch.sqrt(sum(p.grad.square().sum() for p in expected.parameters()))
            scale = min(1.0, max_grad_norm / (float(norm) + 1e-6))
            with torch.no_grad():
                for parameter in expected.parameters():
                    parameter.add_(parameter.grad, alpha=-learning_rate * scale)
            stats = ppo.ppo_update(actual, optimizer, batch, cfg)
            self.assertTrue(
                all(np.isfinite(value) for value in stats.values()),
                "update statistics must be finite",
            )
            for (name, parameter), reference in zip(
                actual.named_parameters(), expected.parameters()
            ):
                self.assertIsNotNone(parameter.grad, f"{name} received no gradient")
                torch.testing.assert_close(
                    parameter,
                    reference,
                    rtol=1e-5,
                    atol=2e-7,
                    msg=f"incorrect gradient/update for {name}",
                )
        for name in ("policy_net.weight", "baseline_net.weight") + (
            () if discrete else ("log_std",)
        ):
            self.assertFalse(
                torch.equal(dict(actual.named_parameters())[name], before[name]),
                f"{name} should change on this batch",
            )

    def test_gradient_step(self):
        """Combined loss and parameter updates."""
        for discrete in (False, True):
            with self.subTest(discrete=discrete):
                self.check_parameter_updates(discrete, max_grad_norm=1000.0)

    def test_gradient_clipping(self):
        """Gradient clipping."""
        for discrete in (False, True):
            with self.subTest(discrete=discrete):
                self.check_parameter_updates(discrete, max_grad_norm=0.05)

    def test_constant_advantages_are_finite(self):
        """Edge case: constant advantages stay finite."""
        for discrete in (False, True):
            with self.subTest(discrete=discrete):
                model, batch = self.fixture(discrete)
                batch["ret"] = np.ones(4, dtype=np.float32)
                batch["base"] = np.zeros(4, dtype=np.float32)
                before = copy.deepcopy(model.state_dict())
                cfg = ppo.PPOConfig(n_epochs=1, minibatch_size=4, kl_lambda=0.0, ent_coef=0.0)
                stats = ppo.ppo_update(
                    model, torch.optim.SGD(model.parameters(), lr=0.01), batch, cfg
                )
                self.assertTrue(
                    all(np.isfinite(value) for value in stats.values()),
                    "PPO: constant advantages should not produce NaNs",
                )
                for name, value in model.state_dict().items():
                    self.assertTrue(torch.isfinite(value).all())
                    if name.startswith("policy_net.") or name == "log_std":
                        torch.testing.assert_close(
                            value,
                            before[name],
                            msg="PPO: zero advantages and zero regularization give zero policy update",
                        )


class CheckedActions(gym.Wrapper):
    """Check actions during real environment interaction, without rendering."""

    def step(self, action):
        if not self.action_space.contains(action):
            raise AssertionError(f"Invalid action {action!r} for {self.action_space}")
        return self.env.step(action)


class SmokeTests(ControlTestCase):
    def smoke(self, algorithm, discrete):
        env = CheckedActions(
            gym.wrappers.TimeLimit(make_env(discrete=discrete, seed=0), max_episode_steps=16)
        )
        self.addCleanup(env.close)
        log = self.output / f"{algorithm}.csv"
        with contextlib.redirect_stdout(io.StringIO()):
            if algorithm == "ars":
                policy = ars.policy_from_env(env, discrete=discrete)
                ars.train_ars(
                    env, policy, 64, ars.ARSConfig(n_delta=2, n_top=1, n_eval=1, seed=0), log
                )
                self.assertTrue(np.isfinite(policy.get_weights()).all(), "ARS: non-finite weights")
                act = policy.act
            else:
                cfg = ppo.PPOConfig(
                    n_steps=32, n_epochs=1, minibatch_size=16, hidden=8, n_eval=1, seed=0
                )
                policy = ppo.train_ppo(env, 64, cfg, log)
                self.assertTrue(
                    all(torch.isfinite(p).all() for p in policy.parameters()),
                    "PPO: non-finite parameters",
                )
                act = policy.act
        obs, _ = env.reset(seed=0)
        self.assertTrue(env.action_space.contains(act(obs)))
        with log.open() as stream:
            rows = list(csv.DictReader(stream))
        steps = [int(row["timesteps"]) for row in rows]
        self.assertEqual(steps[0], 0)
        self.assertGreaterEqual(steps[-1], 64)
        self.assertTrue(
            all(second > first for first, second in itertools.pairwise(steps)),
            "Training step counts must increase",
        )
        # Initial PPO losses are intentionally NaN before the first update.
        for row in rows[1:]:
            self.assertTrue(
                all(np.isfinite(float(value)) for value in row.values()),
                "Post-update log values should be finite",
            )

    def test_ars_continuous(self):
        """ARS: continuous actions."""
        self.smoke("ars", False)

    def test_ars_discrete(self):
        """ARS: discrete actions."""
        self.smoke("ars", True)

    def test_ppo_continuous(self):
        """PPO: continuous actions."""
        self.smoke("ppo", False)

    def test_ppo_discrete(self):
        """PPO: discrete actions."""
        self.smoke("ppo", True)

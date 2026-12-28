"""Regression checks for reporting, seeding and policy replay."""

import io
import tempfile
import unittest
from contextlib import closing, redirect_stdout
from pathlib import Path

import numpy as np
import torch

from analyze import ARCHIVE, read_runs, summarize
from make_figures import comparison_runs
from pendulum_rl.ars import ARSConfig, policy_from_env
from pendulum_rl.env import make_env
from pendulum_rl.experiment import VIS_SEED, save_policy
from pendulum_rl.ppo import PPOConfig, make_policy, train_ppo
from pendulum_rl.rollout import collect_episode
from plot_results import CHART, chart
from replay import replay


class ReportingTests(unittest.TestCase):
    def test_archived_figure_matches_data(self):
        self.assertEqual(chart(read_runs()), CHART.read_text(encoding="utf-8"))

    def test_half_hit_includes_unsuccessful_seeds(self):
        s = summarize(read_runs()[("ars_continuous", "")])
        self.assertEqual((s["ever"], s["ended"], s["half_hit"]), (3, 3, 14119))

    def test_threshold_and_fixed_rollout_are_distinct(self):
        groups = read_runs()
        s = summarize(groups[("ppo_discrete", "0")])
        self.assertEqual((s["ever"], s["ended"], s["full"]), (5, 3, 4))
        s = summarize(groups[("ppo_continuous", "0")])
        self.assertEqual((s["ever"], s["ended"], s["tilt"]), (5, 0, None))

    def test_bad_archive_is_rejected(self):
        lines = ARCHIVE.read_text().splitlines()
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "bad.csv"
            for content in (
                lines[:-1],
                lines + [lines[-1]],
                [lines[0]],
                [lines[0], "ars_continuous,1"],
                [],
                [lines[0], lines[1].replace("1000.0", "nan")],
            ):
                p.write_text("\n".join(content))
                with self.assertRaises(ValueError):
                    read_runs(p)

    def test_demo_selection_uses_numeric_order_and_final_score(self):
        with tempfile.TemporaryDirectory() as tmp:
            for seed, score in [(0, 42), (2, 1000), (10, 1000)]:
                run = Path(tmp) / "seeds" / f"seed{seed}" / "ars_discrete"
                (run / "episodes").mkdir(parents=True)
                (run / "episodes/after.npz").touch()
                (run / "train.csv").write_text(f"mean_return\n1000\n{score}\n")
            selected = comparison_runs(Path(tmp))
            self.assertEqual(selected["ARS · discrete"].parent.name, "seed2")


class ControllerTests(unittest.TestCase):
    def setUp(self):
        output = tempfile.TemporaryDirectory()
        self.addCleanup(output.cleanup)
        self.folder = Path(output.name)
        (self.folder / "episodes").mkdir()
        self.addCleanup(np.random.set_state, np.random.get_state())
        self.addCleanup(torch.random.set_rng_state, torch.random.get_rng_state())

    def test_action_bins(self):
        with closing(make_env(discrete=True)) as env:
            np.testing.assert_allclose(
                [env.action(i)[0] for i in range(6)], [-3, -1.8, -0.6, 0.6, 1.8, 3]
            )
            with self.assertRaises(ValueError):
                env.action(-1)

    def test_replay_ars_includes_normalization(self):
        with closing(make_env()) as env:
            policy = policy_from_env(env, False)
            policy.norm.update(np.array([[0.01, -0.01, 0.002, 0.03], [0.0, 0.02, 0.01, 0.01]]))
            policy.set_weights(np.array([[0.02, 0.03, 0.04, 0.05]]))
            save_policy(self.folder, policy, ARSConfig(), False)
            ep = collect_episode(env, policy.act, seed=VIS_SEED)
            ep.save(self.folder / "episodes/after.npz")
        self.assertEqual(replay(self.folder).return_, ep.return_)

    def test_replay_ppo_custom_discretization(self):
        with closing(make_env(discrete=True, n_actions=7)) as env:
            cfg = PPOConfig(hidden=8, seed=4)
            policy = make_policy(env, cfg)
            save_policy(self.folder, policy, cfg, True)
            ep = collect_episode(env, lambda x: policy.act(x, deterministic=True), seed=VIS_SEED)
            ep.save(self.folder / "episodes/after.npz")
        self.assertEqual(replay(self.folder).length, ep.length)

    def test_training_is_independent_of_numpy_global_state(self):
        cfg = PPOConfig(n_steps=32, n_epochs=2, minibatch_size=8, hidden=8, n_eval=1, seed=3)
        outputs = []
        for external_seed in (1, 123):
            np.random.seed(external_seed)
            with closing(make_env()) as env, redirect_stdout(io.StringIO()):
                model = train_ppo(env, 64, cfg, self.folder / "log.csv")
            outputs.append(model.state_dict())
        for name in outputs[0]:
            self.assertTrue(torch.equal(outputs[0][name], outputs[1][name]), name)

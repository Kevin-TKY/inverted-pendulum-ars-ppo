"""PPO as in lecture (notes 2.4.2): KL-penalty update with a learned baseline b(s).

Per data-collection epoch j, run pi_theta' for n_j steps, then take N_up gradient steps with
    grad = 1/n sum_i grad log pi_theta(a_i|s_i) * ( w_i * (G_i - b(s_i)) + lambda ),
    w_i = pi_theta(a_i|s_i) / pi_theta'(a_i|s_i),
where G_i is the discounted return-to-go and b is a network regressed onto G (notes Example 2.4).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical, Normal

from pa4.rollout import CsvLogger


@dataclass
class PPOConfig:
    gamma: float = 0.99
    kl_lambda: float = 1.0  # lambda, the KL penalty weight
    lr: float = 3e-4
    n_steps: int = 2048  # n_j, environment steps per data-collection epoch
    minibatch_size: int = 64
    n_epochs: int = 10  # passes over the batch; N_up = n_epochs * n_steps / minibatch_size
    baseline_coef: float = 0.5
    ent_coef: float = 0.0
    max_grad_norm: float = 0.5
    hidden: int = 64
    n_eval: int = 5
    seed: int = 0


def mlp(in_dim: int, out_dim: int, hidden: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(in_dim, hidden),
        nn.Tanh(),
        nn.Linear(hidden, hidden),
        nn.Tanh(),
        nn.Linear(hidden, out_dim),
    )


class PolicyWithBaseline(nn.Module):
    """Stochastic policy pi_theta(a|s) and baseline b(s), as two separate networks."""

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        discrete: bool,
        hidden: int = 64,
        action_low: np.ndarray | None = None,
        action_high: np.ndarray | None = None,
    ):
        super().__init__()
        self.discrete = discrete
        self.action_low = action_low
        self.action_high = action_high
        self.policy_net = mlp(obs_dim, act_dim, hidden)
        self.baseline_net = mlp(obs_dim, 1, hidden)
        if not discrete:
            self.log_std = nn.Parameter(torch.zeros(act_dim))

    def dist(self, obs: torch.Tensor):
        # TODO 6 start
        output = self.policy_net(obs)
        if self.discrete:
            return Categorical(logits=output)
        return Normal(output, self.log_std.exp())
        # TODO 6 end

    def baseline(self, obs: torch.Tensor) -> torch.Tensor:
        return self.baseline_net(obs).squeeze(-1)

    def act(self, obs_np, deterministic: bool = False) -> np.ndarray | int:
        obs = torch.as_tensor(obs_np, dtype=torch.float32).unsqueeze(0)
        with torch.no_grad():
            d = self.dist(obs)
            if deterministic:
                a = d.probs.argmax(-1) if self.discrete else d.mean
            else:
                a = d.sample()
        if self.discrete:
            return int(a.item())
        a_np = a.squeeze(0).cpu().numpy()
        if self.action_low is not None:
            a_np = np.clip(a_np, self.action_low, self.action_high)
        return a_np.astype(np.float32)


def compute_returns(
    rewards: np.ndarray,
    dones: np.ndarray,
    last_baseline: float,
    gamma: float,
) -> np.ndarray:
    """Discounted return-to-go G_t. `dones` is True where an episode ended (fell or hit the limit)."""
    # TODO 7 start
    returns = np.empty_like(rewards, dtype=np.float32)
    running_return = last_baseline
    for t in reversed(range(len(rewards))):
        if dones[t]:
            running_return = 0.0
        running_return = float(rewards[t]) + gamma * running_return
        returns[t] = running_return
    return returns
    # TODO 7 end


def collect_rollout(env, pb: PolicyWithBaseline, n_steps: int, obs):
    obs_buf, act_buf, logp_buf, rew_buf, done_buf, base_buf = [], [], [], [], [], []
    ep_returns = []
    ep_ret = 0.0
    for _ in range(n_steps):
        obs_t = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)
        with torch.no_grad():
            d = pb.dist(obs_t)
            action = d.sample()
            logp = d.log_prob(action)
            if logp.ndim > 1:
                logp = logp.sum(-1)
            base = pb.baseline(obs_t)
        if pb.discrete:
            act_store = act_env = int(action.item())
        else:
            # store the sampled action (its log-prob is logp); send the clipped one to the env
            act_store = action.squeeze(0).cpu().numpy().astype(np.float32)
            act_env = np.clip(act_store, env.action_space.low, env.action_space.high)
        next_obs, reward, terminated, truncated, _ = env.step(act_env)
        done = terminated or truncated
        obs_buf.append(np.asarray(obs, dtype=np.float32))
        act_buf.append(act_store)
        logp_buf.append(float(logp.item()))
        rew_buf.append(float(reward))
        done_buf.append(bool(done))
        base_buf.append(float(base.item()))
        ep_ret += float(reward)
        obs = next_obs
        if done:
            ep_returns.append(ep_ret)
            ep_ret = 0.0
            obs, _ = env.reset()
    return {
        "obs": np.stack(obs_buf),
        "act": np.array(act_buf),
        "logp": np.asarray(logp_buf, dtype=np.float32),
        "rew": np.asarray(rew_buf, dtype=np.float32),
        "done": np.asarray(done_buf, dtype=np.bool_),
        "base": np.asarray(base_buf, dtype=np.float32),
        "last_obs": obs,
        "ep_returns": ep_returns,
    }


def ppo_update(pb: PolicyWithBaseline, optimizer, batch, cfg: PPOConfig) -> dict:
    obs = torch.as_tensor(batch["obs"], dtype=torch.float32)
    if pb.discrete:
        act = torch.as_tensor(batch["act"], dtype=torch.int64)
    else:
        act = torch.as_tensor(batch["act"], dtype=torch.float32)
    old_logp = torch.as_tensor(batch["logp"], dtype=torch.float32)
    ret = torch.as_tensor(batch["ret"], dtype=torch.float32)
    adv = torch.as_tensor(batch["ret"] - batch["base"], dtype=torch.float32)  # G_t - b(s_t)
    adv = (adv - adv.mean()) / (adv.std() + 1e-8)

    n = obs.shape[0]
    idx = np.arange(n)
    stats = {"policy_loss": [], "baseline_loss": [], "entropy": [], "approx_kl": []}
    for _ in range(cfg.n_epochs):
        np.random.shuffle(idx)
        for start in range(0, n, cfg.minibatch_size):
            mb = idx[start : start + cfg.minibatch_size]
            # TODO 8 start
            dist = pb.dist(obs[mb])
            logp = dist.log_prob(act[mb])
            entropy = dist.entropy()
            if not pb.discrete:
                logp = logp.sum(dim=-1)
                entropy = entropy.sum(dim=-1)
            # TODO 8 end

            # TODO 9 start
            ratio = torch.exp(logp - old_logp[mb])
            policy_loss = -(ratio * adv[mb] + cfg.kl_lambda * logp).mean()
            # TODO 9 end

            # TODO 10 start
            baseline_loss = 0.5 * (ret[mb] - pb.baseline(obs[mb])).square().mean()
            # TODO 10 end

            # TODO 11 start
            loss = policy_loss + cfg.baseline_coef * baseline_loss - cfg.ent_coef * entropy.mean()
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(pb.parameters(), cfg.max_grad_norm)
            optimizer.step()
            # TODO 11 end
            with torch.no_grad():
                log_ratio = logp - old_logp[mb]
                stats["policy_loss"].append(policy_loss.item())
                stats["baseline_loss"].append(baseline_loss.item())
                stats["entropy"].append(entropy.mean().item())
                stats["approx_kl"].append(((ratio - 1) - log_ratio).mean().item())
    out = {k: float(np.mean(v)) for k, v in stats.items()}
    with torch.no_grad():
        b_pred = pb.baseline(obs)
        out["explained_var"] = float(1 - (ret - b_pred).var() / (ret.var() + 1e-8))
    return out


def _eval_mean(env, pb: PolicyWithBaseline, n: int, seed: int) -> tuple[float, float]:
    from pa4.rollout import evaluate

    return evaluate(env, lambda o: pb.act(o, deterministic=True), n, seed=seed)


def make_policy(env, cfg: PPOConfig) -> PolicyWithBaseline:
    torch.manual_seed(cfg.seed)
    obs_dim = int(np.prod(env.observation_space.shape))
    discrete = hasattr(env.action_space, "n")
    act_dim = int(env.action_space.n) if discrete else int(np.prod(env.action_space.shape))
    return PolicyWithBaseline(
        obs_dim,
        act_dim,
        discrete=discrete,
        hidden=cfg.hidden,
        action_low=None if discrete else np.asarray(env.action_space.low, dtype=np.float32),
        action_high=None if discrete else np.asarray(env.action_space.high, dtype=np.float32),
    )


STAT_KEYS = ["policy_loss", "baseline_loss", "entropy", "approx_kl", "explained_var"]


def train_ppo(
    env,
    total_timesteps: int,
    cfg: PPOConfig,
    log_path: str,
    pb: PolicyWithBaseline | None = None,
    on_iteration=None,
) -> PolicyWithBaseline:
    """`on_iteration(timesteps, act_fn)` is called after every update (and at step 0)."""
    if pb is None:
        pb = make_policy(env, cfg)
    opt = torch.optim.Adam(pb.parameters(), lr=cfg.lr)
    logger = CsvLogger(log_path, ["timesteps", "iteration", "mean_return", "std_return", *STAT_KEYS])
    greedy = lambda o: pb.act(o, deterministic=True)

    obs, _ = env.reset(seed=cfg.seed)
    timesteps = 0
    iteration = 0
    mean_r, std_r = _eval_mean(env, pb, cfg.n_eval, seed=cfg.seed + 10_000)
    logger.log(
        timesteps=0,
        iteration=0,
        mean_return=mean_r,
        std_return=std_r,
        **{k: float("nan") for k in STAT_KEYS},
    )
    if on_iteration is not None:
        on_iteration(0, greedy)
    print(f"[PPO] iter={iteration:4d} steps={timesteps:7d} eval={mean_r:.1f}±{std_r:.1f}")
    obs, _ = env.reset(seed=cfg.seed)

    while timesteps < total_timesteps:
        roll = collect_rollout(env, pb, cfg.n_steps, obs)
        obs = roll["last_obs"]
        timesteps += cfg.n_steps
        with torch.no_grad():
            last_b = float(pb.baseline(torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)).item())
        roll["ret"] = compute_returns(roll["rew"], roll["done"], last_b, cfg.gamma)
        stats = ppo_update(pb, opt, roll, cfg)
        iteration += 1
        mean_r, std_r = _eval_mean(env, pb, cfg.n_eval, seed=cfg.seed + 10_000)
        logger.log(
            timesteps=timesteps,
            iteration=iteration,
            mean_return=mean_r,
            std_return=std_r,
            **stats,
        )
        if on_iteration is not None:
            on_iteration(timesteps, greedy)
        print(
            f"[PPO] iter={iteration:4d} steps={timesteps:7d} "
            f"eval={mean_r:.1f}±{std_r:.1f}  b-loss={stats['baseline_loss']:.3f}"
        )
        obs, _ = env.reset()
    logger.close()
    return pb

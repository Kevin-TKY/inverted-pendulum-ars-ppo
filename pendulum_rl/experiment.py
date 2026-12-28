"""Run metadata and final policy checkpoints shared by both training commands."""

import json
import platform
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch

from .ars import ARSConfig, policy_from_env
from .env import ENV_ID
from .ppo import PPOConfig, make_policy

VIS_SEED = 12345


def metadata(steps, seeds, workers, n_actions=6):
    """Record the chosen budgets and installed libraries for a local run."""
    return {
        "environment": ENV_ID,
        "target_steps": steps,
        "seeds": list(seeds),
        "workers": workers,
        "torch_threads": torch.get_num_threads(),
        "discrete_actions": n_actions,
        "rollout_seed": VIS_SEED,
        "python": platform.python_version(),
        "system": platform.system(),
        "architecture": platform.machine(),
        "versions": {
            name: version(name) for name in ("torch", "numpy", "gymnasium", "mujoco", "matplotlib")
        },
    }


def save_policy(folder: Path, policy, config, discrete: bool):
    """Store inference state. The ARS normalizer is part of the controller."""
    is_ars = isinstance(config, ARSConfig)
    info = {
        "algorithm": "ars" if is_ars else "ppo",
        "discrete": discrete,
        "n_actions": policy.act_dim if is_ars else policy.policy_net[-1].out_features,
        "config": asdict(config),
    }
    (folder / "policy.json").write_text(json.dumps(info, indent=2) + "\n")
    if is_ars:
        np.savez(
            folder / "ars.npz",
            weights=policy.get_weights(),
            mean=policy.norm.mean,
            square_mean=policy.norm.square_mean,
            count=policy.norm.count,
        )
    else:
        torch.save(policy.state_dict(), folder / "ppo.pt")


def load_controller(folder: Path, env):
    """Return a deterministic action function for the matching environment."""
    info = json.loads((folder / "policy.json").read_text())
    discrete = hasattr(env.action_space, "n")
    if info["discrete"] != discrete or (discrete and info["n_actions"] != env.action_space.n):
        raise ValueError("Checkpoint and environment use different action spaces")
    if info["algorithm"] == "ars":
        policy = policy_from_env(env, discrete)
        with np.load(folder / "ars.npz", allow_pickle=False) as data:
            if data["weights"].shape != policy.W.shape:
                raise ValueError("Incompatible ARS weight shape")
            policy.set_weights(data["weights"])
            policy.norm.mean = data["mean"]
            policy.norm.square_mean = data["square_mean"]
            policy.norm.count = float(data["count"])
        return policy.act
    if info["algorithm"] != "ppo":
        raise ValueError("Unknown checkpoint algorithm")
    policy = make_policy(env, PPOConfig(**info["config"]))
    policy.load_state_dict(torch.load(folder / "ppo.pt", map_location="cpu", weights_only=True))
    policy.eval()
    return lambda obs: policy.act(obs, deterministic=True)

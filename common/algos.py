"""
The RL algorithms the agents and the meta-agent can be trained with.

    sac   Soft Actor-Critic           off-policy, stochastic policy, entropy bonus (default)
    td3   Twin Delayed DDPG           off-policy, deterministic policy, twin critics,
                                      delayed actor updates, target-action smoothing
    ddpg  Deep Deterministic PG       off-policy, deterministic policy, one critic
                                      (TD3 without its three fixes)
    ppo   Proximal Policy Optimization  on-policy, clipped surrogate objective, GAE
    a2c   Advantage Actor-Critic      on-policy, plain policy gradient, short rollouts

Held fixed for every algorithm, so a comparison changes only the learning rule:
  * the network: net_arch hidden layers with ReLU for the actor and every critic
    (PPO and A2C would otherwise default to tanh)
  * the optimizer: AdamW with the run's weight decay (A2C would otherwise use RMSprop)
  * learning rate 3e-4 and discount 0.99
  * the training length: passes × training bars environment steps
  * observations, rewards, and checkpoint selection on validation Sharpe
Everything else is the algorithm's Stable-Baselines3 default, written out in ALGOS
below and recorded in each model's config.json (algo, algo_kwargs).

Exploration differs by family, which is part of what the comparison measures:
SAC, PPO and A2C sample from a Gaussian policy; TD3 and DDPG add Gaussian noise
(σ = 0.1 of the action range) to a deterministic policy.  Evaluation is always
deterministic.

Models trained before this file existed have no "algo" in their config.json;
load_model reads them as SAC, which is what they are.
"""
import json
import os

import numpy as np
import torch
from stable_baselines3 import A2C, DDPG, PPO, SAC, TD3
from stable_baselines3.common.noise import NormalActionNoise

LEARNING_RATE = 3e-4
GAMMA = 0.99
ACTION_NOISE = 0.1          # TD3 / DDPG exploration noise, fraction of the action range
MAX_BUFFER = 100_000        # off-policy replay buffer: min(this, training steps)

ALGOS = {
    "sac":  {"cls": SAC,  "family": "off-policy", "noise": False,
             "kwargs": dict(batch_size=256, tau=0.005, ent_coef="auto",
                            learning_starts=100)},
    "td3":  {"cls": TD3,  "family": "off-policy", "noise": True,
             "kwargs": dict(batch_size=256, tau=0.005, policy_delay=2,
                            target_policy_noise=0.2, target_noise_clip=0.5,
                            learning_starts=100)},
    "ddpg": {"cls": DDPG, "family": "off-policy", "noise": True,
             "kwargs": dict(batch_size=256, tau=0.005, learning_starts=100)},
    "ppo":  {"cls": PPO,  "family": "on-policy", "noise": False,
             "kwargs": dict(n_steps=2048, batch_size=64, n_epochs=10,
                            gae_lambda=0.95, clip_range=0.2, ent_coef=0.0,
                            vf_coef=0.5, max_grad_norm=0.5)},
    "a2c":  {"cls": A2C,  "family": "on-policy", "noise": False,
             "kwargs": dict(n_steps=5, gae_lambda=1.0, ent_coef=0.0, vf_coef=0.5,
                            max_grad_norm=0.5)},
}
NAMES = list(ALGOS)
DEFAULT = "sac"
LABEL = {"sac": "SAC", "td3": "TD3", "ddpg": "DDPG", "ppo": "PPO", "a2c": "A2C"}


def check(algo):
    if algo not in ALGOS:
        raise SystemExit(f"Unknown algorithm {algo!r}; choose one of {', '.join(NAMES)}")
    return algo


def add_algo_arg(parser, default=DEFAULT, flag="--algo", help_who="the models"):
    parser.add_argument(flag, default=default, choices=NAMES,
                        help=f"RL algorithm for {help_who} (default {default})")


def policy_kwargs(net_arch, weight_decay):
    """Same network and optimizer for every algorithm (see the module docstring)."""
    return dict(net_arch=list(net_arch), activation_fn=torch.nn.ReLU,
                optimizer_class=torch.optim.AdamW,
                optimizer_kwargs=dict(weight_decay=float(weight_decay)))


def model_kwargs(algo, timesteps):
    """Algorithm-specific arguments, the shared ones included."""
    spec = ALGOS[check(algo)]
    kw = dict(learning_rate=LEARNING_RATE, gamma=GAMMA, **spec["kwargs"])
    if spec["family"] == "off-policy":
        kw["buffer_size"] = int(min(MAX_BUFFER, max(int(timesteps), 1)))
    return kw


def make_model(algo, env, net_arch, weight_decay, timesteps, seed,
               tensorboard_log=None, verbose=0):
    """A fresh model of `algo` on `env`, ready for model.learn(timesteps)."""
    spec = ALGOS[check(algo)]
    kw = model_kwargs(algo, timesteps)
    if spec["noise"]:
        n = int(np.prod(env.action_space.shape))
        kw["action_noise"] = NormalActionNoise(np.zeros(n), ACTION_NOISE * np.ones(n))
    return spec["cls"]("MlpPolicy", env,
                       policy_kwargs=policy_kwargs(net_arch, weight_decay),
                       tensorboard_log=tensorboard_log, seed=seed, verbose=verbose,
                       **kw)


def algo_settings(algo, timesteps):
    """What config.json records about the algorithm."""
    kw = model_kwargs(algo, timesteps)
    if ALGOS[algo]["noise"]:
        kw["action_noise_sigma"] = ACTION_NOISE
    return {"algo": algo, "algo_family": ALGOS[algo]["family"], "algo_kwargs": kw,
            "activation": "relu"}


def algo_of(model_dir):
    """Algorithm a saved model was trained with (config.json; SAC if absent)."""
    path = os.path.join(model_dir, "config.json")
    if os.path.isfile(path):
        with open(path) as f:
            return json.load(f).get("algo", DEFAULT)
    return DEFAULT


def reward_of(model_dir):
    """Reward an agent was trained with (config.json; utility if absent)."""
    path = os.path.join(model_dir, "config.json")
    if os.path.isfile(path):
        with open(path) as f:
            return json.load(f).get("reward_type", "utility")
    return "utility"


def load_model(path):
    """Load <dir>/<name>(.zip) with the class its config.json names."""
    path = path[:-4] if path.endswith(".zip") else path
    algo = algo_of(os.path.dirname(path))
    return ALGOS[check(algo)]["cls"].load(path)

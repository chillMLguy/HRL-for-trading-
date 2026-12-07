"""
Checks for the algorithm study: the five RL algorithms, how runs pass the choice
on, the guards against mixing algorithms, experiment.py and compare_dashboard.py.
No real training: each algorithm runs a few hundred steps on synthetic prices.

    python tests/test_algos.py
"""
import json
import os
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

import gymnasium as gym
import numpy as np
import pandas as pd
import torch

import config
config.USE_VIX = False
from common import algos
from common.algos import ALGOS, algo_of, algo_settings, load_model, make_model
from common.experiment import (cell_settings, settings_mismatch, variant_flags,
                               variant_label)

PASS, FAIL = 0, 0


def check(name, ok):
    global PASS, FAIL
    print(("✓ " if ok else "✗ FAIL ") + name)
    PASS, FAIL = PASS + bool(ok), FAIL + (not ok)


def raises(fn, exc=Exception):
    try:
        fn()
    except exc:
        return True
    return False


tmp = tempfile.mkdtemp()
env_vars = {**os.environ, "HRL_USE_VIX": "0", "OMP_NUM_THREADS": "1"}

# ── registry ────────────────────────────────────────────────────────────────
check("five algorithms, SAC the default for agents and meta-agent",
      algos.NAMES == ["sac", "td3", "ddpg", "ppo", "a2c"]
      and config.AGENT_ALGO == "sac" and config.META_ALGO == "sac")
check("off-policy: SAC, TD3, DDPG; on-policy: PPO, A2C; noise only for TD3 and DDPG",
      [ALGOS[a]["family"] for a in algos.NAMES] ==
      ["off-policy"] * 3 + ["on-policy"] * 2
      and [a for a in algos.NAMES if ALGOS[a]["noise"]] == ["td3", "ddpg"])
check("an unknown algorithm is refused", raises(lambda: algos.check("dqn"), SystemExit))


class Box4(gym.Env):
    """A 4-dimensional action like the meta-agent's (three agents + cash)."""
    observation_space = gym.spaces.Box(-1, 1, (6,), np.float32)
    action_space = gym.spaces.Box(-1, 1, (4,), np.float32)

    def reset(self, seed=None, options=None):
        self.t = 0
        return np.zeros(6, np.float32), {}

    def step(self, a):
        self.t += 1
        return (np.full(6, 0.1 * self.t % 1, np.float32), float(-np.sum(a ** 2)),
                self.t >= 30, False, {"net_ret": 0.0})


def optimizers(model):
    if hasattr(model, "actor"):
        return [model.actor.optimizer, model.critic.optimizer]
    return [model.policy.optimizer]


def hidden(model):
    if hasattr(model, "actor") and hasattr(model.actor, "latent_pi"):     # SAC
        mods = model.actor.latent_pi
    elif hasattr(model, "actor"):                                          # TD3, DDPG
        mods = list(model.actor.mu)[:-2]
    else:                                                                  # PPO, A2C
        mods = model.policy.mlp_extractor.policy_net
    lin = [m for m in mods if isinstance(m, torch.nn.Linear)]
    act = [m for m in mods if isinstance(m, (torch.nn.ReLU, torch.nn.Tanh))]
    return [m.out_features for m in lin], {type(a).__name__ for a in act}


from env.trading_env import TradingEnv
rng = np.random.default_rng(0)
N = 600
dates = pd.bdate_range("2012-01-02", periods=N)
prices = pd.Series(100 * np.exp(np.cumsum(rng.normal(3e-4, 0.01, N))), index=dates)
obs_check = TradingEnv(prices.iloc[400:], preset="balanced", vix=False,
                       eval_mode=True)

for name in algos.NAMES:
    env = TradingEnv(prices.iloc[:400], preset="balanced", vix=False)
    model = make_model(name, env, [8, 8], 0.03, timesteps=300, seed=0)
    model.learn(300)
    opts = optimizers(model)
    sizes, acts = hidden(model)
    check(f"{name}: AdamW, weight decay 0.03, learning rate 3e-4",
          all(isinstance(o, torch.optim.AdamW) for o in opts)
          and all(g["weight_decay"] == 0.03 and abs(g["lr"] - 3e-4) < 1e-12
                  for o in opts for g in o.param_groups))
    check(f"{name}: hidden layers [8, 8] with ReLU", sizes == [8, 8] and acts == {"ReLU"})
    d = os.path.join(tmp, f"{name}_agent")
    os.makedirs(d)
    model.save(os.path.join(d, "best_model"))
    with open(os.path.join(d, "config.json"), "w") as f:
        json.dump(algo_settings(name, 300), f)
    again = load_model(os.path.join(d, "best_model"))
    obs, _ = obs_check.reset()
    a1, _ = model.predict(obs, deterministic=True)
    a2, _ = again.predict(obs, deterministic=True)
    check(f"{name}: load_model reads the class from config.json, same actions",
          type(again).__name__ == type(model).__name__ and np.allclose(a1, a2)
          and algo_of(d) == name)
    m4 = make_model(name, Box4(), [8], 0.0, timesteps=200, seed=0)
    m4.learn(120)
    a, _ = m4.predict(np.zeros(6, np.float32), deterministic=True)
    noise = getattr(m4, "action_noise", None)
    check(f"{name}: works with the meta-agent's 4-dim action"
          + (" and 4-dim exploration noise" if ALGOS[name]["noise"] else ""),
          a.shape == (4,) and np.all(np.abs(a) <= 1.0)
          and (noise is None if not ALGOS[name]["noise"]
               else noise._sigma.shape == (4,) and np.allclose(noise._sigma, 0.1)))

cfg = algo_settings("td3", 50_000)
check("config.json records algorithm, family and every non-network argument",
      cfg["algo"] == "td3" and cfg["algo_family"] == "off-policy"
      and cfg["algo_kwargs"]["buffer_size"] == 50_000
      and cfg["algo_kwargs"]["policy_delay"] == 2
      and cfg["algo_kwargs"]["action_noise_sigma"] == 0.1)
check("replay buffer capped at 100k; on-policy has none",
      algo_settings("sac", 10**7)["algo_kwargs"]["buffer_size"] == 100_000
      and "buffer_size" not in algo_settings("ppo", 10**7)["algo_kwargs"])
old = os.path.join(tmp, "old_agent")
os.makedirs(old)
algos.SAC("MlpPolicy", TradingEnv(prices.iloc[:200], preset="balanced", vix=False),
          seed=0).save(os.path.join(old, "best_model"))
check("a model from before the study (no config.json) loads as SAC",
      algo_of(old) == "sac" and type(load_model(os.path.join(old, "best_model.zip")))
      .__name__ == "SAC")

# ── train_agents.py with another algorithm ──────────────────────────────────
csv = os.path.join(tmp, "prices.csv")
pd.DataFrame({"SPY": prices}).rename_axis("Date").reset_index().to_csv(csv, index=False)
out = os.path.join(tmp, "run")
r = subprocess.run([sys.executable, "train_agents.py", "--start", "2012-01-01",
                    "--end", "2015-01-01", "--outdir", out, "--agents", "balanced",
                    "--workers", "1", "--no_cnn", "--net_arch", "8,8",
                    "--steps", "1200", "--algo", "td3", "--data_csv", csv],
                   cwd=ROOT, env=env_vars, capture_output=True, text=True)
adir = os.path.join(out, "models", "balanced_agent")
acfg = json.load(open(os.path.join(adir, "config.json"))) \
    if os.path.isfile(os.path.join(adir, "config.json")) else {}
if r.returncode:
    print(r.stdout[-1500:], r.stderr[-1500:])
check("train_agents.py --algo td3 trains TD3 and records it with the training time",
      acfg.get("algo") == "td3" and acfg.get("train_seconds", 0) > 0
      and type(load_model(os.path.join(adir, "best_model"))).__name__ == "TD3")


# ── launchers pass the algorithm on ─────────────────────────────────────────
def first_commands(script, argv, n=1):
    """Run a launcher until it starts n child scripts; return their command lines."""
    code = f"""
import sys, subprocess, json
sys.argv = {[script] + argv!r}
seen = []
def stop(cmd, *a, **k):
    seen.append(cmd)
    if len(seen) >= {n}:
        print(json.dumps(seen)); sys.exit(0)
    class R: returncode = 0
    return R()
subprocess.run = stop
import runpy; runpy.run_path({script!r}, run_name='__main__')
"""
    r = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True,
                       text=True, env=env_vars)
    try:
        return json.loads(r.stdout.strip().splitlines()[-1])
    except (IndexError, ValueError):
        print(r.stdout[-1500:], r.stderr[-1500:])
        return [[]] * n


def value(cmd, flag):
    return cmd[cmd.index(flag) + 1] if flag in cmd else None


for script, extra in (("walk_forward.py", ["--outroot", os.path.join(tmp, "wf"),
                                           "--years", "2015", "--seeds", "0"]),
                      ("run_all.py", ["--outdir", os.path.join(tmp, "ra")])):
    cmds = first_commands(script, extra + ["--crossfit", "--algo", "td3"], n=4)
    check(f"{script} --algo td3: agents, fold agents and meta-agent all get td3",
          value(cmds[0], "--algo") == "td3" and value(cmds[2], "--algo") == "td3"
          and value(cmds[3], "--algo") == "td3")
    cmds = first_commands(script, extra + ["--crossfit", "--agent_algo", "ppo",
                                           "--meta_algo", "sac"], n=4)
    check(f"{script} --agent_algo ppo --meta_algo sac: each level its own",
          value(cmds[0], "--algo") == "ppo" and value(cmds[2], "--algo") == "ppo"
          and value(cmds[3], "--algo") == "sac")
    cmds = first_commands(script, extra, n=1)
    check(f"{script} without a flag: SAC as before", value(cmds[0], "--algo") == "sac")


def fake_cell(root, year, seed, algo="sac", meta=None):
    d = os.path.join(root, f"fold{year}", f"seed{seed}")
    configs = {"aggressive_agent": {"algo": algo, "net_arch": [32, 32], "passes": 15.0},
               "phase2": {"algo": algo, **(meta or {})}}
    for sub, cfg in configs.items():
        os.makedirs(os.path.join(d, "models", sub), exist_ok=True)
        with open(os.path.join(d, "models", sub, "config.json"), "w") as f:
            json.dump(cfg, f)
    open(os.path.join(d, "phase2_returns.csv"), "w").write("date,meta_rl\n")
    return d


wf_root = os.path.join(tmp, "wf_guard")
fake_cell(wf_root, 2015, 0, "sac")
r = subprocess.run([sys.executable, "walk_forward.py", "--outroot", wf_root, "--years",
                    "2015", "--seeds", "0", "--algo", "td3"], cwd=ROOT,
                   capture_output=True, text=True, env=env_vars)
check("walk_forward.py will not count a finished SAC cell as a TD3 cell",
      r.returncode != 0 and "Use another --outroot" in (r.stdout + r.stderr))
r = subprocess.run([sys.executable, "walk_forward.py", "--outroot", wf_root, "--years",
                    "2015", "--seeds", "0"], cwd=ROOT, capture_output=True, text=True,
                   env=env_vars)
check("... but skips it when the algorithm matches", r.returncode == 0
      and "done, skip" in r.stdout)

# ── experiment bookkeeping ──────────────────────────────────────────────────
check("variant labels: the value, or flag_value when the value is not a name",
      variant_label("algo", "td3") == "td3"
      and variant_label("cost_pct", "0.0002") == "cost_pct_0.0002"
      and variant_label("no_hmm", "on") == "no_hmm_on")
check("variant flags: value flags and on/off switches",
      variant_flags("algo", "ppo", False) == ["--algo", "ppo"]
      and variant_flags("no_hmm", "on", True) == ["--no_hmm"]
      and variant_flags("no_hmm", "off", True) == []
      and raises(lambda: variant_flags("no_hmm", "maybe", True), SystemExit))
check("settings check: passes within the step floor are the same, cost is exact",
      not settings_mismatch({"agent_passes": 15.3, "cost_pct": 2e-5},
                            {"agent_passes": 15.0, "cost_pct": 2e-5})
      and settings_mismatch({"cost_pct": 2e-4}, {"cost_pct": 2e-5})
      == [("cost_pct", 2e-4, 2e-5)])


def experiment(*argv):
    return subprocess.run([sys.executable, "experiment.py", *argv], cwd=ROOT,
                          capture_output=True, text=True, env=env_vars)


exp_root = os.path.join(tmp, "exp")
r = experiment("--outroot", exp_root, "--vary", "algo", "sac", "ppo", "--years",
               "2020", "2021", "--seeds", "0", "--crossfit", "--dry_run")
lines = [l for l in r.stdout.splitlines() if l.strip().startswith("$")]
check("experiment.py interleaves cells: every variant on 2020 seed 0 first",
      len(lines) == 4 and "/sac --years 2020" in lines[0]
      and "/ppo --years 2020" in lines[1] and "--algo ppo" in lines[1]
      and all("--crossfit" in l for l in lines))
r = experiment("--outroot", exp_root, "--vary", "algo", "sac", "ppo", "--algo", "td3",
               "--dry_run")
check("experiment.py refuses the varied flag among the shared ones",
      r.returncode != 0 and "varied setting" in (r.stdout + r.stderr))
r = experiment("--outroot", exp_root, "--vary", "bogus", "1", "2", "--dry_run")
check("experiment.py refuses a flag walk_forward.py does not have",
      r.returncode != 0 and "no --bogus" in (r.stdout + r.stderr))
old_run = os.path.join(tmp, "old_sac")
fake_cell(old_run, 2020, 0, "sac", meta={"cost_pct": 2e-4, "training_mode": "crossfit"})
r = experiment("--outroot", exp_root, "--vary", "algo", "sac", "ppo", "--years", "2020",
               "--seeds", "0", "--crossfit", "--reuse", f"sac={old_run}",
               "--report_only")
check("--reuse stops when the reused cells were run with other settings",
      r.returncode != 0 and "cost_pct" in (r.stdout + r.stderr))

import experiment as E
check("resuming with another --workers is the same experiment; other flags are not",
      E.result_args(["--crossfit", "--workers", "1"]) == E.result_args(["--crossfit"])
      and E.result_args(["--quick"]) != E.result_args(["--crossfit"]))

# ── comparison dashboard on two real walk-forward runs in the repo ──────────
import compare_dashboard as C
if os.path.isdir("runs/wf_2025") and os.path.isdir("runs/wf_2020_2025"):
    specs = [{"label": "a", "name": "A", "root": "runs/wf_2025"},
             {"label": "b", "name": "B", "root": "runs/wf_2020_2025"}]
    payload, variants, rows = C.build({"name": "t", "factor": "run", "baseline": "a"},
                                      specs, 60)
    secs = [s["id"] for s in payload[0]["sections"]]
    check("comparison view: overview, meta-agents, behaviour, agents, training, settings",
          secs == ["overview", "meta", "behaviour", "agents", "training", "settings"])
    check("statistics use only the cells both variants have (2025, seeds 0-2)",
          sorted(variants[1]["run"]["wf_cells"]) == [(2025, 0), (2025, 1), (2025, 2)]
          and variants[1]["n_cells"] == 30)
    check("each variant's own full dashboard follows the comparison",
          len(payload) == 3 and payload[2]["id"].startswith("B: "))
    names, diff, pval = C.pairwise([v for v in variants if v["run"] is not None])
    check("pairwise matrix: row minus column, antisymmetric, p in [0, 1]",
          np.allclose(diff, -diff.T, equal_nan=True)
          and np.nanmin(pval) >= 0 and np.nanmax(pval) <= 1)
    out_html = os.path.join(tmp, "cmp.html")
    C.write(payload, out_html, "Comparison: t")
    text = open(out_html, encoding="utf-8").read()
    check("one self-contained HTML with the comparison title and view selector",
          "<h1>Comparison: t</h1>" in text and "View <select" in text)
else:
    print("(runs/wf_2025 or runs/wf_2020_2025 missing: dashboard checks skipped)")

print(f"\n{PASS} passed, {FAIL} failed")
sys.exit(1 if FAIL else 0)

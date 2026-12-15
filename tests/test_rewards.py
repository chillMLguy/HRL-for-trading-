"""
Checks for the reward study: the three agent rewards, the three meta-agent
rewards (with the fixed-split book behind 'dir'), how the scripts pass them on,
agent sharing (--agents_from) and the 3 × 3 grid in experiment.py.

    python tests/test_rewards.py
"""
import json
import os
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

import numpy as np
import pandas as pd

import config
config.USE_VIX = False
from env.rewards import DifferentialSharpe, DOWNSIDE_LAMBDA_MULT
from env.trading_env import TradingEnv
from env.meta_env import MetaTradingEnv
from regime.allocators import AGENT_ORDER
from common.experiment import agents_mismatch, copy_agents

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
rng = np.random.default_rng(0)
N = 700
dates = pd.bdate_range("2012-01-02", periods=N)
prices = pd.Series(100 * np.exp(np.cumsum(rng.normal(3e-4, 0.012, N))), index=dates)

# ── agent rewards ───────────────────────────────────────────────────────────
print("Agent rewards")


def roll(reward_type, actions, preset="balanced"):
    env = TradingEnv(prices, preset=preset, vix=False, eval_mode=True,
                     reward_type=reward_type, cost_pct=2e-5)
    env.reset()
    out = []
    for a in actions:
        _, r, done, _, info = env.step(np.array([a], np.float32))
        out.append((r, info["net_ret"], info["dd_penalty"]))
        if done:
            break
    return env, out


acts = rng.uniform(-1, 1, 300)
lam = config.AGENT_PRESETS["balanced"]["lam_var"]
env_u, u = roll("utility", acts)
check("utility: 100·(r − ½λr²) − drawdown penalty, as before",
      all(abs(r - (100 * np.float32(n - 0.5 * lam * n * n) - d)) < 1e-4 for r, n, d in u))
env_d, dn = roll("downside", acts)
gains = [(r, n, d) for r, n, d in dn if n > 0]
losses = [(r, n, d) for r, n, d in dn if n < 0]
check("downside: gains are not penalised", gains and all(
    abs(r - (100 * n - d)) < 1e-4 for r, n, d in gains))
check("downside: losses penalised with 2λ",
      losses and all(abs(r - (100 * (n - 0.5 * DOWNSIDE_LAMBDA_MULT * lam * n * n) - d))
                     < 1e-4 for r, n, d in losses))
check("same positions and returns under every agent reward",
      np.allclose([n for _, n, _ in u], [n for _, n, _ in dn]))
env_s, ds = roll("dsr", acts)
ref = DifferentialSharpe(eta=config.DSR_ETA)
check("dsr: the differential Sharpe of the agent's net return, minus drawdown penalty",
      all(abs(r - (ref.step(n) - d)) < 1e-4 for r, n, d in ds))
check("dsr: bounded after warm-up", all(abs(r + d) <= 10.0 + 1e-6 for r, _, d in ds[25:]))
env_s.reset()
check("dsr: a new episode starts the differential Sharpe afresh", env_s._dsr.n == 0)
check("an unknown agent reward is refused",
      raises(lambda: TradingEnv(prices, vix=False, reward_type="sortino"), ValueError))
check("default agent reward is utility", TradingEnv(prices, vix=False).reward_type == "utility"
      and config.AGENT_REWARD == "utility")

# ── meta rewards ────────────────────────────────────────────────────────────
print("Meta-agent rewards")
stream = rng.uniform(-1, 1, size=(N, len(AGENT_ORDER)))
kw = dict(cost_pct=2e-4, use_cash=True, vol_target=0.10, eval_mode=True,
          start_index=300, proposal_stream=stream)
meta_acts = rng.normal(0, 1, size=(250, len(AGENT_ORDER) + 1)).astype(np.float32)


def meta_roll(kind, actions):
    env = MetaTradingEnv(prices, {}, meta_reward=kind, **kw)
    env.reset()
    infos, rews = [], []
    for a in actions:
        props = env._proposals_pos.copy()          # info["proposals"] is the next day's
        _, r, done, _, info = env.step(a)
        info = dict(info, used_proposals=props)
        infos.append(info)
        rews.append(r)
        if done:
            break
    return env, infos, rews


env_m, infos, _ = meta_roll("dir", meta_acts)
caps = np.array([config.AGENT_PRESETS[n]["max_pos"] for n in AGENT_ORDER])
pos_prev, ok = 0.0, True
for info in infos:
    raw = np.sum(info["used_proposals"]) / (len(AGENT_ORDER) + 1)
    pos = float(np.clip(raw * info["lever"], -env_m._env.max_pos, env_m._env.max_pos))
    want = pos * info["price_ret"] - 2e-4 * abs(pos - pos_prev)
    ok &= abs(want - info["fixed_ret"]) < 1e-9
    pos_prev = pos
check("dir: the fixed split = equal weight on agents and cash, same overlay and costs", ok)
_, eq_infos, _ = meta_roll("dir", np.zeros_like(meta_acts))
check("dir: with equal weights the meta-agent IS the fixed split (active return 0)",
      max(abs(i["net_ret"] - i["fixed_ret"]) for i in eq_infos) < 1e-6)
_, i_dsr, r_dsr = meta_roll("dsr", meta_acts)
_, i_dir, r_dir = meta_roll("dir", meta_acts)
check("dsr and dir trade identically; only the reward differs",
      np.allclose([i["net_ret"] for i in i_dsr], [i["net_ret"] for i in i_dir])
      and not np.allclose(r_dsr, r_dir))
_, _, r_util = meta_roll("utility", meta_acts)
_, _, r_comp = meta_roll("composite", meta_acts)
check("utility is the old composite reward under a clearer name", np.allclose(r_util, r_comp))
check("the meta-agent's execution env always uses the utility formula",
      MetaTradingEnv(prices, {}, meta_reward="dsr", **kw)._env.reward_type == "utility")
check("an unknown meta reward is refused",
      raises(lambda: MetaTradingEnv(prices, {}, meta_reward="sortino", **kw), AssertionError))

# ── train_agents.py records the reward ──────────────────────────────────────
csv = os.path.join(tmp, "prices.csv")
pd.DataFrame({"SPY": prices}).rename_axis("Date").reset_index().to_csv(csv, index=False)
out = os.path.join(tmp, "run")
r = subprocess.run([sys.executable, "train_agents.py", "--start", "2012-01-01",
                    "--end", "2014-06-01", "--outdir", out, "--agents", "balanced",
                    "--workers", "1", "--no_cnn", "--net_arch", "8,8", "--steps", "1200",
                    "--algo", "ppo", "--agent_reward", "dsr", "--data_csv", csv],
                   cwd=ROOT, env=env_vars, capture_output=True, text=True)
cfg_path = os.path.join(out, "models", "balanced_agent", "config.json")
acfg = json.load(open(cfg_path)) if os.path.isfile(cfg_path) else {}
if r.returncode:
    print(r.stdout[-1500:], r.stderr[-1500:])
check("train_agents.py --agent_reward dsr trains and records it",
      acfg.get("reward_type") == "dsr" and acfg.get("reward") == "differential_sharpe+dd_zones")


# ── launchers pass the rewards on ───────────────────────────────────────────
def first_commands(script, argv, n=1):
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
    cmds = first_commands(script, extra + ["--crossfit", "--agent_reward", "downside",
                                           "--meta_reward", "dir"], n=4)
    check(f"{script}: agents and fold agents get downside, the meta-agent dir",
          value(cmds[0], "--agent_reward") == "downside"
          and value(cmds[2], "--agent_reward") == "downside"
          and value(cmds[3], "--meta_reward") == "dir")


# ── agent sharing ───────────────────────────────────────────────────────────
print("Agent sharing")


def fake_cell(root, year, seed, reward="utility", meta_reward="dsr", finished=True,
              cost=2e-5):
    d = os.path.join(root, f"fold{year}", f"seed{seed}")
    for name in AGENT_ORDER:
        a = os.path.join(d, "models", f"{name}_agent")
        os.makedirs(a, exist_ok=True)
        open(os.path.join(a, "best_model.zip"), "w").write("x")
        json.dump({"algo": "sac", "reward_type": reward, "net_arch": [32, 32],
                   "weight_decay": 0.01, "cost_pct": cost,
                   "seed": seed + config.agent_seed_offset(name),
                   "passes": 15.0}, open(os.path.join(a, "config.json"), "w"))
    p1 = os.path.join(d, "models", "phase1")
    os.makedirs(p1, exist_ok=True)
    open(os.path.join(p1, "hmm_model.pkl"), "w").write("x")
    json.dump({"train_start": "1993-02-01", "train_end": f"{year - 1}-12-31"},
              open(os.path.join(p1, "config.json"), "w"))
    cf = os.path.join(d, "crossfit")
    os.makedirs(cf, exist_ok=True)
    open(os.path.join(cf, "proposals.csv"), "w").write("date\n")
    json.dump({"folds": 4}, open(os.path.join(cf, "config.json"), "w"))
    if finished:
        os.makedirs(os.path.join(d, "models", "phase2"), exist_ok=True)
        json.dump({"algo": "sac", "meta_reward": meta_reward},
                  open(os.path.join(d, "models", "phase2", "config.json"), "w"))
        open(os.path.join(d, "phase2_returns.csv"), "w").write("date,meta_rl\n")
    return d


want = {"algo": "sac", "reward_type": "utility", "net_arch": [32, 32], "weight_decay": 0.01,
        "cost_pct": 2e-5, "seed": 0, "passes": 15.0, "train_start": "1993-02-01",
        "train_end": "2014-12-31", "crossfit": True, "cf_folds": 4}
src = fake_cell(os.path.join(tmp, "owner"), 2015, 0)
check("saved agents with the same settings can be reused", agents_mismatch(src, want) == [])
check("agents trained with another reward are refused",
      any(k.endswith("reward_type") and (h, w) == ("utility", "downside")
          for k, h, w in agents_mismatch(src, dict(want, reward_type="downside"))))
check("agents of another training window are refused",
      any(k == "train_end" for k, _, _ in agents_mismatch(src, dict(want, train_end="2015-12-31"))))
check("agents trained at another cost are refused",
      any(k.endswith("cost_pct") for k, _, _ in agents_mismatch(src, dict(want, cost_pct=2e-4))))
dst = os.path.join(tmp, "copy")
os.makedirs(os.path.join(dst, "models"), exist_ok=True)
copy_agents(src, dst, want)
check("copy_agents brings agents, HMM and cross-fit data, and records the source",
      all(os.path.isfile(os.path.join(dst, "models", f"{n}_agent", "best_model.zip"))
          for n in AGENT_ORDER)
      and os.path.isfile(os.path.join(dst, "models", "phase1", "hmm_model.pkl"))
      and os.path.isfile(os.path.join(dst, "crossfit", "proposals.csv"))
      and json.load(open(os.path.join(dst, "models", "agents_source.json")))["agents_from"]
      == os.path.normpath(src))

cmds = first_commands("walk_forward.py", ["--outroot", os.path.join(tmp, "wf_share"),
                                          "--years", "2015", "--seeds", "0", "--crossfit",
                                          "--meta_reward", "dir", "--agents_from",
                                          os.path.join(tmp, "owner")], n=1)
check("walk_forward.py --agents_from: no agent training, straight to the meta-agent",
      os.path.basename(cmds[0][1]) == "train_phase2.py" if cmds[0] else False)
r = subprocess.run([sys.executable, "walk_forward.py", "--outroot", os.path.join(tmp, "wf_x"),
                    "--years", "2015", "--seeds", "0", "--crossfit", "--agent_reward",
                    "downside", "--agents_from", os.path.join(tmp, "owner")],
                   cwd=ROOT, env=env_vars, capture_output=True, text=True)
check("walk_forward.py --agents_from stops when the saved agents do not match",
      r.returncode != 0 and "reward_type" in (r.stdout + r.stderr))

guard_root = os.path.join(tmp, "guard")
fake_cell(guard_root, 2015, 0, reward="utility", meta_reward="dsr")
r = subprocess.run([sys.executable, "walk_forward.py", "--outroot", guard_root, "--years",
                    "2015", "--seeds", "0", "--meta_reward", "dir"], cwd=ROOT,
                   capture_output=True, text=True, env=env_vars)
check("walk_forward.py will not count a finished dsr cell as a dir cell",
      r.returncode != 0 and "Use another --outroot" in (r.stdout + r.stderr))

# ── the 3 × 3 experiment ────────────────────────────────────────────────────
print("Grid experiment")


def experiment(*argv):
    return subprocess.run([sys.executable, "experiment.py", *argv], cwd=ROOT,
                          capture_output=True, text=True, env=env_vars)


grid = ["--vary", "agent_reward", "utility", "downside", "dsr",
        "--vary", "meta_reward", "dsr", "utility", "dir"]
r = experiment("--outroot", os.path.join(tmp, "exp"), *grid, "--years", "2015",
               "--seeds", "0", "--crossfit", "--dry_run")
lines = [l for l in r.stdout.splitlines() if l.strip().startswith("$")]
trainers = [l for l in lines if "--agents_from" not in l]
copiers = [l for l in lines if "--agents_from" in l]
check("9 variants: 3 train agents, 6 copy them from the variant with their agent reward",
      len(lines) == 9 and len(trainers) == 3 and len(copiers) == 6
      and all("/utility_dsr" in l.split("--agents_from")[1] for l in copiers
              if "--agent_reward utility" in l)
      and all("/downside_dsr" in l.split("--agents_from")[1] for l in copiers
              if "--agent_reward downside" in l))
check("variants that train agents run first in every cell",
      all("--agents_from" not in l for l in lines[:3]))
check("variant names join the values: agent reward first, then meta reward",
      "utility_dsr" in r.stdout and "dsr_dir" in r.stdout and "downside_utility" in r.stdout)
r = experiment("--outroot", os.path.join(tmp, "exp2"), *grid, "--no_share", "--dry_run",
               "--years", "2015", "--seeds", "0")
check("--no_share trains agents for every variant", "--agents_from" not in r.stdout
      and r.stdout.count("$ ") == 9)
r = experiment("--outroot", os.path.join(tmp, "exp3"), "--vary", "algo", "sac", "ppo",
               "--dry_run", "--years", "2015", "--seeds", "0")
check("agent-level factors (algo) do not share agents", "--agents_from" not in r.stdout)
r = experiment("--outroot", os.path.join(tmp, "exp4"), *grid, "--labels", "a", "b", "c",
               "--dry_run")
check("--labels with two --vary is refused", r.returncode != 0)
reuse_root = os.path.join(tmp, "old_sac")
fake_cell(reuse_root, 2015, 0)
r = experiment("--outroot", os.path.join(tmp, "exp5"), *grid, "--years", "2015",
               "--seeds", "0", "--crossfit", "--reuse", f"utility_dsr={reuse_root}",
               "--dry_run")
check("a reused folder becomes the agent source of its row",
      r.stdout.count(f"--agents_from {reuse_root}") == 2
      and "8 cells" not in r.stdout and "1 already finished" in r.stdout)

print(f"\n{PASS} passed, {FAIL} failed")
sys.exit(1 if FAIL else 0)

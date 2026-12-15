"""
Checks for the ladder study (Experiment A4): the risk ladder of n agents, the
rule-based allocators and the meta-agent for any n, per-agent seeds, partial reuse
of agents between ladders (--agents_from), the launchers' --n_agents, and the
n_agents experiment.

    python tests/test_ladder.py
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
from common.agents import check_agents
from common.experiment import agents_mismatch, copy_agents

PASS, FAIL = 0, 0


def check(name, ok):
    global PASS, FAIL
    print(("✓ " if ok else "✗ FAIL ") + name)
    PASS, FAIL = PASS + bool(ok), FAIL + (not ok)


tmp = tempfile.mkdtemp()
env_vars = {**os.environ, "HRL_USE_VIX": "0", "OMP_NUM_THREADS": "1"}
env_vars.pop("HRL_N_AGENTS", None)


def py(code, n_agents=None):
    """Run code in a fresh interpreter (config reads HRL_N_AGENTS at import)."""
    env = dict(env_vars, **({"HRL_N_AGENTS": str(n_agents)} if n_agents else {}))
    r = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True,
                       text=True, env=env)
    if r.returncode:
        print(r.stdout[-1500:], r.stderr[-2500:])
    return r


# ── the ladder ──────────────────────────────────────────────────────────────
print("Risk ladder")
OLD = {"aggressive": dict(lam_var=2.0, max_pos=1.0, dd_free=0.04, dd_max=0.20),
       "balanced": dict(lam_var=12.0, max_pos=0.6, dd_free=0.03, dd_max=0.12),
       "conservative": dict(lam_var=40.0, max_pos=0.3, dd_free=0.02, dd_max=0.08)}
check("3 agents: exactly the three calibrated presets, in the old order",
      config.risk_ladder(3) == OLD and list(config.risk_ladder(3)) == list(OLD))
check("the default ladder is the 3-agent one", config.AGENT_PRESETS == OLD)
check("1 agent: the aggressive one (with cash, the full exposure range)",
      config.risk_ladder(1) == {"aggressive": OLD["aggressive"]})
check("5 agents add risk75 and risk25 between the anchors",
      list(config.risk_ladder(5)) == ["aggressive", "risk75", "balanced", "risk25",
                                      "conservative"])
check("7 agents add risk83, risk67, risk33, risk17",
      list(config.risk_ladder(7)) == ["aggressive", "risk83", "risk67", "balanced",
                                      "risk33", "risk17", "conservative"])
check("the 3-agent ladder is inside the 5- and 7-agent ones (nested design)",
      all(set(OLD) <= set(config.risk_ladder(n)) for n in (5, 7))
      and "aggressive" in config.risk_ladder(1))
ok = True
for n in range(2, config.MAX_AGENTS + 1):
    lad = config.risk_ladder(n)
    us = [config.agent_level(a) for a in lad]
    ok &= np.allclose(np.diff(us), -1 / (n - 1))
    for key, sign in (("lam_var", 1), ("max_pos", -1), ("dd_free", -1), ("dd_max", -1)):
        vals = [lad[a][key] for a in lad]          # riskiest first
        ok &= all(sign * d > 0 for d in np.diff(vals))
check("every ladder up to 11: even risk levels; risk aversion rises, cap and "
      "drawdown zones fall from the riskiest agent to the most conservative", ok)
mid = config.ladder_preset(0.25)
check("between two anchors every parameter is the geometric mean at the midpoint",
      all(abs(mid[k] - np.sqrt(OLD["balanced"][k] * OLD["conservative"][k]))
          <= 5e-4 * mid[k] for k in mid))
names = {}
for n in range(1, config.MAX_AGENTS + 1):
    for u in config.ladder_levels(n):
        names.setdefault(config.agent_name(u), set()).add(round(u, 12))
check("names and levels match one to one in every ladder",
      all(len(v) == 1 and abs(config.agent_level(k) - next(iter(v))) < 1e-12
          for k, v in names.items()))
offsets = [config.agent_seed_offset(a) for a in names]
check("seed offsets: 0, 1, 2 for the anchors (as before), distinct for all agents",
      [config.agent_seed_offset(a) for a in OLD] == [0, 1, 2]
      and len(set(offsets)) == len(offsets) and max(offsets) < 1000)


def raises(fn, exc=Exception):
    try:
        fn()
    except exc:
        return True
    return False


check("a ladder of 0 or 12 agents is refused",
      raises(lambda: config.risk_ladder(0)) and raises(lambda: config.risk_ladder(12)))

# ── allocators and the meta-agent for any n ─────────────────────────────────
print("Allocators and meta-agent")
ALLOC = """
import json, numpy as np, pandas as pd, config
config.USE_VIX = False
from regime.allocators import *
from env.meta_env import MetaTradingEnv
lev = np.array([config.agent_level(a) for a in AGENT_ORDER])
hmm = ladder_weight_map(HMMAllocator.DEFAULT_WEIGHT_MAP_3x3)
vr = np.array(list(VolatilityRegimeAllocator.DEFAULT_WEIGHT_MAP.values()))
rng = np.random.default_rng(1)
N = 500
prices = pd.Series(100 * np.exp(np.cumsum(rng.normal(3e-4, 0.012, N))),
                   index=pd.bdate_range("2012-01-02", periods=N))
stream = rng.uniform(-1, 1, size=(N, N_AGENTS))
env = MetaTradingEnv(prices, {}, cost_pct=2e-5, use_cash=True, vol_target=0.10,
                     eval_mode=True, start_index=300, proposal_stream=stream)
env.reset()
rews = []
for t in range(60):
    a = rng.normal(0, 1, N_AGENTS + 1).astype(np.float32)
    _, r, done, _, info = env.step(a)
    rews.append(r)
print(json.dumps({"agents": AGENT_ORDER, "hmm_rows": hmm.sum(1).tolist(),
                  "vr_rows": vr.sum(1).tolist(), "hmm_risk": (hmm @ lev).tolist(),
                  "vr_risk": (vr @ lev).tolist(), "hmm": hmm.tolist(),
                  "act": int(env.action_space.shape[0]), "obs": int(env.observation_space.shape[0]),
                  "K": int(env._K), "finite": bool(np.isfinite(rews).all())}))
"""
res = {}
for n in (1, 3, 5, 7):
    r = py(ALLOC, n)
    res[n] = json.loads(r.stdout.strip().splitlines()[-1]) if r.returncode == 0 else {}
check("HRL_N_AGENTS sets the ladder of a process",
      all(res[n].get("agents") == list(config.risk_ladder(n)) for n in res))
check("3 agents: the HMM map is the old 3×3 map, unchanged",
      res[3].get("hmm") == [[0.45, 0.30, 0.25], [0.10, 0.40, 0.50], [0.05, 0.30, 0.65]])
check("every ladder: allocator weights sum to 1 in every state",
      all(np.allclose(res[n]["hmm_rows"], 1) and np.allclose(res[n]["vr_rows"], 1)
          for n in res if res[n]))
check("every ladder: the rule-based allocators move down the ladder as vol rises",
      all(res[n]["hmm_risk"][0] > res[n]["hmm_risk"][1] > res[n]["hmm_risk"][2]
          and res[n]["vr_risk"][0] > res[n]["vr_risk"][2] for n in (3, 5, 7)))
check("meta-agent: one action per agent plus cash (2, 4, 6, 8)",
      [res[n].get("act") for n in (1, 3, 5, 7)] == [2, 4, 6, 8])
check("meta-agent: observation grows by 3 per agent, rollouts stay finite",
      all(res[n]["obs"] - res[1]["obs"] == 3 * (n - 1) and res[n]["finite"]
          for n in (3, 5, 7)))
try:
    check_agents(["aggressive", "risk75", "balanced", "risk25", "conservative"], "run x")
    stopped = ""
except SystemExit as e:
    stopped = str(e)
check("a run with another ladder stops with the HRL_N_AGENTS hint",
      "HRL_N_AGENTS=5" in stopped)

# ── per-agent seeds ─────────────────────────────────────────────────────────
print("Seeds")
SEEDS = """
import sys, json
import train_agents
seen = []
train_agents._train_worker = lambda a: seen.append((a[0], a[4]))
sys.argv = ["train_agents.py", "--seed", "100", "--workers", "1", "--steps", "1000",
            "--start", "2010-01-01", "--end", "2015-12-31"] + %s
train_agents.main()
print(json.dumps(seen))
"""
r3 = py(SEEDS % "[]")
r5 = py(SEEDS % '["--agents", "risk25", "conservative"]', 5)
s3 = json.loads(r3.stdout.strip().splitlines()[-1]) if r3.returncode == 0 else []
s5 = json.loads(r5.stdout.strip().splitlines()[-1]) if r5.returncode == 0 else []
check("3 agents keep their old seeds (seed + 0, 1, 2)",
      s3 == [["aggressive", 100], ["balanced", 101], ["conservative", 102]])
check("an agent's seed does not depend on the ladder or on --agents",
      s5 == [["risk25", 100 + config.agent_seed_offset("risk25")], ["conservative", 102]])

# ── partial reuse between ladders ───────────────────────────────────────────
print("Partial reuse")


def fake_cell(root, year, seed, agents, folds=2, finished=True):
    d = os.path.join(root, f"fold{year}", f"seed{seed}")
    n = len(agents)

    def agent(base, name, s):
        a = os.path.join(base, "models", f"{name}_agent")
        os.makedirs(a, exist_ok=True)
        open(os.path.join(a, "best_model.zip"), "w").write(name)
        json.dump({"algo": "sac", "reward_type": "utility", "net_arch": [32, 32],
                   "weight_decay": 0.01, "cost_pct": 2e-5,
                   "seed": s + config.agent_seed_offset(name), "passes": 15.0,
                   "preset": config.risk_ladder(n)[name]},
                  open(os.path.join(a, "config.json"), "w"))

    def phase1(base):
        p1 = os.path.join(base, "models", "phase1")
        os.makedirs(p1, exist_ok=True)
        open(os.path.join(p1, "hmm_model.pkl"), "w").write("x")
        json.dump({"train_start": "1993-02-01", "train_end": f"{year - 1}-12-31",
                   "agent_order": agents}, open(os.path.join(p1, "config.json"), "w"))

    for name in agents:
        agent(d, name, seed)
    phase1(d)
    cf = os.path.join(d, "crossfit")
    os.makedirs(cf, exist_ok=True)
    pd.DataFrame({"date": ["2019-01-02"], "fold": [1],
                  **{f"a_{a}": [0.1] for a in agents}, "hmm_0": [1.0]}) \
        .to_csv(os.path.join(cf, "proposals.csv"), index=False)
    json.dump({"folds": folds, "agent_order": agents}, open(os.path.join(cf, "config.json"), "w"))
    for k in range(1, folds + 1):
        f = os.path.join(cf, f"fold{k}")
        for name in agents:
            agent(f, name, seed + 1000 * k)
        phase1(f)
        pd.DataFrame({"date": ["2019-01-02"], **{f"a_{a}": [0.1] for a in agents},
                      "hmm_0": [1.0]}).to_csv(os.path.join(f, "proposals.csv"), index=False)
    if finished:
        os.makedirs(os.path.join(d, "models", "phase2"), exist_ok=True)
        json.dump({"algo": "sac", "meta_reward": "dsr", "agent_order": agents},
                  open(os.path.join(d, "models", "phase2", "config.json"), "w"))
        open(os.path.join(d, "phase2_returns.csv"), "w").write("date,meta_rl\n")
    return d


three = list(config.risk_ladder(3))
owner = os.path.join(tmp, "owner")
src = fake_cell(owner, 2015, 0, three)
want = {"algo": "sac", "reward_type": "utility", "net_arch": [32, 32], "weight_decay": 0.01,
        "cost_pct": 2e-5, "seed": 0, "passes": 15.0, "train_start": "1993-02-01",
        "train_end": "2014-12-31", "crossfit": True, "cf_folds": 2}
five = list(config.risk_ladder(5))
check("a 3-agent cell can stand in for the anchors of a 5-agent ladder",
      agents_mismatch(src, dict(want, presets=config.risk_ladder(5)), five) == [])
bad = {**config.risk_ladder(3), "balanced": dict(OLD["balanced"], lam_var=11.0)}
check("an agent trained with another preset is refused",
      any(k == "balanced: preset" for k, _, _ in agents_mismatch(src, dict(want, presets=bad))))
dst5 = os.path.join(tmp, "n5")
os.makedirs(os.path.join(dst5, "models"), exist_ok=True)
copied = copy_agents(src, dst5, dict(want, presets=config.risk_ladder(5)), five)
src_info = json.load(open(os.path.join(dst5, "models", "agents_source.json")))
check("5 agents from a 3-agent cell: the three anchors are copied, two are left to train",
      copied == three and src_info["trained_here"] == ["risk75", "risk25"])
check("the copies include every cross-fit fold's agents, HMM and proposals",
      all(os.path.isfile(os.path.join(dst5, "crossfit", f"fold{k}", "models", f"{a}_agent",
                                      "best_model.zip")) for k in (1, 2) for a in three)
      and all(os.path.isfile(os.path.join(dst5, "crossfit", f"fold{k}", p))
              for k in (1, 2) for p in ("proposals.csv", "models/phase1/hmm_model.pkl")))
check("the copied HMM config records the new ladder",
      json.load(open(os.path.join(dst5, "models", "phase1", "config.json")))["agent_order"]
      == five)
dst1 = os.path.join(tmp, "n1")
os.makedirs(os.path.join(dst1, "models"), exist_ok=True)
copied = copy_agents(src, dst1, dict(want, presets=config.risk_ladder(1)), ["aggressive"])
check("1 agent from a 3-agent cell: only the aggressive agent is copied",
      copied == ["aggressive"] and not os.path.isdir(
          os.path.join(dst1, "models", "balanced_agent")))
lone = fake_cell(os.path.join(tmp, "lone"), 2015, 0, three)
os.remove(os.path.join(lone, "crossfit", "fold2", "models", "balanced_agent",
                       "best_model.zip"))
os.makedirs(os.path.join(tmp, "n3b", "models"), exist_ok=True)
check("an agent missing from one cross-fit fold is trained, not copied",
      "balanced" not in copy_agents(lone, os.path.join(tmp, "n3b"),
                                    dict(want, presets=config.risk_ladder(3)), three))


# ── launchers ───────────────────────────────────────────────────────────────
print("Launchers")


def first_commands(script, argv, n=1):
    code = f"""
import sys, subprocess, json, os
sys.argv = {[script] + argv!r}
seen = []
def stop(cmd, *a, **k):
    seen.append(cmd + ["HRL_N_AGENTS=" + os.environ.get("HRL_N_AGENTS", "")])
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


def value(cmd, flag, k=1):
    i = cmd.index(flag) if flag in cmd else None
    return None if i is None else cmd[i + 1: i + 1 + k]


cmds = first_commands("walk_forward.py", ["--outroot", os.path.join(tmp, "wf5"), "--years",
                                          "2015", "--seeds", "0", "--crossfit",
                                          "--cf_folds", "2", "--n_agents", "5",
                                          "--agents_from", owner], n=3)
check("walk_forward.py --n_agents 5 --agents_from a 3-agent run: trains only "
      "risk75 and risk25, then their fold agents, then the meta-agent",
      [os.path.basename(c[1]) for c in cmds] == ["train_agents.py", "train_crossfit.py",
                                                 "train_phase2.py"]
      and value(cmds[0], "--agents", 2) == ["risk75", "risk25"])
check("child processes see HRL_N_AGENTS=5", all(c[-1] == "HRL_N_AGENTS=5" for c in cmds))
cmds = first_commands("walk_forward.py", ["--outroot", os.path.join(tmp, "wf1"), "--years",
                                          "2015", "--seeds", "0", "--crossfit",
                                          "--cf_folds", "2", "--n_agents", "1",
                                          "--agents_from", owner], n=1)
check("walk_forward.py --n_agents 1 --agents_from: nothing to train, straight to the "
      "meta-agent", cmds[0] and os.path.basename(cmds[0][1]) == "train_phase2.py")
cmds = first_commands("run_all.py", ["--outdir", os.path.join(tmp, "ra7"), "--crossfit",
                                     "--n_agents", "7"], n=3)
check("run_all.py --n_agents 7 trains the 7-agent ladder in HRL_N_AGENTS=7 processes",
      os.path.basename(cmds[0][1]) == "train_agents.py" and cmds[0][-1] == "HRL_N_AGENTS=7")
r = subprocess.run([sys.executable, "walk_forward.py", "--outroot", owner, "--years", "2015",
                    "--seeds", "0", "--n_agents", "5"], cwd=ROOT, capture_output=True,
                   text=True, env=env_vars)
check("walk_forward.py will not count a finished 3-agent cell as a 5-agent one",
      r.returncode != 0 and "Use another --outroot" in (r.stdout + r.stderr))
r = subprocess.run([sys.executable, "walk_forward.py", "--outroot", os.path.join(tmp, "w12"),
                    "--n_agents", "12"], cwd=ROOT, capture_output=True, text=True, env=env_vars)
check("--n_agents 12 is refused", r.returncode != 0)

# ── the n_agents experiment ─────────────────────────────────────────────────
print("Experiment")


def experiment(*argv):
    return subprocess.run([sys.executable, "experiment.py", *argv], cwd=ROOT,
                          capture_output=True, text=True, env=env_vars)


common = ["--vary", "n_agents", "1", "3", "5", "7", "--labels", "n1", "n3", "n5", "n7",
          "--years", "2015", "--seeds", "0", "--crossfit", "--dry_run"]
r = experiment("--outroot", os.path.join(tmp, "exp_a"), *common, "--reuse", f"n3={owner}",
               "--baseline", "n3")
check("with the 3-agent run reused, every other ladder copies from it",
      r.stdout.count(f"--agents_from {owner}") == 3 and "1 already finished" in r.stdout
      and "--n_agents 7" in r.stdout and "--n_agents 1" in r.stdout)
r = experiment("--outroot", os.path.join(tmp, "exp_b"), *common)
lines = [l for l in r.stdout.splitlines() if l.strip().startswith("$")]
n7_root = os.path.join(tmp, "exp_b", "n7")
check("without a reused run, the biggest ladder trains first and the others copy from it",
      lines and "--n_agents 7" in lines[0] and "--agents_from" not in lines[0]
      and sum(f"--agents_from {n7_root}" in l for l in lines) == 3)
r = experiment("--outroot", os.path.join(tmp, "exp_c"), *common, "--no_share")
check("--no_share trains every ladder from scratch", "--agents_from" not in r.stdout)

# ── dashboards ──────────────────────────────────────────────────────────────
print("Dashboards")
import dashboard as D
D.register_agents(list(config.risk_ladder(7)))
seven = list(config.risk_ladder(7))
light = [D.COLOR[a] for a in seven]


def lightness(h):
    r_, g_, b_ = (int(h[i:i + 2], 16) / 255 for i in (1, 3, 5))
    return 0.2126 * r_ + 0.7152 * g_ + 0.0722 * b_


check("agents take one ordinal ramp: darker for riskier on the light page",
      len(set(light)) == 7 and all(np.diff([lightness(h) for h in light]) > 0))
check("each agent has its own dark-mode step, lighter for riskier",
      all(c in D.DARK_MAP for c in light)
      and all(np.diff([lightness(D.DARK_MAP[c]) for c in light]) < 0))
check("intermediate agents are labelled by risk level",
      D.label("risk25") == "Risk 0.25" and D.label("balanced") == "Balanced")
w = pd.DataFrame({"w_aggressive": [1.0, 0.0, 0.5], "w_balanced": [0.0, 0.5, 0.0],
                  "w_conservative": [0.0, 0.0, 0.5], "w_cash": [0.0, 0.5, 0.0]})
check("allocation risk level: 1 all aggressive, 0.5 balanced (cash left out), 0.5 split",
      np.allclose(D.allocation_risk(w, three).values, [1.0, 0.5, 0.5])
      and D.allocation_risk(w, ["balanced"]) is None)

print(f"\n{PASS} passed, {FAIL} failed")
sys.exit(1 if FAIL else 0)

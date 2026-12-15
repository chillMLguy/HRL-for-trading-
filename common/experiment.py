"""
Shared bookkeeping for experiment.py (runs a comparison) and compare_dashboard.py
(shows it).

An experiment varies ONE walk-forward setting (the factor, e.g. algo) over a few
values (the variants, e.g. sac td3 ppo) and keeps everything else fixed:

    <outroot>/experiment.json      what was compared, and how to rerun it
    <outroot>/<label>/fold<Y>/seed<S>/   one walk_forward.py run per variant
    <outroot>/experiment_log.csv   wall-clock time of every finished cell

A variant may point to an existing walk-forward folder instead (--reuse), e.g. the
SAC run you already have.
"""
import json
import os
import re
import shutil

import config
from common.agents import recorded_agents
from common.algos import algo_of, reward_of
from env.rewards import meta_reward_kind

EXPERIMENT_FILE = "experiment.json"
LOG_FILE = "experiment_log.csv"
ON, OFF = ("on", "true", "yes"), ("off", "false", "no")


def variant_label(factor, value):
    """Folder and legend name of one variant: the value itself when it reads well."""
    v = str(value)
    if v.lower() in ON + OFF or not re.fullmatch(r"[A-Za-z][\w.\-]*", v):
        return f"{factor}_{v}".replace("/", "_")
    return v


def variant_flags(factor, value, store_true):
    """Command-line arguments that set the factor to `value` in walk_forward.py."""
    flag = f"--{factor}"
    if store_true:
        v = str(value).lower()
        if v in ON:
            return [flag]
        if v in OFF:
            return []
        raise SystemExit(f"--{factor} is an on/off switch: use the values on and off")
    return [flag, str(value)]


def cell_done(root, year, seed):
    return os.path.isfile(os.path.join(root, f"fold{year}", f"seed{seed}",
                                       "phase2_returns.csv"))


def finished_cells(root):
    """{(year, seed): cell folder} of the finished cells under a walk-forward root."""
    out = {}
    if not os.path.isdir(root):
        return out
    for fold in sorted(os.listdir(root)):
        m = re.fullmatch(r"fold(\d+)", fold)
        if not m:
            continue
        for seed in sorted(os.listdir(os.path.join(root, fold))):
            s = re.fullmatch(r"seed(\d+)", seed)
            d = os.path.join(root, fold, seed)
            if s and os.path.isfile(os.path.join(d, "phase2_returns.csv")):
                out[(int(m.group(1)), int(s.group(1)))] = d
    return out


def _json(*parts):
    path = os.path.join(*parts)
    if not os.path.isfile(path):
        return {}
    with open(path) as f:
        return json.load(f)


def cell_agents(cell_dir):
    """The agents of a cell, riskiest first (cells before A4 have the three anchors)."""
    return recorded_agents(cell_dir) or ["aggressive", "balanced", "conservative"]


def cell_settings(cell_dir):
    """The settings that must match for two cells to be comparable."""
    meta = _json(cell_dir, "models", "phase2", "config.json")
    agents = cell_agents(cell_dir)
    first = os.path.join(cell_dir, "models", f"{agents[0]}_agent")
    agent = _json(first, "config.json")
    return {
        "agents": agents,
        "agent_algo": algo_of(first),
        "meta_algo": algo_of(os.path.join(cell_dir, "models", "phase2")),
        "agent_reward": reward_of(first),
        "cost_pct": meta.get("cost_pct"),
        "training_mode": meta.get("training_mode", "in_sample"),
        "net_arch": agent.get("net_arch"),
        "meta_net_arch": meta.get("net_arch"),
        "weight_decay": meta.get("weight_decay", 0.0),
        "agent_passes": agent.get("passes"),
        "meta_passes": meta.get("passes"),
        "vol_target": meta.get("vol_target"),
        "meta_reward": meta_reward_kind(meta.get("meta_reward", "dsr")),
        "use_cash": meta.get("use_cash"),
        "use_hmm": meta.get("use_hmm"),
        "use_vix": meta.get("use_vix", False),
        "vix_lag_days": meta.get("vix_lag_days"),
    }


def intended_settings(wf_args):
    """What walk_forward.py with these parsed arguments would record in a cell."""
    agent_algo = wf_args.agent_algo or wf_args.algo or config.AGENT_ALGO
    meta_algo = wf_args.meta_algo or wf_args.algo or config.META_ALGO
    passes = lambda p, steps: (None if steps else
                               float(config.QUICK_PASSES if wf_args.quick else p))
    return {
        "agents": list(config.risk_ladder(getattr(wf_args, "n_agents", None)
                                          or config.N_AGENTS)),
        "agent_algo": agent_algo, "meta_algo": meta_algo,
        "agent_reward": wf_args.agent_reward,
        "cost_pct": wf_args.cost_pct,
        "training_mode": "crossfit" if wf_args.crossfit else "in_sample",
        "net_arch": list(wf_args.net_arch), "meta_net_arch": list(wf_args.meta_net_arch),
        "weight_decay": wf_args.weight_decay,
        "agent_passes": passes(wf_args.passes0, wf_args.steps0),
        "meta_passes": passes(wf_args.passes2, wf_args.steps2),
        "vol_target": wf_args.vol_target,
        "meta_reward": meta_reward_kind(wf_args.meta_reward),
        "use_cash": not wf_args.no_cash, "use_hmm": not wf_args.no_hmm,
        "use_vix": not wf_args.no_vix and config.USE_VIX,
        "vix_lag_days": (wf_args.vix_lag if wf_args.vix_lag is not None
                         else config.VIX_LAG_DAYS),
    }


def settings_mismatch(have, want):
    """[(setting, have, want)] where a finished cell differs from the plan."""
    out = []
    for key, w in want.items():
        h = have.get(key)
        if w is None or h is None:
            continue
        if key in ("agent_passes", "meta_passes"):
            same = abs(float(h) - float(w)) <= max(0.5, 0.1 * float(w))   # step floor
        elif isinstance(w, float):
            same = abs(float(h) - w) <= 1e-12
        else:
            same = h == w
        if not same:
            out.append((key, h, w))
    return out


def load_experiment(outroot):
    path = os.path.join(outroot, EXPERIMENT_FILE)
    if not os.path.isfile(path):
        raise SystemExit(f"No {EXPERIMENT_FILE} in {outroot}. Start the experiment "
                         "with experiment.py, or pass run folders with --runs.")
    with open(path) as f:
        return json.load(f)


# ═══════════════════════════════════════════════════════════════════════════
#  Sharing trained agents between variants that differ only at the meta level
# ═══════════════════════════════════════════════════════════════════════════

# walk_forward.py flags that change only the meta-agent: variants that differ in
# nothing else can share one set of agents, HMM and cross-fit data per cell.
META_ONLY_FLAGS = {"meta_reward", "meta_algo", "meta_net_arch", "passes2", "steps2",
                   "vol_target", "no_cash", "no_hmm", "no_compare_leaked"}
# Flags that change which agents a cell has: variants that differ in these share
# the agents their ladders have in common and train only the others.
AGENT_SET_FLAGS = {"n_agents"}


def _close(a, b):
    return abs(float(a) - float(b)) <= 1e-9 * max(1.0, abs(float(b)))


def _agent_problems(cfg, name, want):
    """[(what, found, wanted)] between one saved agent's config.json and `want`."""
    out = []
    seed = cfg.get("seed")
    have = {"algo": cfg.get("algo", "sac"), "reward_type": cfg.get("reward_type", "utility"),
            "net_arch": cfg.get("net_arch"), "weight_decay": cfg.get("weight_decay", 0.0),
            "cost_pct": cfg.get("cost_pct"),
            "seed": None if seed is None else seed - config.agent_seed_offset(name)}
    for key, h in have.items():
        w = want.get(key)
        if w is None or h is None:
            continue
        same = _close(h, w) if isinstance(w, float) else h == w
        if not same:
            out.append((f"{name}: {key}", h, w))
    if want.get("timesteps"):
        if cfg.get("timesteps") != want["timesteps"]:
            out.append((f"{name}: agent steps", cfg.get("timesteps"), want["timesteps"]))
    elif want.get("passes") is not None and cfg.get("passes") is not None:
        if abs(float(cfg["passes"]) - float(want["passes"])) > max(0.5, 0.1 * want["passes"]):
            out.append((f"{name}: agent passes", cfg["passes"], want["passes"]))
    preset, wanted = cfg.get("preset"), (want.get("presets") or {}).get(name)
    if preset and wanted and (set(preset) != set(wanted)
                              or not all(_close(preset[k], wanted[k]) for k in wanted)):
        out.append((f"{name}: preset", preset, wanted))
    return out


def _fold_dirs(src):
    root = os.path.join(src, "crossfit")
    if not os.path.isdir(root):
        return []
    return sorted(os.path.join(root, d) for d in os.listdir(root)
                  if re.fullmatch(r"fold\d+", d))


def reusable_agents(src, agents, crossfit):
    """The agents of `agents` that cell `src` holds, in every cross-fit fold too."""
    have = []
    for name in agents:
        dirs = [src] + (_fold_dirs(src) if crossfit else [])
        if all(os.path.isfile(os.path.join(d, "models", f"{name}_agent", "best_model.zip"))
               for d in dirs):
            have.append(name)
    return have


def agents_mismatch(src, want, agents=None):
    """
    [(what, found, wanted)] between the agents saved in cell `src` that this run
    would reuse and what it would train.  `want` keys: algo, reward_type, net_arch,
    weight_decay, cost_pct, seed, passes (or timesteps), presets, train_start,
    train_end, crossfit, cf_folds.  Empty when they can stand in for new ones.
    """
    agents = list(agents or config.AGENT_PRESETS)
    out = []
    for name in reusable_agents(src, agents, want.get("crossfit")):
        out += _agent_problems(_json(src, "models", f"{name}_agent", "config.json"),
                               name, want)
    p1 = _json(src, "models", "phase1", "config.json")
    if not p1 or not os.path.isfile(os.path.join(src, "models", "phase1", "hmm_model.pkl")):
        out.append(("phase 1 (HMM)", "missing", "models/phase1"))
    else:
        for key in ("train_start", "train_end"):
            if want.get(key) and p1.get(key) != want[key]:
                out.append((key, p1.get(key), want[key]))
    if want.get("crossfit"):
        cf = _json(src, "crossfit", "config.json")
        if not cf or not os.path.isfile(os.path.join(src, "crossfit", "proposals.csv")):
            out.append(("cross-fit data", "missing", "crossfit/proposals.csv"))
        elif want.get("cf_folds") and cf.get("folds") != want["cf_folds"]:
            out.append(("cross-fit folds", cf.get("folds"), want["cf_folds"]))
    return out


def _set_agent_order(path, agents):
    """Record this run's agents in a copied config.json."""
    if os.path.isfile(path):
        with open(path) as f:
            cfg = json.load(f)
        cfg["agent_order"] = list(agents)
        if "agent_presets" in cfg:
            cfg["agent_presets"] = {a: config.risk_ladder(len(agents))[a] for a in agents}
        with open(path, "w") as f:
            json.dump(cfg, f, indent=2)


def copy_agents(src, dst, want, agents=None):
    """
    Copy from cell `src` into `dst`, after checking them, the HMM, the cross-fit
    data and every agent of `agents` (this run's ladder) that `src` holds.
    Returns the agents copied; the caller trains the others.
    """
    agents = list(agents or config.AGENT_PRESETS)
    problems = agents_mismatch(src, want, agents)
    if problems:
        lines = "\n".join(f"  {k}: found {h!r}, this run needs {w!r}" for k, h, w in problems)
        raise SystemExit(f"Cannot reuse the agents in {src}:\n{lines}")
    crossfit = bool(want.get("crossfit"))
    have = reusable_agents(src, agents, crossfit)
    for name in [f"{n}_agent" for n in have] + ["phase1"]:
        shutil.copytree(os.path.join(src, "models", name), os.path.join(dst, "models", name),
                        dirs_exist_ok=True)
    _set_agent_order(os.path.join(dst, "models", "phase1", "config.json"), agents)
    if crossfit:
        os.makedirs(os.path.join(dst, "crossfit"), exist_ok=True)
        for f in ("config.json", "proposals.csv"):
            shutil.copy2(os.path.join(src, "crossfit", f), os.path.join(dst, "crossfit", f))
        _set_agent_order(os.path.join(dst, "crossfit", "config.json"), agents)
        for fold in _fold_dirs(src):
            out = os.path.join(dst, "crossfit", os.path.basename(fold))
            for name in [f"{n}_agent" for n in have] + ["phase1"]:
                shutil.copytree(os.path.join(fold, "models", name),
                                os.path.join(out, "models", name), dirs_exist_ok=True)
            part = os.path.join(fold, "proposals.csv")
            if os.path.isfile(part):
                shutil.copy2(part, os.path.join(out, "proposals.csv"))
    rest = [a for a in agents if a not in have]
    with open(os.path.join(dst, "models", "agents_source.json"), "w") as f:
        json.dump({"agents_from": os.path.normpath(src), "copied": have,
                   "trained_here": rest}, f, indent=2)
    print(f"  Agents {', '.join(have) or '(none)'}, HMM"
          f"{' and cross-fit data' if crossfit else ''} copied from {src}"
          + (f"; training {', '.join(rest)} here" if rest else ""))
    return have

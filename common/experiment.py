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

import config
from common.algos import algo_of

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


def cell_settings(cell_dir):
    """The settings that must match for two cells to be comparable."""
    meta = _json(cell_dir, "models", "phase2", "config.json")
    agent = _json(cell_dir, "models", "aggressive_agent", "config.json")
    return {
        "agent_algo": algo_of(os.path.join(cell_dir, "models", "aggressive_agent")),
        "meta_algo": algo_of(os.path.join(cell_dir, "models", "phase2")),
        "cost_pct": meta.get("cost_pct"),
        "training_mode": meta.get("training_mode", "in_sample"),
        "net_arch": agent.get("net_arch"),
        "meta_net_arch": meta.get("net_arch"),
        "weight_decay": meta.get("weight_decay", 0.0),
        "agent_passes": agent.get("passes"),
        "meta_passes": meta.get("passes"),
        "vol_target": meta.get("vol_target"),
        "meta_reward": meta.get("meta_reward"),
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
        "agent_algo": agent_algo, "meta_algo": meta_algo,
        "cost_pct": wf_args.cost_pct,
        "training_mode": "crossfit" if wf_args.crossfit else "in_sample",
        "net_arch": list(wf_args.net_arch), "meta_net_arch": list(wf_args.meta_net_arch),
        "weight_decay": wf_args.weight_decay,
        "agent_passes": passes(wf_args.passes0, wf_args.steps0),
        "meta_passes": passes(wf_args.passes2, wf_args.steps2),
        "vol_target": wf_args.vol_target, "meta_reward": wf_args.meta_reward,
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

"""
F9 — one command regenerates a full single-split run (phase 0 → 1 → 2 → eval)
from one set of arguments, so every CSV/model in an outdir comes from the SAME
configuration.

    python run_all.py --outdir runs/split2024 --crossfit \
        --train_start 1993-02-01 --train_end 2023-12-31 \
        --test_start 2024-01-01 --test_end 2024-12-31

Risk ladder (config.py): --n_agents N, 1 to 11 agents (default 3).

RL algorithm (common/algos.py), SAC by default:
    --algo td3                        agents and meta-agent
    --agent_algo ppo --meta_algo sac  each level separately

Network size, weight decay and training length (R19), defaults in config.py:
    --net_arch 32,32  --meta_net_arch 32,32  --weight_decay 0.01
    --passes0 15  --passes2 15        steps = passes × training bars
    --steps0 N / --steps2 N           fixed steps instead of passes
    --quick                           3 passes: checks that the pipeline runs

With --crossfit the meta-agent trains only on out-of-sample agent behaviour, and a
second meta-agent trained on the same dates with in-sample behaviour is evaluated
next to it as meta_rl_leaked.  This adds one Phase 0 per fold.
"""
import argparse
import os
import subprocess
import sys

import config
from env.rewards import AGENT_REWARDS, META_REWARDS
from common.algos import NAMES as ALGO_NAMES
from common.agents import add_n_agents_arg, use_n_agents
from common.experiment import copy_agents
from walk_forward import agent_want
from common.training import forward_args, parse_net_arch


def sh(cmd):
    print("$", " ".join(cmd), flush=True)
    r = subprocess.run(cmd)
    if r.returncode != 0:
        raise SystemExit(f"command failed: {' '.join(cmd)}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--outdir",      default="runs/latest")
    p.add_argument("--ticker",      default=config.TICKER)
    p.add_argument("--train_start", default=config.TRAIN_START)
    p.add_argument("--train_end",   default=config.TRAIN_END)
    p.add_argument("--test_start",  default=config.TEST_START)
    p.add_argument("--test_end",    default=config.TEST_END)
    p.add_argument("--seed",        type=int, default=config.SEED)
    p.add_argument("--cost_pct",    type=float, default=config.COST_PCT)
    p.add_argument("--net_arch", type=parse_net_arch, default=config.AGENT_NET_ARCH,
                   help="Agents' hidden layers, e.g. 32,32, or 'linear'")
    p.add_argument("--meta_net_arch", type=parse_net_arch,
                   default=config.META_NET_ARCH, help="Meta-agent's hidden layers")
    p.add_argument("--weight_decay", type=float, default=config.WEIGHT_DECAY)
    p.add_argument("--passes0", type=float, default=config.AGENT_PASSES,
                   help="Agent steps = passes × agent training bars")
    p.add_argument("--passes2", type=float, default=config.META_PASSES,
                   help="Meta steps = passes × meta training bars")
    p.add_argument("--steps0", type=int, default=0, help="Fixed agent steps")
    p.add_argument("--steps2", type=int, default=0, help="Fixed meta steps")
    p.add_argument("--quick", action="store_true",
                   help=f"{config.QUICK_PASSES} passes: a pipeline check, not a result")
    p.add_argument("--no_cash", action="store_true")
    p.add_argument("--no_hmm",  action="store_true")
    p.add_argument("--vol_target", type=float, default=config.VOL_TARGET)
    p.add_argument("--meta_reward", default=config.META_REWARD, choices=META_REWARDS,
                   help="Meta-agent reward: dsr, utility (= composite) or dir")
    p.add_argument("--agent_reward", default=config.AGENT_REWARD, choices=AGENT_REWARDS,
                   help="Agents' reward: utility, downside or dsr")
    add_n_agents_arg(p)
    p.add_argument("--agents_from", default=None,
                   help="Copy the trained agents, HMM and cross-fit data from this "
                        "finished run folder instead of training them; their settings "
                        "must match.  Agents of this ladder it lacks are trained here")
    p.add_argument("--data_csv", default=config.DATA_CSV)
    p.add_argument("--crossfit", action="store_true",
                   help="Train the meta-agent on out-of-sample agent behaviour")
    p.add_argument("--cf_folds", type=int, default=config.CF_FOLDS)
    p.add_argument("--no_compare_leaked", action="store_true",
                   help="With --crossfit, skip the in-sample comparison meta-agent")
    p.add_argument("--no_vix", action="store_true",
                   help="Ablation: VIX inputs set to zero (same observation size)")
    p.add_argument("--algo", default=None, choices=ALGO_NAMES,
                   help="RL algorithm for the agents AND the meta-agent "
                        f"(default {config.AGENT_ALGO}); common/algos.py")
    p.add_argument("--agent_algo", default=None, choices=ALGO_NAMES,
                   help="Algorithm for the agents only (overrides --algo)")
    p.add_argument("--meta_algo", default=None, choices=ALGO_NAMES,
                   help="Algorithm for the meta-agent only (overrides --algo)")
    p.add_argument("--vix_lag", type=int, default=None,
                   help=f"Days VIX lags the asset (default {config.VIX_LAG_DAYS})")
    args = p.parse_args()
    # Every script started below reads these in config.py, so the whole run uses
    # one VIX setting; each model's config.json records it and evaluation checks it.
    if args.no_vix:
        os.environ["HRL_USE_VIX"] = "0"
    if args.vix_lag is not None:
        os.environ["HRL_VIX_LAG"] = str(args.vix_lag)
    agents = use_n_agents(args.n_agents)
    args.n_agents = len(agents)

    py = sys.executable
    os.makedirs(args.outdir, exist_ok=True)
    base = ["--data_csv", args.data_csv, "--ticker", args.ticker]
    agent_algo = args.agent_algo or args.algo or config.AGENT_ALGO
    meta_algo = args.meta_algo or args.algo or config.META_ALGO
    size0 = forward_args(argparse.Namespace(
        net_arch=args.net_arch, weight_decay=args.weight_decay, passes=args.passes0,
        steps=args.steps0, quick=args.quick)) + ["--algo", agent_algo,
                                              "--agent_reward", args.agent_reward]
    size2 = forward_args(argparse.Namespace(
        net_arch=args.meta_net_arch, weight_decay=args.weight_decay,
        passes=args.passes2, steps=args.steps2, quick=args.quick)) \
        + ["--algo", meta_algo]

    p0 = [py, "train_agents.py", "--start", args.train_start,
          "--end", args.train_end, "--outdir", args.outdir,
          "--seed", str(args.seed), "--cost_pct", str(args.cost_pct)] \
          + size0 + base
    cf = [py, "train_crossfit.py", "--train_start", args.train_start,
          "--train_end", args.train_end, "--outdir", args.outdir,
          "--seed", str(args.seed), "--cost_pct", str(args.cost_pct),
          "--folds", str(args.cf_folds)] + size0 + base
    if args.agents_from:
        os.makedirs(args.outdir, exist_ok=True)
        copied = copy_agents(args.agents_from, args.outdir,
                             agent_want(args, agent_algo, args.seed, args.train_start,
                                        args.train_end), agents)
        missing = [a for a in agents if a not in copied]
        if missing:
            sh(p0 + ["--agents", *missing])
            if args.crossfit:
                sh(cf)
    else:
        sh(p0)

        sh([py, "train_phase1.py", "--train_start", args.train_start,
            "--train_end", args.train_end, "--outdir", args.outdir,
            "--seed", str(args.seed)] + base)

        if args.crossfit:
            sh(cf)

    p2 = [py, "train_phase2.py", "--train_start", args.train_start,
          "--train_end", args.train_end, "--modeldir", args.outdir,
          "--outdir", args.outdir, "--seed", str(args.seed),
          "--cost_pct", str(args.cost_pct),
          "--vol_target", str(args.vol_target),
          "--meta_reward", args.meta_reward] + size2 + base
    if args.no_cash:
        p2.append("--no_cash")
    if args.no_hmm:
        p2.append("--no_hmm")
    if args.crossfit:
        sh(p2 + ["--crossfit"])
        if not args.no_compare_leaked:
            sh(p2 + ["--stream_dates", "--meta_dir", "phase2_leaked"])
    else:
        sh(p2)

    sh([py, "evaluate_phase2.py", "--test_start", args.test_start,
        "--test_end", args.test_end, "--modeldir", args.outdir,
        "--outdir", args.outdir] + base)

    sh([py, "overfit_check.py", "--rundir", args.outdir,
        "--data_csv", args.data_csv])

    print(f"\n✓ Full pipeline complete → {args.outdir}")
    print("  See the results with:  python dashboard.py")


if __name__ == "__main__":
    main()

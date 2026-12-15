"""
Which ladder agents a run has, and a check that a process uses the same ones.

The agents of a process come from config.py (HRL_N_AGENTS, set by run_all.py and
walk_forward.py --n_agents).  Every run records its agents (agent_order in the
config.json of phase 1, the cross-fit stream and phase 2), so a script started on
a run with another ladder stops with a hint instead of failing on array shapes.
"""
import json
import os

import config


def recorded_agents(rundir):
    """Agent names a run was built with, riskiest first; None if it records none."""
    for parts in (("models", "phase2", "config.json"), ("models", "phase1", "config.json"),
                  ("crossfit", "config.json")):
        path = os.path.join(rundir, *parts)
        if os.path.isfile(path):
            with open(path) as f:
                order = json.load(f).get("agent_order")
            if order:
                return list(order)
    return None


def check_agents(order, where):
    """Stop if `order` (a run's agents) is not this process's ladder."""
    if order is None:
        return
    now = list(config.AGENT_PRESETS)
    if list(order) != now:
        raise SystemExit(
            f"{where} has {len(order)} agents ({', '.join(order)}), but this process "
            f"uses {len(now)} ({', '.join(now)}). Start it with HRL_N_AGENTS={len(order)}, "
            f"e.g.  HRL_N_AGENTS={len(order)} python ...  (run_all.py and "
            "walk_forward.py set it from --n_agents).")


def check_run(rundir):
    check_agents(recorded_agents(rundir), rundir)


def add_n_agents_arg(parser):
    parser.add_argument(
        "--n_agents", type=int, default=None,
        choices=range(1, config.MAX_AGENTS + 1), metavar="N",
        help=f"Agents on the risk ladder, 1 to {config.MAX_AGENTS} (default "
             f"{config.N_AGENTS}: aggressive, balanced, conservative); config.py")


def use_n_agents(n):
    """Resolve --n_agents, export it to child processes, return the agent names."""
    n = int(n or config.N_AGENTS)
    os.environ["HRL_N_AGENTS"] = str(n)
    return list(config.risk_ladder(n))

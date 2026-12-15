"""
Run a controlled comparison: one or more walk-forward settings varied, the rest fixed.

    python experiment.py --outroot runs/exp_algos --vary algo sac td3 ddpg ppo a2c \\
        --years 2020 2021 2022 2023 2024 2025 --seeds 0 1 2 3 4 --crossfit

    python experiment.py --outroot runs/exp_rewards \\
        --vary agent_reward utility downside dsr --vary meta_reward dsr utility dir \\
        --years 2020 2021 2022 2023 2024 2025 --seeds 0 1 2 3 4 --crossfit

--vary NAME V1 V2 ...   a walk_forward.py flag to vary (without the dashes) and
                        its values.  On/off flags take the values on and off, e.g.
                        --vary no_hmm off on.  Give --vary twice for a full grid
                        (every combination); variant names join the values with _,
                        e.g. downside_dir.
Every other argument goes to walk_forward.py unchanged, for every variant.

Shared agents: variants that differ only in meta-agent settings (meta_reward,
meta_algo, vol_target, ...) train their agents, HMM and cross-fit data once per
cell; the others copy them (walk_forward.py --agents_from).  It is faster and the
comparison is paired: their meta-agents see identical agents.  --no_share turns
it off.

Each variant gets its own walk-forward folder <outroot>/<label>/fold<Y>/seed<S>/.
By default the cells are interleaved (fold 2020 seed 0 for every variant, then
seed 1, ...), so a stopped experiment still compares the variants on the same
cells.  Rerun the same command to resume: finished cells are skipped.  When all
cells are done the script pools each variant (aggregate_results.py) and writes the
comparison dashboard (compare_dashboard.py).

Options:
  --labels L1 L2 ...     names for the variants (one --vary only; default: values)
  --baseline LABEL       the variant the others are tested against (default: first)
  --reuse LABEL=PATH     take this variant's cells from an existing walk-forward
                         folder (e.g. sac=runs/wf_2020_2025); its finished cells must
                         have the settings this experiment asks for, or it stops
  --order cells|variants interleave cells (default) or finish one variant first
  --dry_run              print the commands and stop
  --report_only          skip training: aggregate and rebuild the dashboard
  --keep_going           note a failed cell and continue with the next one
  --force                run even if a reused folder's settings differ
  --no_share             train agents separately for every variant
"""
import argparse
import csv
import datetime as dt
import json
import os
import shlex
import subprocess
import sys
import time

import itertools

import walk_forward
from common.experiment import (AGENT_SET_FLAGS, EXPERIMENT_FILE, LOG_FILE,
                               META_ONLY_FLAGS, cell_done,
                               cell_settings, finished_cells, intended_settings,
                               settings_mismatch, variant_flags, variant_label)


def parse():
    p = argparse.ArgumentParser(
        description="Compare variants of one walk-forward setting",
        epilog="All other arguments are passed to walk_forward.py.")
    p.add_argument("--outroot", required=True)
    p.add_argument("--vary", nargs="+", required=True, action="append",
                   metavar=("NAME", "VALUE"),
                   help="walk_forward.py flag name and its values; twice for a grid")
    p.add_argument("--labels", nargs="+", default=None)
    p.add_argument("--baseline", default=None)
    p.add_argument("--reuse", action="append", default=[], metavar="LABEL=PATH")
    p.add_argument("--order", choices=["cells", "variants"], default="cells")
    p.add_argument("--dry_run", action="store_true")
    p.add_argument("--report_only", action="store_true")
    p.add_argument("--keep_going", action="store_true")
    p.add_argument("--force", action="store_true")
    p.add_argument("--no_share", action="store_true",
                   help="Do not share agents between variants that differ only "
                        "in meta-agent settings or in --n_agents")
    p.add_argument("--dashboard", default=None,
                   help="Comparison HTML (default <outroot>/comparison.html)")
    args, rest = p.parse_known_args()
    for v in args.vary:
        if len(v) < 2:
            p.error("--vary needs a flag name and at least one value")
    if len(args.vary) > 1 and args.labels:
        p.error("--labels works with one --vary only")
    return args, rest


def plan(args, rest):
    wf_parser = walk_forward.build_parser()
    actions = {a.dest: a for a in wf_parser._actions}
    if "--outroot" in rest:
        raise SystemExit("Use the experiment's --outroot only.")
    factors = []
    for vary in args.vary:
        name, values = vary[0].lstrip("-"), vary[1:]
        if name not in actions or name in ("outroot", "help", "agents_from"):
            raise SystemExit(f"walk_forward.py has no --{name} to vary.")
        if any(tok == f"--{name}" or tok.startswith(f"--{name}=") for tok in rest):
            raise SystemExit(f"--{name} is a varied setting: remove it from the "
                             "other arguments.")
        if name in [f["name"] for f in factors]:
            raise SystemExit(f"--vary {name} is given twice.")
        labels = (args.labels if args.labels and len(args.vary) == 1
                  else [variant_label(name, v) for v in values])
        if len(labels) != len(values) or len(set(labels)) != len(labels):
            raise SystemExit("--labels needs one distinct label per value.")
        factors.append({"name": name, "values": values, "labels": labels,
                        "store_true": actions[name].nargs == 0})

    # Years and seeds: the experiment loops over them itself
    cells = argparse.ArgumentParser(add_help=False)
    cells.add_argument("--years", type=int, nargs="+", default=None)
    cells.add_argument("--seeds", type=int, nargs="+", default=None)
    cell_args, shared = cells.parse_known_args(rest)
    defaults = wf_parser.parse_args(["--outroot", "x"] + shared)   # validates `shared`
    years = cell_args.years or defaults.years
    seeds = cell_args.seeds or defaults.seeds

    combos = []
    for picks in itertools.product(*[range(len(f["values"])) for f in factors]):
        label = "_".join(f["labels"][i] for f, i in zip(factors, picks))
        levels = {f["name"]: f["values"][i] for f, i in zip(factors, picks)}
        flags = sum((variant_flags(f["name"], f["values"][i], f["store_true"])
                     for f, i in zip(factors, picks)), [])
        combos.append((label, levels, flags))
    labels = [c[0] for c in combos]

    reuse = {}
    for item in args.reuse:
        if "=" not in item:
            raise SystemExit(f"--reuse takes LABEL=PATH, got {item!r}")
        lab, path = item.split("=", 1)
        if lab not in labels:
            raise SystemExit(f"--reuse {lab}: no variant has that label ({labels})")
        reuse[lab] = os.path.normpath(path)

    variants = []
    for label, levels, flags in combos:
        wf_args = wf_parser.parse_args(["--outroot", "x"] + shared + flags)
        variants.append({"label": label, "levels": levels,
                         "value": " ".join(str(v) for v in levels.values()),
                         "flags": flags,
                         "root": reuse.get(label, os.path.join(args.outroot, label)),
                         "reused": label in reuse, "agents_from": None,
                         "settings": intended_settings(wf_args)})

    # Variants that differ only in meta-agent settings share one set of agents.
    # Variants that differ in the ladder (--n_agents) share the agents their
    # ladders have in common: the owner's, which the others copy before training
    # the rest.  The owner is a reused folder if there is one, else the biggest
    # ladder.
    if not args.no_share:
        groups = {}
        for v in variants:
            key = tuple(sorted((k, str(x)) for k, x in v["levels"].items()
                               if k not in META_ONLY_FLAGS | AGENT_SET_FLAGS))
            groups.setdefault(key, []).append(v)
        size = lambda m: len(m["settings"]["agents"])
        for members in groups.values():
            if len(members) < 2:
                continue
            owner = next((m for m in members if m["reused"]),
                         max(members, key=size))
            for m in members:
                if m is not owner:
                    m["agents_from"] = owner["label"]
    baseline = args.baseline or labels[0]
    if baseline not in labels:
        raise SystemExit(f"--baseline {baseline}: not one of {labels}")
    return {"name": os.path.basename(os.path.normpath(args.outroot)),
            "factor": " x ".join(f["name"] for f in factors),
            "factors": [{k: f[k] for k in ("name", "values", "labels")} for f in factors],
            "baseline": baseline, "variants": variants,
            "shared_agents": any(v["agents_from"] for v in variants),
            "years": years, "seeds": seeds, "walk_forward_args": shared}


def check_reused(exp, force):
    """A reused folder only joins the comparison if its cells match the plan."""
    problems = []
    for v in exp["variants"]:
        if not v["reused"]:
            continue
        cells = finished_cells(v["root"])
        if not cells:
            continue
        for key, have, want in settings_mismatch(cell_settings(next(iter(cells.values()))),
                                                 v["settings"]):
            problems.append(f"  {v['label']} ({v['root']}): {key} is {have!r}, "
                            f"the experiment asks for {want!r}")
    if problems:
        msg = "Reused results do not match this experiment:\n" + "\n".join(problems)
        if not force:
            raise SystemExit(msg + "\nRun it as a new variant, or pass --force.")
        print("WARNING " + msg)


def result_args(argv):
    """walk_forward arguments that change results (--workers only changes speed)."""
    out, skip = [], False
    for tok in argv:
        if skip:
            skip = False
        elif tok == "--workers":
            skip = True
        elif not tok.startswith("--workers="):
            out.append(tok)
    return out


def save_experiment(outroot, exp, command):
    path = os.path.join(outroot, EXPERIMENT_FILE)
    now = dt.datetime.now().isoformat(timespec="seconds")
    if os.path.isfile(path):
        with open(path) as f:
            old = json.load(f)
        if (old["factor"] != exp["factor"]
                or result_args(old["walk_forward_args"])
                != result_args(exp["walk_forward_args"])):
            raise SystemExit(
                f"{path} is an experiment on --{old['factor']} with walk_forward "
                f"arguments {old['walk_forward_args']}. Use a new --outroot for a "
                "different comparison.")
        known = {v["label"] for v in exp["variants"]}
        exp["variants"] += [v for v in old["variants"] if v["label"] not in known]
        exp["years"] = sorted(set(old["years"]) | set(exp["years"]))
        exp["seeds"] = sorted(set(old["seeds"]) | set(exp["seeds"]))
        exp["created"] = old.get("created", now)
    else:
        exp["created"] = now
    exp["updated"] = now
    exp["command"] = command
    os.makedirs(outroot, exist_ok=True)
    with open(path, "w") as f:
        json.dump(exp, f, indent=2)


def log_cell(outroot, label, year, seed, seconds, status):
    path = os.path.join(outroot, LOG_FILE)
    new = not os.path.isfile(path)
    with open(path, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["variant", "fold", "seed", "minutes", "status", "finished"])
        w.writerow([label, year, seed, round(seconds / 60, 2), status,
                    dt.datetime.now().isoformat(timespec="seconds")])


def main():
    args, rest = parse()
    exp = plan(args, rest)
    command = "python " + " ".join(shlex.quote(a) for a in sys.argv)
    py = sys.executable

    # Variants that train agents run before the ones that copy them
    order = sorted(exp["variants"], key=lambda v: v["agents_from"] is not None)
    steps = [(y, s, v) for y in exp["years"] for s in exp["seeds"] for v in order]
    if args.order == "variants":
        steps.sort(key=lambda t: order.index(t[2]))
    roots = {v["label"]: v["root"] for v in exp["variants"]}
    todo = [t for t in steps if not cell_done(t[2]["root"], t[0], t[1])]

    print(f"Experiment {exp['name']}: {exp['factor']} over "
          f"{', '.join(v['label'] for v in exp['variants'])} "
          f"(baseline {exp['baseline']})")
    if exp["shared_agents"]:
        owners = sorted({v["agents_from"] for v in exp["variants"] if v["agents_from"]})
        partly = any(v["settings"]["agents"] != next(
            o for o in exp["variants"] if o["label"] == v["agents_from"])["settings"]["agents"]
            for v in exp["variants"] if v["agents_from"])
        print(f"  agents trained by {', '.join(owners)} and copied by the other variants"
              + (" (the agents their ladders share; each trains the rest)" if partly
                 else ""))
    print(f"  test years {exp['years']}, seeds {exp['seeds']}: {len(steps)} cells, "
          f"{len(steps) - len(todo)} already finished")
    print(f"  shared walk_forward arguments: {' '.join(exp['walk_forward_args']) or '(defaults)'}")

    def wf_command(year, seed, v):
        share = (["--agents_from", roots[v["agents_from"]]] if v["agents_from"] else [])
        return ([py, "walk_forward.py", "--outroot", v["root"], "--years", str(year),
                 "--seeds", str(seed)] + exp["walk_forward_args"] + v["flags"] + share)

    if args.dry_run:
        for year, seed, v in todo:
            print("  $", " ".join(shlex.quote(a) for a in wf_command(year, seed, v)))
        return

    check_reused(exp, args.force)
    save_experiment(args.outroot, exp, command)

    failed = []
    if not args.report_only:
        times = []
        for k, (year, seed, v) in enumerate(todo, 1):
            eta = ""
            if times:
                left = sum(times) / len(times) * (len(todo) - k + 1)
                eta = f"  (about {left / 3600:.1f} h left)"
            print(f"\n{'#' * 72}\n# [{k}/{len(todo)}] {v['label']}  fold{year}/seed{seed}"
                  f"{eta}\n{'#' * 72}", flush=True)
            t0 = time.time()
            r = subprocess.run(wf_command(year, seed, v))
            took = time.time() - t0
            if r.returncode != 0:
                log_cell(args.outroot, v["label"], year, seed, took, "failed")
                failed.append((v["label"], year, seed))
                if not args.keep_going:
                    raise SystemExit(f"{v['label']} fold{year}/seed{seed} failed. Fix it "
                                     "and rerun the same command to resume.")
                continue
            times.append(took)
            log_cell(args.outroot, v["label"], year, seed, took, "done")

    print("\nPooling each variant ...")
    for v in exp["variants"]:
        if finished_cells(v["root"]):
            subprocess.run([py, "aggregate_results.py", "--root", v["root"]],
                           stdout=subprocess.DEVNULL, check=False)
    out = args.dashboard or os.path.join(args.outroot, "comparison.html")
    subprocess.run([py, "compare_dashboard.py", "--experiment", args.outroot,
                    "--out", out], check=False)
    if failed:
        print(f"\n{len(failed)} cell(s) failed: {failed}. Rerun to retry them.")


if __name__ == "__main__":
    main()

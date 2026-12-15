"""
Comparison dashboard: variants of the hierarchy side by side, one HTML file.

    python compare_dashboard.py --experiment runs/exp_algos     # from experiment.py
    python compare_dashboard.py --runs runs/wf_2020_2025 runs/exp_algos/td3 \\
        --labels SAC TD3 --out sac_vs_td3.html                 # any run folders

The selector at the top switches between the comparison and each variant's own
full dashboard, the same view dashboard.py builds, so nothing is lost.
dashboard.py itself is unchanged and still the tool for one run.

Comparison sections:
  1. Overview      what was compared, headline table, the finding in one sentence
  2. Meta-agents   Sharpe with 95% CI, seed spread, test years, equity, drawdown,
                   rolling Sharpe, pairwise tests, value added over equal weight
  3. Behaviour     exposure, turnover, weights and Sharpe by volatility regime
  4. Agents        the low-level agents of each variant (an algorithm changes
                   them too, so equal weight differs between variants)
  5. Training      Sharpe on training, validation and test data; training time
  6. Settings      every setting of every variant; rows that differ are flagged
  With two varied settings (experiment.py --vary twice) a Grid section comes
  second: heatmaps over the two settings and their main effects, with paired tests.

The fixed split is every variant's own null: equal weight on each agent and on
cash, with that variant's agents, vol overlay and costs, rebuilt exactly from the
saved positions.  "Meta − fixed split" is what the meta-agent's allocating adds.

Fair comparison: the statistics use only the (test year, seed) cells that every
variant has finished.  A variant's own view below uses all of its cells.
Tests between variants are paired stationary-bootstrap tests on the seed-averaged
daily returns, two-sided; tests against benchmarks are one-sided, as in
dashboard.py.  The Deflated Sharpe counts every variant × seed as a trial.
"""
import argparse
import csv
import os
import sys

import numpy as np
import pandas as pd
import plotly.graph_objects as go

import dashboard as D
from aggregate_results import aggregate
from common.algos import LABEL as ALGO_LABEL
from common.experiment import LOG_FILE, cell_settings, finished_cells, load_experiment
from common.stats import ann_sharpe, bootstrap_sharpe_diff_pvalue, deflated_sharpe

ANN = D.ANN
# Validated with the dataviz palette checker (light and dark): the first six
# slots pass colour-blind and normal-vision separation; slots 7-8 add a dash.
VARIANT_COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#6250d6", "#eda100", "#e87ba4",
                  "#008300", "#e34948"]
VARIANT_DASH = ["solid"] * 6 + ["dash", "dot"]
SEQUENTIAL = [[0.0, D.DIV_MID], [1.0, D.BLUE]]
ALGO_FACTORS = ("algo", "agent_algo", "meta_algo")
BENCH = ["vol_target_bh", "buy_and_hold"]
IDLE_POSITION = 0.02     # mean |position| below this: the meta-agent barely trades
FACTOR_TEXT = {"algo": "RL algorithm (agents and meta-agent)",
               "agent_algo": "RL algorithm of the agents",
               "meta_algo": "RL algorithm of the meta-agent",
               "agent_reward": "reward of the agents",
               "meta_reward": "reward of the meta-agent",
               "n_agents": "number of agents on the risk ladder"}
REWARD_FACTORS = ("agent_reward", "meta_reward")
REWARD_LABEL = {"utility": "Utility", "downside": "Downside", "dsr": "DSR",
                "dir": "DIR", "composite": "Utility"}
GRID_DASH = ["solid", "dash", "dot"]
GRID_SYMBOL = ["circle", "square", "diamond"]
GRID_PATTERN = ["", "/", "x"]


def display(factor, value):
    """How a factor's value is written on the page."""
    if factor in ALGO_FACTORS:
        return ALGO_LABEL.get(value, value)
    if factor in REWARD_FACTORS:
        return REWARD_LABEL.get(value, value)
    if factor == "n_agents":
        return f"{value} agent{'' if str(value) == '1' else 's'}"
    return str(value)


# ═══════════════════════════════════════════════════════════════════════════
#  Loading
# ═══════════════════════════════════════════════════════════════════════════

def cells_of(root):
    """{(year, seed): folder}; a single-run folder counts as one cell."""
    cells = finished_cells(root)
    if not cells and os.path.isfile(os.path.join(root, "phase2_returns.csv")):
        first = pd.read_csv(os.path.join(root, "phase2_returns.csv"), nrows=1,
                            parse_dates=["date"])["date"].iloc[0]
        cells = {(int(first.year), 0): root}
    return cells


def load_variants(specs):
    """specs: [{label, name, root}] → variants with a comparison run and a full run."""
    prices = D._load_price_cache()
    found = {s["label"]: cells_of(s["root"]) for s in specs}
    present = [s for s in specs if found[s["label"]]]
    common = (sorted(set.intersection(*[set(found[s["label"]]) for s in present]))
              if present else [])
    every = sorted(set().union(*[set(c) for c in found.values()])) if found else []
    variants = []
    for i, s in enumerate(specs):
        cells = found[s["label"]]
        v = dict(s, n_cells=len(cells), missing=[k for k in every if k not in cells],
                 run=None, full=None, cell_dirs={k: cells[k] for k in common if k in cells})
        v.setdefault("color", VARIANT_COLORS[i % len(VARIANT_COLORS)])
        v.setdefault("dash", VARIANT_DASH[i % len(VARIANT_DASH)])
        v.setdefault("symbol", "circle")
        v.setdefault("pattern", "")
        if cells:
            loaded = {k: D.load_cell(path) for k, path in cells.items()}
            ref = common[0] if common else min(cells)
            v["settings"] = cell_settings(cells[ref])
            v["agent_cfg"] = loaded[ref]["agent_cfg"]
            v["meta_cfg"] = loaded[ref]["meta_cfg"]
            v["train_time"] = training_minutes(loaded.values())

            def build(keys, run_id):
                cl = [loaded[k] for k in keys]
                wf = {k: loaded[k]["returns"].reset_index() for k in keys}
                return D.build_run(run_id, cl, prices, wf_cells=wf)
            if common:
                v["run"] = build(common, s["name"])
            v["full"] = build(sorted(cells), f"{s['name']}: {s['root']}")
        variants.append(v)
    return variants, common, every


def training_minutes(cells):
    """Mean training minutes per agent and per meta-agent (newer runs only)."""
    agent = [c["agent_cfg"][a].get("train_seconds") for c in cells
             for a in c["agent_cfg"] if c["agent_cfg"][a]]
    meta = [c["meta_cfg"].get("train_seconds") for c in cells]
    mean = lambda xs: (float(np.mean([x for x in xs if x is not None])) / 60
                       if any(x is not None for x in xs) else None)
    return mean(agent), mean(meta)


def cell_log_minutes(outroot):
    """{variant label: mean minutes per walk-forward cell} from experiment_log.csv."""
    path = os.path.join(outroot, LOG_FILE) if outroot else ""
    if not os.path.isfile(path):
        return {}
    rows = list(csv.DictReader(open(path)))
    out = {}
    for r in rows:
        if r["status"] == "done":
            out.setdefault(r["variant"], []).append(float(r["minutes"]))
    return {k: float(np.mean(v)) for k, v in out.items()}


# ═══════════════════════════════════════════════════════════════════════════
#  Statistics
# ═══════════════════════════════════════════════════════════════════════════

def fixed_split_cell(cell_dir):
    """
    Daily net returns of the fixed split in one cell: equal weight on every arm
    (agents and cash), the same agent positions, overlay lever, cap and cost as
    the meta-agent.  Rebuilt from phase2_actions/weights: the meta-agent's own
    returns rebuild the same way to ~1e-9.
    """
    r = pd.read_csv(os.path.join(cell_dir, "phase2_returns.csv"), parse_dates=["date"])
    a = pd.read_csv(os.path.join(cell_dir, "phase2_actions.csv"))
    w = pd.read_csv(os.path.join(cell_dir, "phase2_weights.csv"))
    a = a[a.allocator == "meta_rl"].reset_index(drop=True)
    w = w[w.allocator == "meta_rl"].reset_index(drop=True)
    cfg = D._read_json(os.path.join(cell_dir, "models", "phase2", "config.json"))
    agents = [c[:-len("_action")] for c in a.columns
              if c.endswith("_action") and c != "blended_action"]
    n_arms = len(agents) + (1 if cfg.get("use_cash", True) else 0)
    cap = cfg.get("vol_target_cap", 1.5) if cfg.get("vol_target", 0) else 1.0
    props = a[[f"{g}_action" for g in agents]].to_numpy().sum(axis=1)
    lever = w["lever"].to_numpy() if "lever" in w else np.ones(len(a))
    pos = np.clip(props / n_arms * lever, -cap, cap)
    prev = np.concatenate([[0.0], pos[:-1]])
    ret = pos * r["buy_and_hold"].to_numpy() - cfg.get("cost_pct", 0.0) * np.abs(pos - prev)
    return pd.Series(ret, index=r["date"])


def fixed_split(v):
    """Seed-averaged fixed-split returns of a variant on its common cells."""
    if not v.get("cell_dirs"):
        return None
    return pd.concat([fixed_split_cell(d) for d in v["cell_dirs"].values()]) \
        .groupby(level=0).mean()


def frame(variants, strategy="meta_rl"):
    """Date × variant name returns of one strategy, on the common dates."""
    cols = {v["name"]: v["run"]["returns"][strategy] for v in variants
            if v["run"] is not None and strategy in v["run"]["returns"]}
    return pd.concat(cols, axis=1, join="inner") if cols else pd.DataFrame()


def paired_two_sided(a, b):
    """
    Sharpe(a) − Sharpe(b) with a two-sided paired bootstrap p-value.  Both tails
    count ties, so identical series give p = 1 (one-sided p of a tie is 1 on one
    side and 1 on the other, not 0).
    """
    d, p_le = bootstrap_sharpe_diff_pvalue(a, b, ANN)     # P(diff ≤ 0)
    _, p_ge = bootstrap_sharpe_diff_pvalue(b, a, ANN)     # P(diff ≥ 0), same resamples
    return d, float(min(1.0, 2 * min(p_le, p_ge)))


def stats_table(variants, baseline):
    """Headline numbers per variant, with the tests the overview reports."""
    live = [v for v in variants if v["run"] is not None]
    meta = frame(live)
    trials, per_seed = [], {}
    for v in live:
        res = aggregate(v["run"]["wf_cells"], ANN)
        v["agg"] = res
        per_seed[v["name"]] = res["per_seed_sharpe"].get("meta_rl", {})
        trials += [s / np.sqrt(ANN) for s in per_seed[v["name"]].values()]
    base = next((v for v in live if v["label"] == baseline), live[0])
    rows = []
    for v in live:
        run, m = v["run"], v["run"]["metrics"]
        r = meta[v["name"]].values
        row = {"variant": v, "sharpe": m.loc["meta_rl", "Sharpe"],
               "lo": m.loc["meta_rl", "CI lo"], "hi": m.loc["meta_rl", "CI hi"],
               "ret": m.loc["meta_rl", "Ann. ret (%)"], "vol": m.loc["meta_rl", "Ann. vol (%)"],
               "mdd": m.loc["meta_rl", "MaxDD (%)"],
               "turnover": m.loc["meta_rl"].get("Turnover/yr", np.nan),
               "pos": m.loc["meta_rl"].get("Avg |pos|", np.nan),
               "dsr": deflated_sharpe(r, trials, ANN) if len(trials) > 1 else np.nan}
        seeds = list(per_seed[v["name"]].values())
        row["seed_mean"] = float(np.mean(seeds))
        row["seed_sd"] = float(np.std(seeds)) if len(seeds) > 1 else np.nan
        for bench in ("equal_weight", "vol_target_bh"):
            if bench in run["returns"]:
                row[bench] = bootstrap_sharpe_diff_pvalue(
                    r, run["returns"][bench].values, ANN)
        if v is not base:
            row["vs_base"] = paired_two_sided(r, meta[base["name"]].values)
        fx = fixed_split(v)
        v["fixed"] = fx
        if fx is not None:
            fx = fx.reindex(meta.index)
            row["fixed_sharpe"] = ann_sharpe(fx.values, ANN)
            row["fixed"] = paired_two_sided(r, fx.values)
        agents = [a for a in run["agents"]]
        row["agents"] = float(np.mean([m.loc[a, "Sharpe"] for a in agents])) \
            if agents else np.nan
        cells = v["run"]["wf_cells"]
        wins = sum(ann_sharpe(c["meta_rl"].values, ANN) >
                   ann_sharpe(c["equal_weight"].values, ANN)
                   for c in cells.values()) if "equal_weight" in run["returns"] else 0
        row["beats_ew"] = (wins, len(cells))
        rows.append(row)
    return rows, base


def pairwise(variants):
    """(names, Sharpe difference row − column, two-sided p) on the common dates."""
    meta = frame(variants)
    names = list(meta.columns)
    n = len(names)
    diff, pval = np.full((n, n), np.nan), np.full((n, n), np.nan)
    for i in range(n):
        for j in range(n):
            if i != j:
                diff[i, j], pval[i, j] = paired_two_sided(meta.iloc[:, i].values,
                                                          meta.iloc[:, j].values)
    return names, diff, pval


# ═══════════════════════════════════════════════════════════════════════════
#  Charts
# ═══════════════════════════════════════════════════════════════════════════

def _trace(x, y, name, color, dash="solid", width=1.8, fmt=".3f", suffix="", nd=4):
    return go.Scatter(x=x, y=D._vals(y, nd), mode="lines", name=name,
                      line=dict(color=color, width=width, dash=dash),
                      hovertemplate=f"<b>%{{y:{fmt}}}{suffix}</b> {name}<extra></extra>")


def _bench_traces(fig, run, x, fn, **kw):
    for b in reversed(BENCH):
        if b in run["returns"]:
            fig.add_trace(_trace(x, fn(run["returns"][b].values), D.label(b),
                                 D.COLOR[b], D.DASH[b], 1.4, **kw))


def fig_equity(variants):
    run = variants[0]["run"]
    x = D._days(run["returns"].index)
    fig = go.Figure()
    _bench_traces(fig, run, x, lambda r: D.equity(r)[1:], fmt=".3f")
    ends, lo, hi = [], np.inf, -np.inf
    for v in variants:
        eq = D.equity(v["run"]["returns"]["meta_rl"].values)[1:]
        fig.add_trace(_trace(x, eq, v["name"], v["color"], v["dash"], 2.2))
        ends.append((v["name"], float(eq[-1])))
        lo, hi = min(lo, eq.min()), max(hi, eq.max())
    for b in BENCH:
        if b in run["returns"]:
            ends.append((b, float(D.equity(run["returns"][b].values)[-1])))
    D._end_labels(fig, x[-1], ends, hi - lo)
    return D._style(fig, height=400, right=104, yfmt=".2f",
                    ytitle="Equity (start = 1.0)")


def fig_drawdown(variants):
    run = variants[0]["run"]
    x = D._days(run["returns"].index)
    fig = go.Figure()
    _bench_traces(fig, run, x, D.drawdown_pct, fmt=".2f", suffix="%", nd=3)
    for v in variants:
        fig.add_trace(_trace(x, D.drawdown_pct(v["run"]["returns"]["meta_rl"].values),
                             v["name"], v["color"], v["dash"], 2.0, fmt=".2f",
                             suffix="%", nd=3))
    return D._style(fig, yfmt=".0f", ysuffix="%", ytitle="Drop from running peak")


def fig_rolling(variants, window):
    run = variants[0]["run"]
    x = D._days(run["returns"].index)
    fig = go.Figure()
    for b in reversed(BENCH):
        if b in run["returns"]:
            fig.add_trace(_trace(x, D.rolling_sharpe(run["returns"][b], window).values,
                                 D.label(b), D.COLOR[b], D.DASH[b], 1.4, fmt=".2f",
                                 nd=3))
    for v in variants:
        fig.add_trace(_trace(x, D.rolling_sharpe(v["run"]["returns"]["meta_rl"],
                                                 window).values,
                             v["name"], v["color"], v["dash"], 2.0, fmt=".2f", nd=3))
    return D._style(fig, yfmt=".1f", ytitle=f"Annualized Sharpe, {window}-day window")


def _dot_axes(fig, n, xtitle, left=112):
    D._style(fig, height=70 + 36 * n, legend=False, hover="closest", date_x=False)
    fig.update_yaxes(autorange="reversed", type="category",
                     gridcolor="rgba(0,0,0,0)", tickfont=dict(size=12, color=D.INK2))
    fig.update_xaxes(showgrid=True, gridcolor=D.GRID, title=dict(
        text=xtitle, font=dict(size=11, color=D.INK2)))
    fig.update_layout(margin=dict(l=left, b=48))
    return fig


def fig_sharpe_ci(rows, bench):
    """Meta-RL Sharpe of each variant with its bootstrap CI; benchmarks as lines."""
    rows = sorted(rows, key=lambda r: -r["sharpe"])
    fig = go.Figure()
    for r in rows:
        v = r["variant"]
        fig.add_trace(go.Scatter(
            x=[r["sharpe"]], y=[v["name"]], mode="markers", showlegend=False,
            marker=dict(size=12, color=v["color"], symbol=v["symbol"],
                        line=dict(color=D.SURFACE, width=2)),
            error_x=dict(type="data", symmetric=False, width=0, thickness=1.8,
                         array=[r["hi"] - r["sharpe"]], arrayminus=[r["sharpe"] - r["lo"]],
                         color=v["color"]),
            hovertemplate=(f"<b>%{{x:.2f}}</b> {v['name']}<br>95% CI {r['lo']:.2f} "
                           f"to {r['hi']:.2f}<extra></extra>")))
    for k, (name, value) in enumerate(sorted(bench.items(), key=lambda kv: kv[1])):
        fig.add_vline(x=value, line=dict(color=D.COLOR[name], width=1.2,
                                         dash=D.DASH[name]))
        fig.add_annotation(x=value, y=1.0, yref="paper", yanchor="bottom",
                           xanchor="right" if k == 0 else "left", showarrow=False,
                           text=f"{D.label(name)} {value:.2f}",
                           font=dict(size=11, color=D.INK2))
    fig.add_vline(x=0, line=dict(color=D.MUTED, width=1))
    fig = _dot_axes(fig, len(rows), "Meta-RL annualized Sharpe, pooled test years")
    fig.update_layout(margin=dict(t=34), height=fig.layout.height + 20)
    return fig


def fig_seeds(variants):
    fig = go.Figure()
    for v in variants:
        seeds = v["agg"]["per_seed_sharpe"].get("meta_rl", {})
        ks = sorted(seeds)
        fig.add_trace(go.Scatter(
            x=D._vals([seeds[k] for k in ks], 3), y=[v["name"]] * len(ks),
            mode="markers", showlegend=False, customdata=ks,
            marker=dict(size=11, color=v["color"], symbol=v["symbol"],
                        line=dict(color=D.SURFACE, width=2)),
            hovertemplate=(f"<b>%{{x:.2f}}</b> {v['name']}, seed %{{customdata}}"
                           "<extra></extra>")))
    fig.add_vline(x=0, line=dict(color=D.MUTED, width=1))
    return _dot_axes(fig, len(variants), "Pooled Meta-RL Sharpe of each seed")


def _limit(z, floor=1.0, cap=4.0):
    a = np.abs(np.asarray(z, dtype=float))
    return max(floor, min(cap, float(np.nanmax(a)) if np.isfinite(a).any() else floor))


def fig_years(variants):
    """Meta-RL Sharpe per test year (seed mean), benchmarks underneath."""
    years = variants[0]["agg"]["folds"]
    names, z = [], []
    for v in variants:
        pf = v["agg"]["per_fold"]
        names.append(v["name"])
        z.append([pf.loc["meta_rl", y] for y in years])
    pf = variants[0]["agg"]["per_fold"]
    for b in BENCH:
        if b in pf.index:
            names.append(D.label(b))
            z.append([pf.loc[b, y] for y in years])
    lim = _limit(z)
    return D._heatmap(z, [str(y) for y in years], names, -lim, lim, "{:.2f}")


def fig_added_value(variants):
    """Meta-RL minus equal weight of the SAME agents, per test year."""
    years = variants[0]["agg"]["folds"]
    z = []
    for v in variants:
        pf = v["agg"]["per_fold"]
        z.append([pf.loc["meta_rl", y] - pf.loc["equal_weight", y]
                  if "equal_weight" in pf.index else np.nan for y in years])
    lim = _limit(z, floor=0.5)
    return D._heatmap(z, [str(y) for y in years], [v["name"] for v in variants],
                      -lim, lim, "{:+.2f}")


def fig_pairwise(names, diff, pval):
    text = [["" if i == j else f"{diff[i, j]:+.2f}<br>p {pval[i, j]:.2f}"
             for j in range(len(names))] for i in range(len(names))]
    lim = _limit(diff, floor=0.3)
    fig = go.Figure(go.Heatmap(
        z=[D._vals(row, 3) for row in diff], x=names, y=names, zmin=-lim, zmax=lim,
        zmid=0, colorscale=D.DIVERGING, xgap=2, ygap=2, text=text,
        texttemplate="%{text}", textfont=dict(size=11), hoverongaps=False,
        hovertemplate="%{y} minus %{x}<br><b>%{text}</b><extra></extra>",
        colorbar=dict(thickness=10, outlinewidth=0, len=0.9,
                      tickfont=dict(size=10, color=D.MUTED))))
    D._style(fig, height=80 + 52 * len(names), legend=False, hover="closest",
             date_x=False, top=10)
    fig.update_xaxes(type="category", side="bottom", linecolor="rgba(0,0,0,0)",
                     title=dict(text="minus this variant", font=dict(size=11,
                                                                     color=D.INK2)))
    fig.update_yaxes(type="category", autorange="reversed",
                     gridcolor="rgba(0,0,0,0)", linecolor="rgba(0,0,0,0)",
                     tickfont=dict(size=11, color=D.INK2))
    fig.update_layout(margin=dict(l=104, b=52))
    return fig


def fig_bars(variants, values, fmt, xtitle):
    order = np.argsort(values)[::-1]
    vs = [variants[i] for i in order]
    vals = [values[i] for i in order]
    fig = go.Figure(go.Bar(
        orientation="h", y=[v["name"] for v in vs], x=D._vals(vals, 3),
        marker=dict(color=[v["color"] for v in vs], cornerradius=4,
                    pattern=dict(shape=[v["pattern"] for v in vs], fgcolor=D.SURFACE,
                                 size=6, solidity=0.3)),
        text=[fmt.format(x) for x in vals], textposition="outside", cliponaxis=False,
        textfont=dict(size=11, color=D.INK),
        hovertemplate="<b>%{x:.2f}</b> %{y}<extra></extra>"))
    fig.update_layout(bargap=0.42)
    D._style(fig, height=64 + 36 * len(vs), legend=False, hover="closest",
             date_x=False, right=64)
    fig.update_yaxes(autorange="reversed", gridcolor="rgba(0,0,0,0)", type="category",
                     tickfont=dict(size=12, color=D.INK2))
    fig.update_xaxes(showgrid=True, gridcolor=D.GRID, zeroline=True,
                     zerolinecolor=D.BASELINE, rangemode="tozero",
                     title=dict(text=xtitle, font=dict(size=11, color=D.INK2)))
    fig.update_layout(margin=dict(l=108, b=48))
    return fig


def all_agents(variants):
    """Every agent of the variants' ladders, riskiest first."""
    return D.order_agents(a for v in variants for a in v["run"]["agents"])


def weight_variation(v):
    """Mean over cells and arms of each meta-agent weight's std over the test days."""
    out = []
    for c in v["run"]["cells"]:
        w = c["weights"].get("meta_rl")
        if w is not None:
            cols = [k for k in w.columns if k.startswith("w_")]
            out.append(float(w[cols].std().mean()))
    return float(np.mean(out)) if out else np.nan


def effective_arms(v):
    """Mean of 1 / Σ w² over the test days: how many arms the meta-agent really uses."""
    w = v["run"]["weights"].get("meta_rl")
    if w is None:
        return np.nan
    W = w[[k for k in w.columns if k.startswith("w_")]].fillna(0.0).values
    return float(np.mean(1.0 / np.clip((W ** 2).sum(axis=1), 1e-12, None)))


def fig_regime_risk(variants):
    def mean_risk(v, mask):
        w = v["run"]["weights"].get("meta_rl")
        risk = None if w is None else D.allocation_risk(w, v["run"]["agents"])
        if risk is None:
            return np.nan
        m = mask.reindex(risk.index).fillna(False)
        return float(risk[m].mean()) if m.any() else np.nan
    z, x = regime_table(variants, mean_risk)
    fig = D._heatmap(z, x, [v["name"] for v in variants], 0.0, 1.0, "{:.2f}")
    fig.update_traces(zmid=0.5)          # the middle of the ladder
    return fig


def fig_weights(variants):
    """Mean meta-agent weight on each agent and cash, one bar per variant."""
    parts = all_agents(variants) + ["cash"]
    names = [v["name"] for v in variants]
    fig = go.Figure()
    for part in parts:
        vals = []
        for v in variants:
            w = v["run"]["weights"].get("meta_rl")
            col = f"w_{part}"
            vals.append(float(w[col].mean()) if w is not None and col in w else 0.0)
        fig.add_trace(go.Bar(
            orientation="h", y=names, x=D._vals(vals, 3), name=D.label(part),
            marker=dict(color=D.COLOR[part], line=dict(color=D.SURFACE, width=2)),
            hovertemplate=f"<b>%{{x:.2f}}</b> {D.label(part)}, %{{y}}<extra></extra>"))
    fig.update_layout(barmode="stack", bargap=0.38, legend_traceorder="normal")
    D._style(fig, height=96 + 36 * len(names), hover="closest", date_x=False)
    fig.update_yaxes(autorange="reversed", type="category",
                     gridcolor="rgba(0,0,0,0)", tickfont=dict(size=12, color=D.INK2))
    fig.update_xaxes(showgrid=True, gridcolor=D.GRID, range=[0, 1], tickformat=".0%",
                     title=dict(text="Mean weight over the test days",
                                font=dict(size=11, color=D.INK2)))
    fig.update_layout(margin=dict(l=108, b=48))
    return fig


def _seq_heatmap(z, xlabels, ylabels, fmt, zmax=None):
    fig = D._heatmap(z, xlabels, ylabels, 0.0, zmax or max(1e-6, float(np.nanmax(z))),
                     fmt)
    fig.update_traces(colorscale=SEQUENTIAL, zmid=None)
    return fig


def regime_table(variants, fn):
    regimes = variants[0]["run"]["regimes"]
    z = []
    for v in variants:
        z.append([fn(v, regimes == g) for g in D.REGIMES])
    days = [int((regimes == g).sum()) for g in D.REGIMES]
    return z, [f"{D.label(g)} ({d}d)" for g, d in zip(D.REGIMES, days)]


def fig_regime_sharpe(variants):
    run = variants[0]["run"]
    rets = frame(variants)
    for b in BENCH:
        if b in run["returns"]:
            rets[D.label(b)] = run["returns"][b]
    table, days = D.regime_sharpe(rets, run["regimes"])
    x = [f"{D.label(g)} ({days[g]}d)" for g in D.REGIMES]
    lim = _limit(table.values)
    return D._heatmap(table.values, x, list(table.index), -lim, lim, "{:.2f}")


def fig_regime_weight(variants, column):
    def mean_w(v, mask):
        w = v["run"]["weights"].get("meta_rl")
        if w is None or column not in w:
            return np.nan
        m = mask.reindex(w.index).fillna(False)
        return float(w.loc[m, column].mean()) if m.any() else np.nan
    z, x = regime_table(variants, mean_w)
    return _seq_heatmap(z, x, [v["name"] for v in variants], "{:.2f}")


def fig_regime_position(variants):
    def mean_pos(v, mask):
        pos = v["run"]["exec_pos"].get("meta_rl")
        if pos is None:
            return np.nan
        m = mask.reindex(pos.index).fillna(False)
        return float(pos[m].abs().mean()) if m.any() else np.nan
    z, x = regime_table(variants, mean_pos)
    return _seq_heatmap(z, x, [v["name"] for v in variants], "{:.2f}")


def fig_agents(variants, column, fmt, diverging=True):
    agents = all_agents(variants)
    extra = ["equal_weight", "hmm"] if column == "Sharpe" else []
    xs = [D.label(a) for a in agents + extra]
    z = []
    for v in variants:
        m = v["run"]["metrics"]
        z.append([m.loc[a, column] if a in m.index and column in m.columns else np.nan
                  for a in agents + extra])
    if diverging:
        lim = _limit(z)
        fig = D._heatmap(z, xs, [v["name"] for v in variants], -lim, lim, fmt)
    else:
        fig = _seq_heatmap(z, xs, [v["name"] for v in variants], fmt)
    if len(xs) > 5:                  # long ladders: room for slanted agent names
        fig.update_xaxes(tickangle=-35)
        fig.update_layout(margin=dict(b=86), height=fig.layout.height + 50)
    return fig


def fig_train_val_test(variants, who):
    """Train, validation and test Sharpe of the meta-agent or the mean agent."""
    keys = (("train", "Training data", D.TRAIN_BAR), ("val", "Validation data", D.VAL_BAR),
            ("test", "Test data", D.BLUE))
    data = {k: [] for k, _, _ in keys}
    names = []
    for v in variants:
        rows = D.window_rows(v["run"])
        pick = ([r for r in rows if r["model"] == "meta_rl"][:1] if who == "meta"
                else [r for r in rows if r["model"] in v["run"]["agents"]])
        names.append(v["name"])
        for k, _, _ in keys:
            vals = [r[k] for r in pick if np.isfinite(r[k])]
            data[k].append(float(np.mean(vals)) if vals else np.nan)
    fig = go.Figure()
    for k, name, color in keys:
        fig.add_trace(go.Bar(x=names, y=D._vals(data[k], 3), name=name,
                             marker=dict(color=color, cornerradius=4),
                             hovertemplate=f"<b>%{{y:.2f}}</b> {name}, %{{x}}"
                                           "<extra></extra>"))
    fig.update_layout(barmode="group", bargap=0.3, bargroupgap=0.08)
    D._style(fig, height=360, hover="closest", date_x=False, yfmt=".1f",
             ytitle="Annualized Sharpe")
    fig.update_xaxes(type="category", tickfont=dict(size=12, color=D.INK2))
    fig.update_layout(margin=dict(b=40))
    return fig


# ═══════════════════════════════════════════════════════════════════════════
#  Sections
# ═══════════════════════════════════════════════════════════════════════════

def _cells_text(keys):
    years = sorted({y for y, _ in keys})
    seeds = sorted({s for _, s in keys})
    return (f"test year{'s' if len(years) > 1 else ''} {', '.join(map(str, years))}; "
            f"seed{'s' if len(seeds) > 1 else ''} {', '.join(map(str, seeds))}")


def _p(p):
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def finding(rows, base):
    best = max(rows, key=lambda r: r["sharpe"])
    b = next(r for r in rows if r["variant"] is base)
    text = (f"Highest Meta-RL Sharpe: {best['variant']['name']}, {best['sharpe']:.2f} "
            f"(95% CI {best['lo']:.2f} to {best['hi']:.2f}).")
    if best is not b:
        d, p = best["vs_base"]
        verdict = ("a significant difference at the 5% level" if p < 0.05
                   else "not a significant difference")
        text += (f" Against the baseline {base['name']} ({b['sharpe']:.2f}) that is "
                 f"{d:+.2f}, p = {_p(p)} two-sided: {verdict}.")
    else:
        text += " That is the baseline."
    sig = [r for r in rows if "vs_base" in r and r["vs_base"][1] < 0.05]
    if not sig:
        text += f" No variant differs significantly from {base['name']}."
    return text


def section_overview(exp, variants, common, every, rows, base, log_minutes):
    live = [v for v in variants if v["run"] is not None]
    bench = live[0]["run"]["metrics"]
    best = max(rows, key=lambda r: r["sharpe"])
    b = next(r for r in rows if r["variant"] is base)
    tiles = "".join([
        D.tile("Variants compared", f"{len(live)}", f"{len(common)} common cells"),
        D.tile("Highest Meta-RL Sharpe", f"{best['sharpe']:.2f}", best["variant"]["name"]),
        D.tile(f"Baseline ({base['name']})", f"{b['sharpe']:.2f}",
               f"seeds {b['seed_mean']:.2f} ± {b['seed_sd']:.2f}"
               if np.isfinite(b["seed_sd"]) else "one seed"),
        D.tile("Vol-target B&H", f"{bench.loc['vol_target_bh', 'Sharpe']:.2f}"
               if "vol_target_bh" in bench.index else "–", "same for every variant"),
    ])
    names = [f["name"] for f in exp.get("factors", [])] or [exp.get("factor", "run")]
    what = " × ".join(FACTOR_TEXT.get(n, n) for n in names)
    naming = (f" Variant names read {' / '.join(FACTOR_TEXT.get(n, n) for n in names)}."
              if len(names) > 1 else "")
    shared = (" Variants that differ only in meta-agent settings share the same agents "
              "in every cell, so their comparison is paired." if exp.get("shared_agents")
              else "")
    intro = (f'<p class="muted">Varied: <strong>{D._esc(what)}</strong>.{naming}{shared} '
             f"Statistics use the {len(common)} cells every variant has "
             f"finished ({D._esc(_cells_text(common))}); daily returns are averaged "
             f"over seeds and chained across test years.</p>")
    flags = ""
    for v in variants:
        if v["missing"]:
            flags += (f'<p class="flag">{D._esc(v["name"])} has {v["n_cells"]} of the '
                      f"{len(every)} cells found across variants; the comparison leaves "
                      f"the missing ones out for every variant.</p>")
    idle = [r for r in rows if np.isfinite(r["pos"]) and r["pos"] < IDLE_POSITION]
    if len(idle) > 3:
        flags += (f'<p class="flag">{len(idle)} variants hardly trade (mean |position| '
                  f"below {IDLE_POSITION}): {D._esc(', '.join(r['variant']['name'] for r in idle))}"
                  ". Their Sharpe comes from tiny positions and says little.</p>")
    else:
        for r in idle:
            flags += (f'<p class="flag">{D._esc(r["variant"]["name"])} hardly trades (mean '
                      f"|position| {r['pos']:.3f}, annual vol {r['vol']:.2f}%): its Sharpe "
                      f"comes from tiny positions and says little.</p>")
    take = f'<p class="takeaway"><strong>{D._esc(finding(rows, base))}</strong></p>'

    def test(t):
        return "–" if not t else f"{t[0]:+.2f} (p {_p(t[1])})"

    def num(x, fmt):
        return "–" if x is None or not np.isfinite(x) else fmt.format(x)
    perf, tests, bold = [], [], set()
    for r in rows:
        v = r["variant"]
        name = v["name"] + (" (baseline)" if v is base else "")
        spread = (f"{r['seed_mean']:.2f} ± {r['seed_sd']:.2f}" if np.isfinite(r["seed_sd"])
                  else f"{r['seed_mean']:.2f} (1 seed)")
        perf.append([name, f"{r['sharpe']:.2f}", f"{r['lo']:.2f} to {r['hi']:.2f}",
                     spread, f"{r['ret']:+.2f}%",
                     f"{r['vol']:.2f}%", f"{r['mdd']:.2f}%", num(r["pos"], "{:.2f}"),
                     num(r["turnover"], "{:.1f}"), num(r["dsr"], "{:.2f}")])
        tests.append([name, num(r.get("fixed_sharpe"), "{:.2f}"), test(r.get("fixed")),
                      test(r.get("vs_base")), test(r.get("equal_weight")),
                      test(r.get("vol_target_bh")),
                      f"{r['beats_ew'][0]} of {r['beats_ew'][1]}",
                      num(r["agents"], "{:.2f}"),
                      num(log_minutes.get(v["label"]), "{:.0f}")])
    for j, key, sense in ((1, "sharpe", 1), (6, "mdd", -1)):
        bold.add((int(np.argmax([r[key] * sense for r in rows])), j))
    for bname in BENCH:
        if bname in bench.index:
            m = bench.loc[bname]
            perf.append([D.label(bname), f"{m['Sharpe']:.2f}",
                         f"{m['CI lo']:.2f} to {m['CI hi']:.2f}", "–",
                         f"{m['Ann. ret (%)']:+.2f}%", f"{m['Ann. vol (%)']:.2f}%",
                         f"{m['MaxDD (%)']:.2f}%", num(m.get("Avg |pos|"), "{:.2f}"),
                         num(m.get("Turnover/yr"), "{:.1f}"), "–"])
    table = D._table(
        ["Variant", "Meta-RL Sharpe", "95% CI", "Seed mean ± sd", "Ann. return",
         "Ann. vol", "Max DD", "Mean |pos|", "Turnover/yr", "Deflated Sharpe"],
        perf, bold=bold,
        caption="Meta-RL of each variant on the common cells, with the benchmarks "
                "(the same for every variant). The Deflated Sharpe counts every "
                "variant × seed as a trial.")
    table += D._table(
        ["Variant", "Fixed split Sharpe", "vs fixed split", f"vs {base['name']}",
         "vs Equal weight", "vs Vol-target B&H", "Beats equal weight",
         "Agents' mean Sharpe", "Minutes per cell"], tests,
        caption="Sharpe differences with paired bootstrap p-values: two-sided against "
                "the fixed split and the baseline, one-sided (H0: not higher) against "
                "equal weight and vol-target B&H. The fixed split puts equal weight on "
                "each agent and on cash with the same overlay: 'vs fixed split' is what "
                "the meta-agent's allocating adds. Equal weight (no cash, no overlay) "
                "blends the same variant's agents; 'beats' counts cells.")
    return {"id": "overview", "title": "Overview", "intro": "",
            "blocks": [D.block_html(f'<div class="tiles">{tiles}</div>{take}'),
                       D.block_html(intro + flags + table)]}


def section_meta(variants, rows, window):
    live = [v for v in variants if v["run"] is not None]
    bench_m = live[0]["run"]["metrics"]
    bench = {b: float(bench_m.loc[b, "Sharpe"]) for b in BENCH if b in bench_m.index}
    names, diff, pval = pairwise(live)
    blocks = [
        D.chart("Meta-RL Sharpe with 95% confidence interval",
                "Stationary bootstrap of the seed-averaged daily returns. Dashed "
                "lines are the benchmarks, the same for every variant.",
                fig_sharpe_ci(rows, bench)),
        D.chart("Seed spread",
                "Each dot is one seed's pooled Sharpe. Wide spread means the result "
                "depends on training noise.", fig_seeds(live)),
    ]
    if len(live[0]["agg"]["folds"]) > 1:
        blocks.append(D.chart("Meta-RL Sharpe by test year",
                              "Mean over seeds. Benchmarks in the last rows.",
                              fig_years(live)))
        blocks.append(D.chart("Value added over equal weight, by test year",
                              "Meta-RL minus the equal-weight blend of the same "
                              "variant's agents: what the meta-agent itself adds.",
                              fig_added_value(live)))
    blocks += [
        D.chart("Equity", "Seed-averaged Meta-RL of each variant, after costs, "
                "against the benchmarks.", fig_equity(live), "full"),
        D.chart("Drawdown", "Percent below the running peak.", fig_drawdown(live)),
        D.chart("Rolling Sharpe", f"Annualized over {window} trading days.",
                fig_rolling(live, window)),
    ]
    if len(names) > 1:
        blocks.append(D.chart(
            "Pairwise differences",
            "Row minus column Meta-RL Sharpe, with two-sided paired bootstrap "
            "p-values. With several pairs, expect some p below 0.05 by chance.",
            fig_pairwise(names, diff, pval), "full"))
    return {"id": "meta", "title": "Meta-agents",
            "intro": "The meta-agent of each variant on the same test days.",
            "blocks": blocks}


def section_behaviour(variants):
    live = [v for v in variants if v["run"] is not None]
    rows = {v["name"]: v["run"]["metrics"].loc["meta_rl"] for v in live}
    pos = [float(rows[v["name"]].get("Avg |pos|", np.nan)) for v in live]
    turn = [float(rows[v["name"]].get("Turnover/yr", np.nan)) for v in live]
    return {"id": "behaviour", "title": "Behaviour",
            "intro": "How each meta-agent trades, not only how well.",
            "blocks": [
                D.chart("Mean position", "Mean |position| in SPY after the vol "
                        "overlay; 1.0 is fully invested.",
                        fig_bars(live, pos, "{:.2f}", "Mean |position|")),
                D.chart("Turnover", "Yearly sum of |position change|. Costs grow "
                        "with it.", fig_bars(live, turn, "{:.1f}", "Turnover per year")),
                D.chart("Mean weights", "Average weight on each agent and on cash.",
                        fig_weights(live), "full"),
                D.chart("How much the weights move",
                        "Std of each weight over the test days, averaged over arms and "
                        "cells. Near zero means a fixed split: the meta-agent does not "
                        "react to the market.",
                        fig_bars(live, [weight_variation(v) for v in live], "{:.3f}",
                                 "Weight std over time")),
                D.chart("Arms in use",
                        "Effective number of arms, 1 / Σ w², averaged over the test "
                        "days; at most the agents plus cash.",
                        fig_bars(live, [effective_arms(v) for v in live], "{:.2f}",
                                 "Effective number of arms")),
                D.chart("Cash weight by volatility regime",
                        "Regime from realized vol at the previous close. A risk-aware "
                        "meta-agent holds more cash when vol is high.",
                        fig_regime_weight(live, "w_cash")),
                D.chart("Risk level of the allocation by volatility regime",
                        "Weight-averaged risk level of the agents held, 0 for all "
                        "conservative, 1 for all aggressive, cash left out. The thesis "
                        "claim predicts a fall from low to high volatility. Empty for "
                        "a single agent.",
                        fig_regime_risk(live)),
                D.chart("Mean position by volatility regime",
                        "Mean |position| in each regime, after the vol overlay.",
                        fig_regime_position(live)),
                D.chart("Sharpe by volatility regime",
                        "Days in each regime in brackets.", fig_regime_sharpe(live),
                        "full"),
            ]}


def section_agents(variants):
    live = [v for v in variants if v["run"] is not None and v["run"]["agents"]]
    if not live:
        return None
    return {"id": "agents", "title": "Agents",
            "intro": "The low-level agents of each variant on the test days. When "
                     "the algorithm changes, the agents change too, so a meta-agent "
                     "result mixes both levels.",
            "blocks": [
                D.chart("Agent Sharpe", "Each agent trading alone, and the two "
                        "rule-based blends of the same agents.",
                        fig_agents(live, "Sharpe", "{:.2f}")),
                D.chart("Agent exposure", "Mean |position|. The risk ladder exists "
                        "only if exposure falls from the riskiest agent (left) to the "
                        "most conservative (right). Agents named Risk u sit between the "
                        "three calibrated ones (u = 1, 0.5, 0).",
                        fig_agents(live, "Avg |pos|", "{:.2f}", diverging=False)),
            ]}


def section_training(variants):
    live = [v for v in variants if v["run"] is not None]
    blocks = []
    if any(D.window_rows(v["run"]) for v in live):
        blocks += [
            D.chart("Meta-RL: training, validation and test",
                    "A large drop from training to test is overfitting.",
                    fig_train_val_test(live, "meta")),
            D.chart("Agents: training, validation and test",
                    "Mean over the agents.", fig_train_val_test(live, "agents")),
        ]
    rows = []
    for v in live:
        a_min, m_min = v["train_time"]
        p0 = next((c.get("timesteps") for c in v["agent_cfg"].values() if c), None)
        p2 = v["meta_cfg"].get("timesteps")
        rows.append([v["name"], f"{p0:,}" if p0 else "–", f"{p2:,}" if p2 else "–",
                     "–" if a_min is None else f"{a_min:.2f}",
                     "–" if m_min is None else f"{m_min:.2f}",
                     f"{np.mean([c['meta_cfg'].get('best_val_sharpe', np.nan) for c in v['run']['cells']]):.2f}"])
    blocks.append(D.block_html(D._table(
        ["Variant", "Agent steps (first cell)", "Meta steps (first cell)",
         "Minutes per agent", "Minutes per meta-agent", "Mean best val. Sharpe"], rows,
        caption="Training cost. Times are wall-clock on the machine that ran it; "
                "runs from before the algorithm study have none.")))
    return {"id": "training", "title": "Training",
            "intro": "Overfitting and cost of each variant.", "blocks": blocks}


def _grid_heatmap(z, text, xs, ys, xtitle, ytitle, lim=None, sequential=False):
    z = np.asarray(z, dtype=float)
    if sequential:
        zmin, zmax, scale, mid = 0.0, max(1e-6, float(np.nanmax(z))), SEQUENTIAL, None
    else:
        lim = lim or _limit(z, floor=0.3)
        zmin, zmax, scale, mid = -lim, lim, D.DIVERGING, 0
    fig = go.Figure(go.Heatmap(
        z=[D._vals(row, 3) for row in z], x=xs, y=ys, zmin=zmin, zmax=zmax, zmid=mid,
        colorscale=scale, xgap=2, ygap=2, text=text, texttemplate="%{text}",
        textfont=dict(size=12), hoverongaps=False,
        hovertemplate=f"{ytitle} %{{y}}, {xtitle} %{{x}}<br><b>%{{text}}</b><extra></extra>",
        colorbar=dict(thickness=10, outlinewidth=0, len=0.9,
                      tickfont=dict(size=10, color=D.MUTED))))
    D._style(fig, height=90 + 62 * len(ys), legend=False, hover="closest", date_x=False,
             top=10)
    fig.update_xaxes(type="category", side="bottom", linecolor="rgba(0,0,0,0)",
                     title=dict(text=xtitle, font=dict(size=11, color=D.INK2)))
    fig.update_yaxes(type="category", autorange="reversed", gridcolor="rgba(0,0,0,0)",
                     linecolor="rgba(0,0,0,0)", tickfont=dict(size=12, color=D.INK2),
                     title=dict(text=ytitle, font=dict(size=11, color=D.INK2)))
    fig.update_layout(margin=dict(l=110, b=56))
    return fig


def section_grid(exp, variants, rows):
    """Two varied settings: heatmaps over the grid and each setting's main effect."""
    f1, f2 = exp["factors"]
    n1, n2 = f1["name"], f2["name"]
    live = [v for v in variants if v["run"] is not None and v.get("levels")]
    row_of = {id(r["variant"]): r for r in rows}
    cell = {(str(v["levels"][n1]), str(v["levels"][n2])): v for v in live}
    a_vals, b_vals = [str(x) for x in f1["values"]], [str(x) for x in f2["values"]]
    ys, xs = [display(n1, a) for a in a_vals], [display(n2, b) for b in b_vals]
    t1, t2 = FACTOR_TEXT.get(n1, n1).capitalize(), FACTOR_TEXT.get(n2, n2).capitalize()

    def grid(fn):
        return [[fn(row_of[id(cell[(a, b)])]) if (a, b) in cell else np.nan
                 for b in b_vals] for a in a_vals]
    sharpe = grid(lambda r: r["sharpe"])
    skill = grid(lambda r: r["fixed"][0] if "fixed" in r else np.nan)
    skill_p = grid(lambda r: r["fixed"][1] if "fixed" in r else np.nan)
    fixed = grid(lambda r: r.get("fixed_sharpe", np.nan))
    mdd = grid(lambda r: r["mdd"])
    turn = grid(lambda r: r["turnover"])
    txt = lambda z, f: [[("–" if not np.isfinite(x) else f.format(x)) for x in row] for row in z]
    skill_txt = [[("–" if not np.isfinite(d) else f"{d:+.2f}<br>p {p:.2f}")
                  for d, p in zip(dr, pr)] for dr, pr in zip(skill, skill_p)]

    meta = frame(live)

    def effect_table(outer_vals, outer_name, inner_vals, inner_name, key):
        """Each level of `outer` vs its first level, paired within every inner level."""
        base_level = outer_vals[0]
        rows_out = []
        for lvl in outer_vals:
            sharpes = [row_of[id(cell[key(lvl, i)])]["sharpe"] for i in inner_vals
                       if key(lvl, i) in cell]
            row = [display(outer_name, lvl), f"{np.mean(sharpes):.2f}" if sharpes else "–"]
            diffs = []
            for i in inner_vals:
                a, b = cell.get(key(lvl, i)), cell.get(key(base_level, i))
                if lvl == base_level:
                    row.append("baseline")
                elif a is None or b is None:
                    row.append("–")
                else:
                    d, pv = paired_two_sided(meta[a["name"]].values,
                                             meta[b["name"]].values)
                    diffs.append(d)
                    row.append(f"{d:+.2f} (p {_p(pv)})")
            row.append("–" if not diffs else f"{np.mean(diffs):+.2f}")
            rows_out.append(row)
        heads = ([FACTOR_TEXT.get(outer_name, outer_name).capitalize(), "Mean Sharpe"]
                 + [f"vs {display(outer_name, base_level)} at {display(inner_name, i)}"
                    for i in inner_vals] + ["Mean difference"])
        return heads, rows_out

    h2, r2 = effect_table(b_vals, n2, a_vals, n1, lambda b, a: (a, b))
    h1, r1 = effect_table(a_vals, n1, b_vals, n2, lambda a, b: (a, b))
    tables = (D._table(h2, r2, caption=f"Main effect of the {FACTOR_TEXT.get(n2, n2)}: "
                       "each level against the first, within every row of the grid "
                       "(paired bootstrap, two-sided). With shared agents these pairs "
                       "differ only in the meta-agent.")
              + D._table(h1, r1, caption=f"Main effect of the {FACTOR_TEXT.get(n1, n1)}: "
                         "each level against the first, within every column."))
    return {"id": "grid", "title": "Grid",
            "intro": f"{t1} (rows) × {t2} (columns), on the common cells.",
            "blocks": [
                D.chart("Meta-RL Sharpe", "Seed-averaged, pooled over test years.",
                        _grid_heatmap(sharpe, txt(sharpe, "{:.2f}"), xs, ys, t2, t1,
                                      lim=_limit(sharpe))),
                D.chart("What allocating adds: Meta-RL minus fixed split",
                        "Two-sided paired bootstrap p-values. Positive means the "
                        "meta-agent beats an equal split of the same agents and cash.",
                        _grid_heatmap(skill, skill_txt, xs, ys, t2, t1)),
                D.chart("Fixed split Sharpe",
                        "Equal weight on each agent and cash: how good the agents "
                        "are before any allocation. Rows with shared agents should "
                        "repeat across columns.",
                        _grid_heatmap(fixed, txt(fixed, "{:.2f}"), xs, ys, t2, t1,
                                      lim=_limit(fixed))),
                D.chart("Max drawdown", "Percent, seed-averaged portfolio.",
                        _grid_heatmap(mdd, txt(mdd, "{:.1f}%"), xs, ys, t2, t1,
                                      sequential=True)),
                D.chart("Turnover", "Yearly sum of |position change|.",
                        _grid_heatmap(turn, txt(turn, "{:.1f}"), xs, ys, t2, t1,
                                      sequential=True)),
                D.block_html(tables),
            ]}


def _fmt(v):
    if isinstance(v, float):
        return f"{v:g}"
    if isinstance(v, list):
        return "linear" if not v else "×".join(map(str, v))
    if isinstance(v, dict):
        return ", ".join(f"{k}={_fmt(x)}" for k, x in v.items())
    return "–" if v is None else str(v)


def section_settings(variants):
    live = [v for v in variants if v["run"] is not None or v["n_cells"]]
    keys = list(live[0]["settings"].keys())
    rows, bold = [], set()
    for k in keys + ["agent_algo_kwargs", "meta_algo_kwargs", "cells"]:
        if k == "cells":
            vals = [str(v["n_cells"]) for v in live]
        elif k == "agent_algo_kwargs":
            vals = [_fmt(next((c.get("algo_kwargs") for c in v["agent_cfg"].values()
                               if c), None)) for v in live]
        elif k == "meta_algo_kwargs":
            vals = [_fmt(v["meta_cfg"].get("algo_kwargs")) for v in live]
        else:
            vals = [_fmt(v["settings"].get(k)) for v in live]
        differs = len(set(vals)) > 1
        rows.append([("≠ " if differs else "") + k.replace("_", " ")] + vals)
        if differs:
            bold.update((len(rows) - 1, j) for j in range(len(vals) + 1))
    table = D._table(["Setting"] + [v["name"] for v in live], rows, bold=bold,
                     caption="From each variant's first finished cell. Rows marked ≠ "
                             "differ between variants: only the varied factor should.")
    return {"id": "settings", "title": "Settings", "intro": "",
            "blocks": [D.block_html(table)]}


# ═══════════════════════════════════════════════════════════════════════════
#  Page
# ═══════════════════════════════════════════════════════════════════════════

def build(exp, specs, window, details=True, outroot=None):
    variants, common, every = load_variants(specs)
    live = [v for v in variants if v["run"] is not None]
    if not live:
        raise SystemExit("No variant has finished cells in common yet; nothing to "
                         "compare. Check the folders, or wait for more cells.")
    rows, base = stats_table(variants, exp.get("baseline"))
    sections = [section_overview(exp, variants, common, every, rows, base,
                                 cell_log_minutes(outroot)),
                section_grid(exp, variants, rows)
                if len(exp.get("factors") or []) == 2 else None,
                section_meta(variants, rows, window),
                section_behaviour(variants),
                section_agents(variants),
                section_training(variants),
                section_settings(variants)]
    title = f"Comparison: {exp.get('name', 'variants')}"
    payload = [{"id": title, "sections": [s for s in sections if s]}]
    if details:
        for v in variants:
            if v["full"] is not None:
                payload += D.build_payload([v["full"]], window)
    return payload, variants, rows


def write(payload, out, title):
    page = D.PAGE.replace("<title>HRL Trading Results</title>",
                          f"<title>{D._esc(title)}</title>")
    page = page.replace("<h1>HRL Trading Results</h1>", f"<h1>{D._esc(title)}</h1>")
    page = page.replace('<label>Run <select id="run">', '<label>View <select id="run">')
    page = page.replace("by dashboard.py from", "by compare_dashboard.py from")
    original = D.PAGE
    try:
        D.PAGE = page
        D.write_page(payload, out)
    finally:
        D.PAGE = original


def experiment_specs(exp):
    """Names, colours and line styles of an experiment's variants."""
    factors = exp.get("factors") or [{"name": exp["factor"],
                                      "values": [v.get("value", v["label"])
                                                 for v in exp["variants"]]}]
    specs = []
    for v in exp["variants"]:
        levels = v.get("levels") or {factors[0]["name"]: v.get("value", v["label"])}
        spec = {"label": v["label"], "root": v["root"], "levels": levels,
                "name": " / ".join(display(f["name"], levels[f["name"]]) for f in factors)}
        if len(factors) == 2:
            i = [str(x) for x in factors[0]["values"]].index(str(levels[factors[0]["name"]]))
            j = [str(x) for x in factors[1]["values"]].index(str(levels[factors[1]["name"]]))
            spec.update(color=VARIANT_COLORS[i % len(VARIANT_COLORS)],
                        dash=GRID_DASH[j % 3], symbol=GRID_SYMBOL[j % 3],
                        pattern=GRID_PATTERN[j % 3])
        specs.append(spec)
    return specs


def main():
    p = argparse.ArgumentParser(description="Compare walk-forward variants in one HTML")
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--experiment", help="Folder written by experiment.py")
    src.add_argument("--runs", nargs="+", help="Walk-forward or run folders to compare")
    p.add_argument("--labels", nargs="+", help="Names for --runs (default: folder names)")
    p.add_argument("--baseline", help="Variant to test the others against")
    p.add_argument("--out", default=None)
    p.add_argument("--window", type=int, default=60)
    p.add_argument("--no_details", action="store_true",
                   help="Leave out each variant's own full dashboard (smaller file)")
    args = p.parse_args()

    if args.experiment:
        exp = load_experiment(args.experiment)
        specs = experiment_specs(exp)
        if args.baseline:
            exp["baseline"] = args.baseline
        out = args.out or os.path.join(args.experiment, "comparison.html")
    else:
        labels = args.labels or [os.path.basename(os.path.normpath(r)) for r in args.runs]
        if len(labels) != len(args.runs):
            sys.exit("--labels needs one label per folder in --runs")
        specs = [{"label": lab, "root": os.path.normpath(r), "name": lab}
                 for lab, r in zip(labels, args.runs)]
        exp = {"name": " vs ".join(labels), "factor": "run",
               "baseline": args.baseline or labels[0]}
        out = args.out or "comparison.html"

    payload, variants, rows = build(exp, specs, args.window, not args.no_details,
                                    args.experiment)
    write(payload, out, f"Comparison: {exp.get('name', '')}")
    print(f"{len(rows)} variant(s) on the common cells:")
    for r in sorted(rows, key=lambda r: -r["sharpe"]):
        v = r["variant"]
        spread = (f"seeds {r['seed_mean']:+.2f} ± {r['seed_sd']:.2f}"
                  if np.isfinite(r["seed_sd"]) else "one seed")
        print(f"  {v['name']:<18} Meta-RL Sharpe {r['sharpe']:+.2f} "
              f"[{r['lo']:+.2f}, {r['hi']:+.2f}]   {spread}   cells {v['n_cells']}")
    print(f"Saved → {out} ({os.path.getsize(out) / 1e6:.1f} MB). Open it in a browser.")


if __name__ == "__main__":
    main()

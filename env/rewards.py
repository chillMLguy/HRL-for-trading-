"""
Reward building blocks shared by the agents (env/trading_env.py) and the
meta-agent (env/meta_env.py).

Agent rewards (--agent_reward), every one minus the same drawdown-zone penalty
and under the same position caps, so only the notion of risk changes:

    utility   100 · (r − ½ λ r²)              variance aversion (Ritter 2017; default)
    downside  100 · (r − ½ (2λ) min(r, 0)²)   only losses count as risk (semi-variance,
                                              Sortino); 2λ gives the same mean penalty
                                              as utility when returns are symmetric
    dsr       differential Sharpe ratio       risk-adjusted, scale-free (Moody &
                                              Saffell 1998); the ladder then comes
                                              only from the caps and drawdown zones

Meta-agent rewards (--meta_reward), every one with the same drawdown penalty,
diversity bonus and turnover penalty:

    dsr       differential Sharpe ratio of the portfolio return (default)
    utility   100 · (r − ½ λ_meta r²) of the portfolio return (alias: composite,
              the old ablation name)
    dir       differential information ratio: the differential Sharpe of the
              portfolio return MINUS the return of the fixed split (equal weight
              on every agent and on cash, same vol overlay and costs).  It pays
              only for allocating better than not allocating at all.
"""
import numpy as np

import config as CFG

AGENT_REWARDS = ("utility", "downside", "dsr")
META_REWARDS = ("dsr", "utility", "dir", "composite")
AGENT_REWARD_TEXT = {"utility": "quadratic_utility+dd_zones",
                     "downside": "downside_quadratic_utility+dd_zones",
                     "dsr": "differential_sharpe+dd_zones"}
DOWNSIDE_LAMBDA_MULT = 2.0


def meta_reward_kind(name):
    """'composite' is the old name of the utility reward."""
    return "utility" if name == "composite" else name


class DifferentialSharpe:
    """
    Moody & Saffell's Differential Sharpe Ratio on percent-scale returns.

      A_t = A_{t-1} + η (r_t − A_{t-1});  B_t = B_{t-1} + η (r_t² − B_{t-1})
      D_t = (B_{t-1} ΔA_t − ½ A_{t-1} ΔB_t) / (B_{t-1} − A_{t-1}²)^{3/2}

    For the first `warmup` steps (moments not yet formed) the plain scaled
    return is emitted instead.  Fed with active returns (portfolio minus a
    benchmark) it is the differential information ratio.
    """

    def __init__(self, eta=CFG.DSR_ETA, warmup=20, ret_scale=100.0):
        self.eta, self.warmup, self.ret_scale = eta, int(warmup), ret_scale
        self.reset()

    def reset(self):
        self.A, self.B, self.n = 0.0, 0.0, 0

    def step(self, net_ret):
        r = float(net_ret) * self.ret_scale
        self.n += 1
        dA = r - self.A
        dB = r * r - self.B
        if self.n <= self.warmup:
            self.A += self.eta * dA
            self.B += self.eta * dB
            return r
        denom = max(self.B - self.A * self.A, 1e-8) ** 1.5
        dsr = (self.B * dA - 0.5 * self.A * dB) / denom
        self.A += self.eta * dA
        self.B += self.eta * dB
        return float(np.clip(dsr, -10.0, 10.0))

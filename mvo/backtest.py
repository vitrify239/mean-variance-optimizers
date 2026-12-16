"""Walk-forward (rolling-window) out-of-sample backtest.

At each rebalance date t:
  1. Every strategy sees ONLY the trailing ``window`` returns ending at t (inclusive)
     and returns target weights.
  2. The portfolio is rebalanced at the close of t (paying ``cost_bps`` on traded
     notional) and then held, with weights drifting with prices, over the next
     ``rebalance_every`` periods (t+1 ... t+h). Those holding-period returns are
     out of sample by construction.
  3. Repeat, rolling the window forward by h.

All strategies, including the benchmarks, are run through the same engine on the
same out-of-sample dates, so their metrics are directly comparable.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import pandas as pd

from .estimators import estimate_moments
from .optimizer import max_sharpe_weights, mean_variance_weights, min_variance_weights

# A strategy maps a trailing window of universe returns to target weights. The
# returned Series may reference any column of the price panel (e.g. a benchmark).
Strategy = Callable[[pd.DataFrame], pd.Series]


# --------------------------------------------------------------------------- strategies

def mvo_strategy(risk_aversion: float, mean_method="sample", cov_method="ledoit_wolf",
                 periods_per_year=252) -> Strategy:
    def strategy(window: pd.DataFrame) -> pd.Series:
        mu, cov = estimate_moments(window, mean_method, cov_method, periods_per_year)
        return mean_variance_weights(mu, cov, risk_aversion)
    return strategy


def min_variance_strategy(cov_method="ledoit_wolf", periods_per_year=252) -> Strategy:
    def strategy(window: pd.DataFrame) -> pd.Series:
        _, cov = estimate_moments(window, "sample", cov_method, periods_per_year)
        return min_variance_weights(cov)
    return strategy


def max_sharpe_strategy(risk_free=0.0, mean_method="sample", cov_method="ledoit_wolf",
                        periods_per_year=252) -> Strategy:
    def strategy(window: pd.DataFrame) -> pd.Series:
        mu, cov = estimate_moments(window, mean_method, cov_method, periods_per_year)
        return max_sharpe_weights(mu, cov, risk_free)
    return strategy


def equal_weight_strategy() -> Strategy:
    def strategy(window: pd.DataFrame) -> pd.Series:
        n = window.shape[1]
        return pd.Series(1.0 / n, index=window.columns)
    return strategy


def single_asset_strategy(ticker: str) -> Strategy:
    """100% in one ticker — i.e. buy and hold (rebalancing to 100% never trades)."""
    def strategy(window: pd.DataFrame) -> pd.Series:
        return pd.Series({ticker: 1.0})
    return strategy


# --------------------------------------------------------------------------- engine

@dataclass
class BacktestResult:
    returns: pd.DataFrame                      # out-of-sample periodic returns, one column per strategy
    weights: dict[str, pd.DataFrame]           # target weights at each rebalance date
    turnover: pd.DataFrame                     # sum |w_target - w_drifted| at each rebalance
    rebalance_dates: list = field(default_factory=list)
    params: dict = field(default_factory=dict)

    @property
    def wealth(self) -> pd.DataFrame:
        return (1.0 + self.returns).cumprod()


def walk_forward_backtest(
    prices: pd.DataFrame,
    strategies: dict[str, Strategy],
    universe: list[str] | None = None,
    window: int = 756,
    rebalance_every: int = 21,
    cost_bps: float = 0.0,
) -> BacktestResult:
    """Run every strategy through a rolling-window, out-of-sample backtest.

    prices: price panel (dates x tickers), adjusted for splits/dividends.
    universe: columns the strategies estimate on (defaults to all columns).
    window: number of trailing return observations used for estimation.
    rebalance_every: holding period length (in rows) between re-estimations.
    cost_bps: one-way transaction cost, in basis points of traded notional.
    """
    prices = prices.sort_index().dropna()
    universe = list(prices.columns) if universe is None else list(universe)
    rets = prices.pct_change().iloc[1:]
    R = rets.to_numpy()
    cols = list(rets.columns)
    col_idx = {c: i for i, c in enumerate(cols)}
    T, n = R.shape
    if T <= window:
        raise ValueError(f"need more than window={window} return observations, got {T}")

    names = list(strategies)
    out = np.full((T, len(names)), np.nan)
    weights = {k: [] for k in names}
    turnover = {k: [] for k in names}
    drifted = {k: None for k in names}  # weights carried into the next rebalance
    reb_dates = []
    cost = cost_bps / 1e4

    for t in range(window - 1, T - 1, rebalance_every):
        win = rets.iloc[t - window + 1 : t + 1][universe]
        hold = R[t + 1 : t + 1 + rebalance_every]
        growth = np.cumprod(1.0 + hold, axis=0)          # (h, n)
        reb_dates.append(rets.index[t])

        for j, name in enumerate(names):
            w_s = strategies[name](win)
            w = np.zeros(n)
            for tick, val in w_s.items():
                w[col_idx[tick]] = val
            if not np.isclose(w.sum(), 1.0) or w.min() < -1e-9:
                raise ValueError(f"strategy {name!r} returned invalid weights {w_s.to_dict()}")

            # initial allocation is free for everyone so benchmarks stay cost-comparable
            to = 0.0 if drifted[name] is None else float(np.abs(w - drifted[name]).sum())
            value = growth @ w                              # portfolio value path, start = 1
            value = value * (1.0 - cost * to)
            prev = np.concatenate([[1.0], value[:-1]])
            out[t + 1 : t + 1 + len(hold), j] = value / prev - 1.0

            drifted[name] = w * growth[-1] / (growth[-1] @ w)
            weights[name].append(pd.Series(w, index=cols, name=rets.index[t]))
            turnover[name].append(to)

    oos = pd.DataFrame(out, index=rets.index, columns=names).iloc[window:]
    return BacktestResult(
        returns=oos,
        weights={k: pd.DataFrame(v) for k, v in weights.items()},
        turnover=pd.DataFrame(turnover, index=reb_dates),
        rebalance_dates=reb_dates,
        params=dict(window=window, rebalance_every=rebalance_every, cost_bps=cost_bps,
                    universe=universe),
    )

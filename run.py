#!/usr/bin/env python3
"""Mean-variance allocation across 4 ETFs: efficient frontier + walk-forward backtest.

Examples
--------
    python run.py                                   # SPY, EFA, AGG, GLD from the bundled snapshot (offline)
    python run.py --download                        # fresh prices from Yahoo Finance
    python run.py --tickers SPY TLT GLD VNQ --window 504 --rebalance 63 --cost-bps 5
    python run.py --csv my_prices.csv               # your own price file
    python run.py --synthetic                       # offline demo on simulated prices
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from mvo import efficient_frontier, estimate_moments, performance_summary
from mvo.backtest import (
    equal_weight_strategy,
    max_sharpe_strategy,
    min_variance_strategy,
    mvo_strategy,
    single_asset_strategy,
    walk_forward_backtest,
)
from mvo.data import download_prices, load_csv, synthetic_prices
from mvo.optimizer import default_risk_aversions, max_sharpe_weights, min_variance_weights
from mvo.plotting import (
    plot_backtest,
    plot_ex_ante_vs_realised,
    plot_frontier,
    plot_weights_over_time,
)


SNAPSHOT = Path(__file__).resolve().parent / "data" / "etf_prices.csv"


def safe_name(name: str) -> str:
    name = name.replace("λ", "lambda")
    return "".join(ch if ch.isascii() and ch.isalnum() else "_" for ch in name)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tickers", nargs="+", default=["SPY", "EFA", "AGG", "GLD"])
    p.add_argument("--benchmark", default="SPY", help="buy-and-hold benchmark ticker")
    p.add_argument("--start", default="2005-01-01")
    p.add_argument("--end", default=None)
    src = p.add_mutually_exclusive_group()
    src.add_argument("--csv", help="CSV of prices: date column + one column per ticker")
    src.add_argument("--download", action="store_true",
                     help="fetch fresh prices from Yahoo Finance instead of the bundled snapshot")
    src.add_argument("--synthetic", action="store_true", help="use simulated prices (offline)")
    p.add_argument("--window", type=int, default=756, help="estimation window, trading days (756 ≈ 3y)")
    p.add_argument("--rebalance", type=int, default=21, help="holding period, trading days (21 ≈ monthly)")
    p.add_argument("--lambdas", type=float, nargs="+", default=[2, 5, 10, 25],
                   help="risk-aversion values to backtest")
    p.add_argument("--mean", choices=["sample", "bayes_stein"], default="sample")
    p.add_argument("--cov", choices=["sample", "ledoit_wolf"], default="ledoit_wolf")
    p.add_argument("--rf", type=float, default=0.0, help="annual risk-free rate for Sharpe")
    p.add_argument("--cost-bps", type=float, default=5.0, help="one-way transaction cost (bps)")
    p.add_argument("--out", default="results")
    return p.parse_args()


def fmt_table(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    pct = ["CAGR", "Volatility", "Max drawdown", "Turnover / yr"]
    for c in out.columns:
        if c in pct:
            out[c] = out[c].map(lambda x: f"{x:.1%}")
        elif c == "Max DD length (days)":
            out[c] = out[c].map(lambda x: f"{int(x)}")
        else:
            out[c] = out[c].map(lambda x: f"{x:.2f}")
    return out


def main():
    a = parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tickers = list(dict.fromkeys(a.tickers))
    all_tickers = list(dict.fromkeys(tickers + [a.benchmark]))

    if a.synthetic:
        prices = synthetic_prices(all_tickers, start=a.start, end=a.end or "2025-12-31")
        source = "SYNTHETIC simulated prices: illustrates the method, not real ETF performance"
    elif a.csv:
        prices = load_csv(a.csv)[all_tickers].loc[a.start : a.end]
        source = f"Source: {a.csv}"
    elif not a.download and SNAPSHOT.exists() and set(all_tickers) <= set(load_csv(SNAPSHOT).columns):
        prices = load_csv(SNAPSHOT)[all_tickers].loc[a.start : a.end]
        source = f"Source: Yahoo Finance adjusted closes (snapshot data/etf_prices.csv)"
    else:
        prices = download_prices(all_tickers, a.start, a.end)
        source = "Source: Yahoo Finance adjusted closes"
    span = f"{prices.index[0]:%Y-%m-%d} to {prices.index[-1]:%Y-%m-%d}"
    note = f"{source}, {span}."
    print(f"{len(prices)} daily prices for {', '.join(prices.columns)}  ({span})")

    # ---------------------------------------------------------- full-sample frontier
    rets = prices[tickers].pct_change().dropna()
    mu, cov = estimate_moments(rets, a.mean, a.cov)
    frontier = efficient_frontier(mu, cov, default_risk_aversions(120, 0.05, 1000), a.rf)
    special = {
        "Min variance": min_variance_weights(cov),
        "Max Sharpe": max_sharpe_weights(mu, cov, a.rf),
        "Equal weight": pd.Series(1 / len(tickers), index=tickers),
    }
    frontier.to_csv(out / "frontier.csv", index=False)
    plot_frontier(frontier, mu, cov, special, out / "frontier.png",
                  title=f"Long-only efficient frontier: {', '.join(tickers)} (full sample, in-sample)",
                  note=note)

    # ---------------------------------------------------------- walk-forward backtest
    kw = dict(mean_method=a.mean, cov_method=a.cov)
    strategies = {f"MVO λ={lam:g}": mvo_strategy(lam, **kw) for lam in a.lambdas}
    strategies["Min variance"] = min_variance_strategy(a.cov)
    strategies["Max Sharpe"] = max_sharpe_strategy(a.rf, **kw)
    strategies["Equal weight"] = equal_weight_strategy()
    strategies[a.benchmark] = single_asset_strategy(a.benchmark)

    bt = walk_forward_backtest(prices[all_tickers], strategies, universe=tickers,
                               window=a.window, rebalance_every=a.rebalance, cost_bps=a.cost_bps)
    oos_span = f"{bt.returns.index[0]:%Y-%m-%d} to {bt.returns.index[-1]:%Y-%m-%d}"
    summary = performance_summary(bt.returns, a.rf, turnover=bt.turnover)
    summary.to_csv(out / "summary.csv")
    bt.returns.to_csv(out / "oos_returns.csv")
    for name, w in bt.weights.items():
        safe = safe_name(name)
        w.to_csv(out / f"weights_{safe}.csv")

    table = fmt_table(summary)
    print(f"\nOut-of-sample {oos_span}  |  window={a.window}d, rebalance every {a.rebalance}d, "
          f"cost {a.cost_bps:g} bps, rf={a.rf:.2%}, mean={a.mean}, cov={a.cov}\n")
    print(table.to_string())

    # relative-to-benchmark view of the two headline metrics
    vs = summary[["Sharpe", "Max drawdown"]].copy()
    for b in ("Equal weight", a.benchmark):
        vs[f"ΔSharpe vs {b}"] = summary["Sharpe"] - summary.loc[b, "Sharpe"]
        vs[f"ΔMaxDD vs {b}"] = summary["Max drawdown"] - summary.loc[b, "Max drawdown"]

    with open(out / "summary.md", "w") as f:
        f.write(f"# Out-of-sample backtest\n\n{note}\n\n"
                f"Out-of-sample period: {oos_span}. Estimation window {a.window} trading days, "
                f"rebalanced every {a.rebalance} days, {a.cost_bps:g} bps one-way costs, "
                f"risk-free {a.rf:.2%}, mean estimator `{a.mean}`, covariance `{a.cov}`.\n\n")
        f.write(table.to_markdown() if _has_tabulate() else table.to_string())
        f.write("\n\nPositive ΔMaxDD = shallower drawdown than the benchmark.\n\n")
        vsf = vs.copy()
        for c in vsf.columns:
            vsf[c] = vsf[c].map((lambda x: f"{x:+.1%}") if "MaxDD" in c or c == "Max drawdown"
                                else (lambda x: f"{x:+.2f}"))
        f.write(vsf.to_markdown() if _has_tabulate() else vsf.to_string())
        f.write("\n")

    # ---------------------------------------------------------- figures
    headline = [c for c in bt.returns.columns if c.startswith("MVO")]
    pick = [headline[len(headline) // 2]] if headline else []
    shown = pick + ["Min variance", "Max Sharpe", "Equal weight", a.benchmark]
    plot_backtest(bt.returns[shown], out / "backtest.png",
                  title=f"Out-of-sample walk-forward backtest ({oos_span})", note=note)
    for name in pick + ["Max Sharpe", "Min variance"]:
        safe = safe_name(name)
        plot_weights_over_time(bt.weights[name][tickers], out / f"weights_{safe}.png",
                               title=f"{name}: weights chosen at each rebalance", note=note)

    realised = pd.DataFrame({
        "Volatility": bt.returns.std() * np.sqrt(252),
        "Mean return": bt.returns.mean() * 252,
    })
    oos_mu, oos_cov = estimate_moments(rets.loc[bt.returns.index], "sample", "sample")
    oos_frontier = efficient_frontier(oos_mu, oos_cov, default_risk_aversions(120, 0.05, 1000))
    plot_ex_ante_vs_realised(oos_frontier, realised, out / "oos_vs_frontier.png",
                             note=note)
    print(f"\nWrote results to {out.resolve()}")


def _has_tabulate():
    try:
        import tabulate  # noqa: F401
        return True
    except ImportError:
        return False


if __name__ == "__main__":
    main()

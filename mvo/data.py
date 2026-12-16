"""Price data: Yahoo Finance download (with CSV cache), local CSV, or synthetic."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def download_prices(tickers, start="2005-01-01", end=None, cache_dir="data") -> pd.DataFrame:
    """Daily dividend- and split-adjusted closes from Yahoo Finance, cached to CSV."""
    tickers = list(dict.fromkeys(tickers))
    cache = Path(cache_dir) / f"prices_{'_'.join(tickers)}_{start}_{end or 'latest'}.csv"
    if cache.exists():
        return load_csv(cache)
    import yfinance as yf

    raw = yf.download(tickers, start=start, end=end, auto_adjust=True, progress=False)
    if raw.empty:
        raise RuntimeError(
            "Yahoo Finance returned no data (no network access, or bad tickers). "
            "Pass --csv with your own prices or --synthetic to run on simulated data."
        )
    close = raw["Close"] if isinstance(raw.columns, pd.MultiIndex) else raw[["Close"]]
    close = close[tickers].dropna(how="any")
    cache.parent.mkdir(parents=True, exist_ok=True)
    close.to_csv(cache)
    return close


def load_csv(path) -> pd.DataFrame:
    """CSV with a date column first and one column of prices per ticker."""
    df = pd.read_csv(path, index_col=0, parse_dates=True)
    return df.sort_index().dropna(how="any")


# Rough annual parameters (calm regime) for common ETFs; unknown tickers get generic ones.
_SYNTH = {
    #        mu     vol    stress-mu stress-vol
    "SPY": (0.11, 0.15, -0.45, 0.38),
    "EFA": (0.08, 0.17, -0.50, 0.40),
    "AGG": (0.035, 0.045, 0.06, 0.07),
    "GLD": (0.07, 0.15, 0.10, 0.25),
}
_CALM_CORR = {("SPY", "EFA"): 0.85, ("SPY", "AGG"): 0.05, ("SPY", "GLD"): 0.05,
              ("EFA", "AGG"): 0.05, ("EFA", "GLD"): 0.20, ("AGG", "GLD"): 0.30}
_STRESS_CORR = {("SPY", "EFA"): 0.93, ("SPY", "AGG"): -0.30, ("SPY", "GLD"): -0.10,
                ("EFA", "AGG"): -0.25, ("EFA", "GLD"): 0.00, ("AGG", "GLD"): 0.35}


def _corr(tickers, table, default):
    n = len(tickers)
    C = np.eye(n)
    for i in range(n):
        for j in range(i + 1, n):
            c = table.get((tickers[i], tickers[j]), table.get((tickers[j], tickers[i]), default))
            C[i, j] = C[j, i] = c
    return C


def synthetic_prices(tickers=("SPY", "EFA", "AGG", "GLD"), start="2005-01-03",
                     end="2025-12-31", seed=7) -> pd.DataFrame:
    """Simulated daily prices from a two-regime (calm / stress) Gaussian model.

    The stress regime has higher volatility, negative equity drift and flight-to-quality
    correlations, so drawdowns and regime shifts resemble real markets. Results on this
    data illustrate the pipeline only — they say nothing about real ETF performance.
    """
    rng = np.random.default_rng(seed)
    tickers = list(tickers)
    dates = pd.bdate_range(start, end)
    T, n = len(dates), len(tickers)
    params = np.array([_SYNTH.get(t, (0.07, 0.18, -0.30, 0.35)) for t in tickers])
    regimes = []
    for mu, vol, corr in ((params[:, 0], params[:, 1], _corr(tickers, _CALM_CORR, 0.4)),
                          (params[:, 2], params[:, 3], _corr(tickers, _STRESS_CORR, 0.6))):
        cov_d = np.outer(vol, vol) * corr / 252
        regimes.append((mu / 252 - 0.5 * np.diag(cov_d), np.linalg.cholesky(cov_d)))

    # Markov switching: stress spells are rare (~1 per 3 years) and last ~4 months
    p_enter, p_exit = 1 / 750, 1 / 90
    state, logret = 0, np.empty((T, n))
    for k in range(T):
        if rng.random() < (p_enter if state == 0 else p_exit):
            state = 1 - state
        drift, L = regimes[state]
        # Student-t(5) shocks scaled to unit variance for fat tails
        z = rng.standard_t(5, n) / np.sqrt(5 / 3)
        logret[k] = drift + L @ z
    prices = 100 * np.exp(np.cumsum(logret, axis=0))
    return pd.DataFrame(prices, index=dates, columns=tickers)

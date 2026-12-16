"""Performance metrics computed from periodic simple returns."""

from __future__ import annotations

import numpy as np
import pandas as pd


def wealth_index(returns: pd.Series) -> pd.Series:
    return (1.0 + returns).cumprod()


def drawdown_series(returns: pd.Series) -> pd.Series:
    """Drawdown from the running peak (<= 0), starting from an initial wealth of 1."""
    wealth = wealth_index(returns)
    peak = np.maximum(wealth.cummax(), 1.0)
    return wealth / peak - 1.0


def max_drawdown(returns: pd.Series) -> float:
    """Largest peak-to-trough decline, reported as a negative number (e.g. -0.34)."""
    return float(drawdown_series(returns).min())


def max_drawdown_duration(returns: pd.Series) -> int:
    """Longest stretch (in periods) spent below a previous peak."""
    underwater = drawdown_series(returns) < 0
    longest = current = 0
    for flag in underwater:
        current = current + 1 if flag else 0
        longest = max(longest, current)
    return longest


def annualised_return(returns: pd.Series, periods_per_year: int = 252) -> float:
    n = len(returns)
    if n == 0:
        return np.nan
    return float(wealth_index(returns).iloc[-1] ** (periods_per_year / n) - 1.0)


def annualised_volatility(returns: pd.Series, periods_per_year: int = 252) -> float:
    return float(returns.std(ddof=1) * np.sqrt(periods_per_year))


def _excess(returns: pd.Series, risk_free: float, periods_per_year: int) -> pd.Series:
    rf_period = (1.0 + risk_free) ** (1.0 / periods_per_year) - 1.0
    return returns - rf_period


def sharpe_ratio(returns: pd.Series, risk_free: float = 0.0, periods_per_year: int = 252) -> float:
    """Annualised Sharpe ratio: mean excess return / std of excess return, x sqrt(periods)."""
    ex = _excess(returns, risk_free, periods_per_year)
    sd = ex.std(ddof=1)
    return float(ex.mean() / sd * np.sqrt(periods_per_year)) if sd > 0 else np.nan


def sortino_ratio(returns: pd.Series, risk_free: float = 0.0, periods_per_year: int = 252) -> float:
    ex = _excess(returns, risk_free, periods_per_year)
    downside = np.sqrt(np.mean(np.minimum(ex, 0.0) ** 2))
    return float(ex.mean() / downside * np.sqrt(periods_per_year)) if downside > 0 else np.nan


def performance_summary(
    returns: pd.DataFrame,
    risk_free: float = 0.0,
    periods_per_year: int = 252,
    turnover: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """One row per strategy (column of ``returns``)."""
    rows = {}
    years = len(returns) / periods_per_year
    for name in returns.columns:
        r = returns[name].dropna()
        cagr = annualised_return(r, periods_per_year)
        mdd = max_drawdown(r)
        row = {
            "CAGR": cagr,
            "Volatility": annualised_volatility(r, periods_per_year),
            "Sharpe": sharpe_ratio(r, risk_free, periods_per_year),
            "Sortino": sortino_ratio(r, risk_free, periods_per_year),
            "Max drawdown": mdd,
            "Calmar": cagr / abs(mdd) if mdd < 0 else np.nan,
            "Max DD length (days)": max_drawdown_duration(r),
        }
        if turnover is not None and name in turnover:
            # one-way turnover per year (sum of |Δw| / 2 per rebalance, annualised)
            row["Turnover / yr"] = float(turnover[name].sum() / 2.0 / years)
        rows[name] = row
    return pd.DataFrame(rows).T

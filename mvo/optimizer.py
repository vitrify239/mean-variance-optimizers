"""Long-only, fully-invested mean-variance optimisation.

The core problem, for a risk-aversion coefficient ``lam`` > 0, is

    maximise    mu' w  -  (lam / 2) * w' Sigma w
    subject to  sum(w) = 1,   w >= 0.

Because the objective is strictly concave (Sigma positive definite) the optimum is
unique. For a small universe (the 4-ETF case) it is solved *exactly* by enumerating
supports: on each candidate support S the equality-constrained problem has a closed
form; the best candidate that is also non-negative is the global optimum (the true
optimum lies in the relative interior of some face of the simplex, where it equals
that face's equality-constrained solution). Larger universes fall back to SLSQP.
"""

from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd
from scipy.optimize import minimize

_EXACT_MAX_ASSETS = 12  # 2^12 - 1 = 4095 supports, still instant
_TOL = 1e-12


def _as_arrays(mu, cov):
    index = mu.index if isinstance(mu, pd.Series) else None
    mu = np.asarray(mu, dtype=float).ravel()
    cov = np.asarray(cov, dtype=float)
    if cov.shape != (mu.size, mu.size):
        raise ValueError(f"cov shape {cov.shape} does not match mu length {mu.size}")
    if not np.allclose(cov, cov.T, atol=1e-10):
        raise ValueError("cov must be symmetric")
    if np.linalg.eigvalsh(cov).min() <= 0:
        raise ValueError("cov must be positive definite (consider shrinkage)")
    return mu, cov, index


def _wrap(w, index):
    w = np.clip(w, 0.0, None)
    w = w / w.sum()
    return pd.Series(w, index=index) if index is not None else w


def _supports(n):
    for k in range(1, n + 1):
        yield from combinations(range(n), k)


def _exact_mean_variance(mu, cov, lam):
    n = mu.size
    best_w, best_obj = None, -np.inf
    for S in _supports(n):
        S = list(S)
        mu_s, cov_s = mu[S], cov[np.ix_(S, S)]
        inv_mu = np.linalg.solve(cov_s, mu_s)
        inv_one = np.linalg.solve(cov_s, np.ones(len(S)))
        # KKT: mu_S - lam*Sigma_S w - gamma*1 = 0, 1'w = 1
        gamma = (inv_one @ mu_s - lam) / inv_one.sum()
        w_s = (inv_mu - gamma * inv_one) / lam
        if w_s.min() < -1e-10:
            continue
        w = np.zeros(n)
        w[S] = w_s
        obj = mu @ w - 0.5 * lam * w @ cov @ w
        if obj > best_obj + _TOL:
            best_w, best_obj = w, obj
    return best_w


def _exact_min_variance(cov):
    n = cov.shape[0]
    best_w, best_var = None, np.inf
    for S in _supports(n):
        S = list(S)
        inv_one = np.linalg.solve(cov[np.ix_(S, S)], np.ones(len(S)))
        w_s = inv_one / inv_one.sum()
        if w_s.min() < -1e-10:
            continue
        w = np.zeros(n)
        w[S] = w_s
        var = w @ cov @ w
        if var < best_var - _TOL:
            best_w, best_var = w, var
    return best_w


def _slsqp(objective, n, x0=None):
    x0 = np.full(n, 1.0 / n) if x0 is None else x0
    res = minimize(
        objective,
        x0,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * n,
        constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1.0}],
        options={"ftol": 1e-14, "maxiter": 1000},
    )
    if not res.success:
        raise RuntimeError(f"SLSQP failed: {res.message}")
    return res.x


def mean_variance_weights(mu, cov, risk_aversion: float, method: str = "auto"):
    """Long-only, fully-invested weights maximising ``mu'w - lam/2 w'Σw``.

    ``risk_aversion = np.inf`` returns the minimum-variance portfolio.
    ``method`` is ``"exact"``, ``"slsqp"`` or ``"auto"`` (exact for <= 12 assets).
    """
    mu, cov, index = _as_arrays(mu, cov)
    if np.isinf(risk_aversion):
        return min_variance_weights(cov if index is None else pd.DataFrame(cov, index, index), method)
    if risk_aversion <= 0:
        raise ValueError("risk_aversion must be > 0 (use a small value to approach max-return)")
    use_exact = method == "exact" or (method == "auto" and mu.size <= _EXACT_MAX_ASSETS)
    if use_exact:
        w = _exact_mean_variance(mu, cov, risk_aversion)
    else:
        w = _slsqp(lambda w: -(mu @ w - 0.5 * risk_aversion * w @ cov @ w), mu.size)
    return _wrap(w, index)


def min_variance_weights(cov, method: str = "auto"):
    """Global minimum-variance portfolio subject to long-only, fully-invested."""
    index = cov.index if isinstance(cov, pd.DataFrame) else None
    cov_arr = np.asarray(cov, dtype=float)
    _as_arrays(np.zeros(cov_arr.shape[0]), cov_arr)  # validation
    if method == "exact" or (method == "auto" and cov_arr.shape[0] <= _EXACT_MAX_ASSETS):
        w = _exact_min_variance(cov_arr)
    else:
        w = _slsqp(lambda w: w @ cov_arr @ w, cov_arr.shape[0])
    return _wrap(w, index)


def max_sharpe_weights(mu, cov, risk_free: float = 0.0, method: str = "auto"):
    """Long-only tangency (maximum Sharpe ratio) portfolio.

    Uses the standard change of variables y = w / k: minimise y'Σy subject to
    (mu - rf)'y = 1, y >= 0, then w = y / sum(y). Solved exactly by support
    enumeration for small universes. If no asset beats the risk-free rate the
    Sharpe-maximising long-only portfolio is the single asset with the highest
    (least negative) Sharpe ratio.
    """
    mu, cov, index = _as_arrays(mu, cov)
    excess = mu - risk_free
    n = mu.size
    if excess.max() <= 0:
        w = np.zeros(n)
        w[np.argmax(excess / np.sqrt(np.diag(cov)))] = 1.0
        return _wrap(w, index)

    if method == "exact" or (method == "auto" and n <= _EXACT_MAX_ASSETS):
        best_y, best_var = None, np.inf
        for S in _supports(n):
            S = list(S)
            e = excess[S]
            inv_e = np.linalg.solve(cov[np.ix_(S, S)], e)
            denom = e @ inv_e
            if denom <= 0:
                continue
            y_s = inv_e / denom
            if y_s.min() < -1e-10:
                continue
            y = np.zeros(n)
            y[S] = y_s
            var = y @ cov @ y
            if var < best_var - _TOL:
                best_y, best_var = y, var
        w = best_y
    else:
        def neg_sharpe(w):
            return -(excess @ w) / np.sqrt(w @ cov @ w)
        w = _slsqp(neg_sharpe, n)
    return _wrap(w, index)


def default_risk_aversions(n: int = 60, low: float = 0.05, high: float = 500.0) -> np.ndarray:
    """Log-spaced grid of risk-aversion coefficients spanning max-return to min-variance."""
    return np.logspace(np.log10(low), np.log10(high), n)


def efficient_frontier(mu, cov, risk_aversions=None, risk_free: float = 0.0) -> pd.DataFrame:
    """Trace the long-only efficient frontier by sweeping risk aversion.

    Returns one row per risk-aversion value with the portfolio's expected return,
    volatility, Sharpe ratio and weights (one column per asset).
    """
    if risk_aversions is None:
        risk_aversions = default_risk_aversions()
    names = list(mu.index) if isinstance(mu, pd.Series) else [f"asset_{i}" for i in range(len(mu))]
    mu_arr = np.asarray(mu, dtype=float)
    cov_arr = np.asarray(cov, dtype=float)
    rows = []
    for lam in np.sort(np.asarray(risk_aversions, dtype=float)):
        w = np.asarray(mean_variance_weights(mu_arr, cov_arr, lam))
        ret = mu_arr @ w
        vol = np.sqrt(w @ cov_arr @ w)
        rows.append({"risk_aversion": lam, "exp_return": ret, "volatility": vol,
                     "sharpe": (ret - risk_free) / vol, **dict(zip(names, w))})
    return pd.DataFrame(rows)

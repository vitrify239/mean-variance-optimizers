"""Estimators for expected returns and covariance from a window of returns.

All estimates are computed on periodic (e.g. daily) simple returns and annualised by
``periods_per_year``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def ledoit_wolf_cov(returns: np.ndarray) -> tuple[np.ndarray, float]:
    """Ledoit–Wolf (2004) shrinkage of the sample covariance toward a scaled identity.

    Returns ``(shrunk_cov, shrinkage_intensity)``. Uses the MLE (1/T) normalisation,
    as in the original paper.
    """
    X = np.asarray(returns, dtype=float)
    T, n = X.shape
    Xc = X - X.mean(axis=0)
    S = Xc.T @ Xc / T
    m = np.trace(S) / n
    F = m * np.eye(n)
    d2 = np.sum((S - F) ** 2)
    # sum_t ||x_t x_t' - S||_F^2 = sum_t [(x_t'x_t)^2 - 2 x_t'S x_t] + T ||S||_F^2
    sq = np.einsum("ti,ti->t", Xc, Xc)
    quad = np.einsum("ti,ij,tj->t", Xc, S, Xc)
    b2_bar = (np.sum(sq**2 - 2 * quad) + T * np.sum(S**2)) / T**2
    b2 = min(b2_bar, d2)
    delta = 0.0 if d2 == 0 else b2 / d2
    return delta * F + (1 - delta) * S, float(delta)


def bayes_stein_mean(mu: np.ndarray, cov: np.ndarray, T: int) -> tuple[np.ndarray, float]:
    """Jorion (1986) Bayes–Stein shrinkage of sample means toward the mean of the
    minimum-variance portfolio. ``mu`` and ``cov`` are per-period (not annualised).

    Returns ``(shrunk_mu, shrinkage_intensity)``.
    """
    n = mu.size
    ones = np.ones(n)
    inv = np.linalg.inv(cov)
    mu0 = (ones @ inv @ mu) / (ones @ inv @ ones)
    diff = mu - mu0
    quad = diff @ inv @ diff
    phi = (n + 2) / ((n + 2) + T * quad) if quad > 0 else 1.0
    return (1 - phi) * mu + phi * mu0 * ones, float(phi)


def estimate_moments(
    returns: pd.DataFrame,
    mean_method: str = "sample",
    cov_method: str = "ledoit_wolf",
    periods_per_year: int = 252,
) -> tuple[pd.Series, pd.DataFrame]:
    """Annualised expected returns and covariance from a returns window.

    mean_method: ``"sample"`` or ``"bayes_stein"``
    cov_method:  ``"sample"`` or ``"ledoit_wolf"``
    """
    returns = returns.dropna()
    X = returns.to_numpy()
    T = X.shape[0]
    if T < X.shape[1] + 2:
        raise ValueError(f"need more observations than assets (got T={T})")

    if cov_method == "sample":
        cov = np.cov(X, rowvar=False, ddof=1)
    elif cov_method == "ledoit_wolf":
        cov, _ = ledoit_wolf_cov(X)
    else:
        raise ValueError(f"unknown cov_method {cov_method!r}")

    mu = X.mean(axis=0)
    if mean_method == "bayes_stein":
        mu, _ = bayes_stein_mean(mu, cov, T)
    elif mean_method != "sample":
        raise ValueError(f"unknown mean_method {mean_method!r}")

    cols = returns.columns
    return (
        pd.Series(mu * periods_per_year, index=cols),
        pd.DataFrame(cov * periods_per_year, index=cols, columns=cols),
    )

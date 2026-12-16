import numpy as np
import pandas as pd
import pytest

from mvo.backtest import (
    equal_weight_strategy,
    max_sharpe_strategy,
    mvo_strategy,
    single_asset_strategy,
    walk_forward_backtest,
)
from mvo.data import synthetic_prices
from mvo.estimators import estimate_moments, ledoit_wolf_cov
from mvo.metrics import max_drawdown, sharpe_ratio
from mvo.optimizer import (
    efficient_frontier,
    max_sharpe_weights,
    mean_variance_weights,
    min_variance_weights,
)

TICKERS = ["SPY", "EFA", "AGG", "GLD"]


def random_problem(seed, n=4):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(n, n))
    cov = A @ A.T / n * 0.04 + np.eye(n) * 1e-3
    mu = rng.normal(0.06, 0.05, n)
    return mu, cov


@pytest.mark.parametrize("seed", range(25))
@pytest.mark.parametrize("lam", [0.1, 1.0, 5.0, 50.0])
def test_exact_matches_slsqp(seed, lam):
    mu, cov = random_problem(seed)
    w_exact = mean_variance_weights(mu, cov, lam, method="exact")
    w_num = mean_variance_weights(mu, cov, lam, method="slsqp")
    obj = lambda w: mu @ w - lam / 2 * w @ cov @ w  # noqa: E731
    assert np.isclose(w_exact.sum(), 1.0) and w_exact.min() >= 0
    assert obj(w_exact) >= obj(w_num) - 1e-9


@pytest.mark.parametrize("seed", range(25))
def test_min_variance_and_max_sharpe_match_numerical(seed):
    mu, cov = random_problem(seed)
    assert np.allclose(min_variance_weights(cov, "exact"), min_variance_weights(cov, "slsqp"), atol=1e-5)
    rf = 0.01
    sr = lambda w: (mu @ w - rf) / np.sqrt(w @ cov @ w)  # noqa: E731
    if (mu > rf).any():
        assert sr(max_sharpe_weights(mu, cov, rf, "exact")) >= sr(max_sharpe_weights(mu, cov, rf, "slsqp")) - 1e-7


def test_frontier_monotone_and_limits():
    mu, cov = random_problem(3)
    f = efficient_frontier(pd.Series(mu, index=TICKERS), cov, np.logspace(-2, 4, 80))
    # more risk aversion => lower (or equal) volatility and expected return
    assert (np.diff(f["volatility"]) <= 1e-10).all()
    assert (np.diff(f["exp_return"]) <= 1e-10).all()
    # low lambda -> all in the highest-mean asset; high lambda -> min variance
    assert np.isclose(f.iloc[0][TICKERS].to_numpy()[np.argmax(mu)], 1.0)
    assert np.allclose(f.iloc[-1][TICKERS].to_numpy(), min_variance_weights(cov), atol=1e-3)
    w = f[TICKERS].to_numpy()
    assert np.allclose(w.sum(axis=1), 1.0) and (w >= 0).all()


def test_max_sharpe_lies_on_frontier():
    mu, cov = random_problem(11)
    f = efficient_frontier(mu, cov, np.logspace(-2, 3, 2000))
    w = max_sharpe_weights(mu, cov)
    best = (mu @ w) / np.sqrt(w @ cov @ w)
    assert best >= f["sharpe"].max() - 1e-9
    assert best - f["sharpe"].max() < 1e-3


def test_ledoit_wolf_is_between_sample_and_target():
    X = np.random.default_rng(0).normal(size=(60, 4))
    shrunk, delta = ledoit_wolf_cov(X)
    assert 0 <= delta <= 1
    assert np.linalg.eigvalsh(shrunk).min() > 0


def test_metrics_known_values():
    r = pd.Series([0.10, -0.50, 0.20])
    assert np.isclose(max_drawdown(r), -0.5)  # peak 1.10 -> trough 0.55
    assert np.isclose(max_drawdown(pd.Series([-0.2, 0.1])), -0.2)  # loss from initial $1
    assert np.isclose(max_drawdown(pd.Series([0.01] * 10)), 0.0)
    r = pd.Series([0.01, -0.005] * 50)
    assert np.isclose(sharpe_ratio(r, 0.0, 252), r.mean() / r.std() * np.sqrt(252))


@pytest.fixture(scope="module")
def prices():
    return synthetic_prices(TICKERS, start="2010-01-01", end="2015-12-31", seed=1)


def test_backtest_has_no_lookahead(prices):
    """Changing prices after a rebalance date must not change the weights chosen at it."""
    strategies = {"mvo": mvo_strategy(5.0)}
    base = walk_forward_backtest(prices, strategies, window=252, rebalance_every=21)
    cut = base.rebalance_dates[10]
    shocked = prices.copy()
    after = shocked.index > cut
    shocked.loc[after, "GLD"] *= np.linspace(1, 3, after.sum())  # GLD rockets afterwards
    alt = walk_forward_backtest(shocked, strategies, window=252, rebalance_every=21)
    pd.testing.assert_frame_equal(base.weights["mvo"].loc[:cut], alt.weights["mvo"].loc[:cut])
    # returns up to and including `cut` + the first held day's prior close are unaffected
    pd.testing.assert_series_equal(base.returns["mvo"].loc[:cut], alt.returns["mvo"].loc[:cut])


def test_backtest_benchmarks_and_costs(prices):
    strategies = {
        "SPY": single_asset_strategy("SPY"),
        "EW": equal_weight_strategy(),
        "MS": max_sharpe_strategy(),
    }
    bt = walk_forward_backtest(prices, strategies, window=252, rebalance_every=21)
    spy = prices["SPY"].pct_change().loc[bt.returns.index]
    assert np.allclose(bt.returns["SPY"], spy)
    assert (bt.turnover["SPY"] == 0).all()

    # equal weight: within the first holding period wealth = mean of asset growth
    first = bt.returns.index[:21]
    growth = (1 + prices.pct_change().loc[first]).cumprod().mean(axis=1)
    assert np.allclose((1 + bt.returns.loc[first, "EW"]).cumprod(), growth)

    costly = walk_forward_backtest(prices, strategies, window=252, rebalance_every=21, cost_bps=50)
    assert (1 + costly.returns["EW"]).prod() < (1 + bt.returns["EW"]).prod()
    assert np.allclose(costly.returns["SPY"], bt.returns["SPY"])


def test_estimate_moments_annualises(prices):
    rets = prices.pct_change().dropna()
    mu, cov = estimate_moments(rets, "sample", "sample")
    assert np.allclose(mu, rets.mean() * 252)
    assert np.allclose(cov, rets.cov() * 252)
    mu_bs, _ = estimate_moments(rets, "bayes_stein", "ledoit_wolf")
    # shrinkage pulls the means together
    assert mu_bs.std() <= mu.std() + 1e-12
